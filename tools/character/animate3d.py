"""Animate3D bridge: animate a static 3D mesh with multi-view video diffusion.

Animate3D (NeurIPS 2024, github.com/yanqinJiang/Animate3D) takes ONE static
textured mesh plus a text prompt ("a pigeon is flapping its wings"), renders it
from 4 views, generates a 16-frame multi-view video of that motion, and fits a
per-vertex trajectory back onto the mesh. It keeps the mesh's identity (same
vertices, same texture) and holds the surface together with an
as-rigid-as-possible (ARAP) loss over mesh edges.

Two tools live here:

* ``animate3d_mesh`` (LOCAL_GPU) drives a local Animate3D checkout through the
  7-step mesh recipe from its README. Needs Linux + an NVIDIA GPU with ~24 GB
  VRAM and the repo's own PyTorch 1.13 environment. It never runs in the
  default OpenMontage env; it only shells out to ``ANIMATE3D_PYTHON``.
* ``animate3d_web_pack`` (LOCAL, numpy only) turns the per-frame trajectory
  ``.npy`` files Animate3D writes into a compact ``.a3d.json`` + ``.a3d.bin``
  pack that ``tools/character/animate3d_web/animate3d-player.js`` plays back in
  three.js as smooth, loopable, amplitude-controllable vertex animation. This
  is how an Animate3D result drops into a hand-built three.js film.

The skill doc is ``skills/creative/animate3d.md``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolCommandError,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

PACK_VERSION = 1
PACK_MAGIC = b"A3D1"


# ---------------------------------------------------------------------------
# OBJ + trajectory helpers (numpy only)
# ---------------------------------------------------------------------------


def parse_obj(path: str | Path) -> dict[str, Any]:
    """Parse the subset of OBJ that Animate3D uses: v (+ optional rgb), vt, f.

    Faces are fan-triangulated. Returns positions (V,3), colors (V,3) or None,
    uvs (T,2) or None and triangle corners as (vertex_index, uv_index) pairs.
    """
    import numpy as np

    pos: list[list[float]] = []
    col: list[list[float]] = []
    uvs: list[list[float]] = []
    tris: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v":
                pos.append([float(x) for x in parts[1:4]])
                if len(parts) >= 7:
                    col.append([float(x) for x in parts[4:7]])
            elif tag == "vt":
                uvs.append([float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0])
            elif tag == "f":
                corners = []
                for token in parts[1:]:
                    bits = token.split("/")
                    vi = int(bits[0])
                    vi = vi - 1 if vi > 0 else len(pos) + vi
                    ti = -1
                    if len(bits) > 1 and bits[1]:
                        ti = int(bits[1])
                        ti = ti - 1 if ti > 0 else len(uvs) + ti
                    corners.append((vi, ti))
                for k in range(1, len(corners) - 1):
                    tris.append((corners[0], corners[k], corners[k + 1]))
    if not pos:
        raise ValueError(f"No vertices found in {path}")
    positions = np.asarray(pos, dtype=np.float64)
    colors = np.asarray(col, dtype=np.float64) if len(col) == len(pos) else None
    return {
        "positions": positions,
        "colors": colors,
        "uvs": np.asarray(uvs, dtype=np.float64) if uvs else None,
        "triangles": tris,
    }


def load_trajectory(npy_dir: str | Path):
    """Load Animate3D's mesh_trajectory/<frame>.npy files as (F, V, 3)."""
    import numpy as np

    npy_dir = Path(npy_dir)
    files = [p for p in npy_dir.iterdir() if p.suffix == ".npy" and p.stem.lstrip("-").isdigit()]
    if not files:
        raise ValueError(f"No <frame>.npy files in {npy_dir}")
    files.sort(key=lambda p: int(p.stem))
    frames = [np.load(p).astype(np.float64) for p in files]
    shapes = {f.shape for f in frames}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2 or next(iter(shapes))[1] != 3:
        raise ValueError(f"Trajectory frames must all be (V, 3); got {sorted(shapes)}")
    return np.stack(frames, axis=0)


def similarity_fit(src, dst):
    """Umeyama fit: scale s, rotation R, translation t with dst ~= s * R @ src + t."""
    import numpy as np

    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs**2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def build_web_pack(
    obj_path: str | Path,
    npy_dir: str | Path,
    out_stem: str | Path,
    *,
    source_fps: float = 10.0,
    max_alignment_error: float = 0.05,
) -> dict[str, Any]:
    """Convert an Animate3D trajectory into a three.js morph pack.

    Animate3D saves trajectories in its own normalised Gaussian space (rotated
    and scaled by ``load_ply_cfg``). Instead of trusting those settings we fit a
    similarity transform from frame 0 back onto the original OBJ vertices, so
    the pack is always in the OBJ's own coordinates. Frames are stored as
    offsets from frame 0, which lets the player scale the motion (amplitude)
    and makes frame 0 exactly the rest mesh.
    """
    import numpy as np

    mesh = parse_obj(obj_path)
    rest = mesh["positions"]
    traj = load_trajectory(npy_dir)
    if traj.shape[1] != rest.shape[0]:
        raise ValueError(
            f"Trajectory has {traj.shape[1]} points but {obj_path} has {rest.shape[0]} vertices. "
            "Use the same base.obj that went into mesh2gaussian.py."
        )

    s, R, t = similarity_fit(traj[0], rest)
    aligned = s * np.einsum("ij,fvj->fvi", R, traj) + t
    diag = float(np.linalg.norm(rest.max(0) - rest.min(0))) or 1.0
    align_err = float(np.sqrt(((aligned[0] - rest) ** 2).sum(1).mean()) / diag)
    if align_err > max_alignment_error:
        raise ValueError(
            f"Frame 0 does not match the OBJ (rms error {align_err:.1%} of the mesh size). "
            "The trajectory probably belongs to a different mesh."
        )
    deltas = aligned - aligned[0:1]

    # Split vertices by (position, uv) corner so textured meshes keep their seams.
    has_uv = mesh["uvs"] is not None and all(c[1] >= 0 for tri in mesh["triangles"] for c in tri)
    corner_map: dict[tuple[int, int], int] = {}
    src_index: list[int] = []
    uv_index: list[int] = []
    indices: list[int] = []
    for tri in mesh["triangles"]:
        for vi, ti in tri:
            key = (vi, ti if has_uv else -1)
            idx = corner_map.get(key)
            if idx is None:
                idx = len(src_index)
                corner_map[key] = idx
                src_index.append(vi)
                uv_index.append(ti)
            indices.append(idx)
    src = np.asarray(src_index, dtype=np.int64)
    n_out = len(src)
    n_frames = deltas.shape[0]

    rest_out = rest[src].astype(np.float32)
    deltas_out = deltas[:, src, :].astype(np.float32)
    uv_out = mesh["uvs"][np.asarray(uv_index)].astype(np.float32) if has_uv else None
    col_out = mesh["colors"][src].astype(np.float32) if mesh["colors"] is not None else None
    idx_out = np.asarray(indices, dtype=np.uint32)

    motion = np.linalg.norm(deltas, axis=2)  # (F, V)
    steps = [float(np.sqrt(((deltas[i + 1] - deltas[i]) ** 2).sum(1).mean())) for i in range(n_frames - 1)]
    jump = float(np.sqrt(((deltas[-1] - deltas[0]) ** 2).sum(1).mean()))
    median_step = float(np.median(steps)) if steps else 0.0
    loop_jump = round(jump / median_step, 3) if median_step > 0 else 0.0
    layout: dict[str, dict[str, int]] = {}
    chunks: list[bytes] = []
    offset = len(PACK_MAGIC)

    def add(name: str, arr) -> None:
        nonlocal offset
        data = np.ascontiguousarray(arr).tobytes()
        layout[name] = {"byteOffset": offset, "length": int(arr.size)}
        chunks.append(data)
        offset += len(data)

    add("rest", rest_out)
    if uv_out is not None:
        add("uv", uv_out)
    if col_out is not None:
        add("color", col_out)
    add("index", idx_out)
    add("deltas", deltas_out)

    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    bin_path = out_stem.with_name(out_stem.name + ".a3d.bin")
    json_path = out_stem.with_name(out_stem.name + ".a3d.json")
    with open(bin_path, "wb") as fh:
        fh.write(PACK_MAGIC)
        fh.writelines(chunks)

    meta = {
        "format": "openmontage-animate3d-pack",
        "version": PACK_VERSION,
        "bin": bin_path.name,
        "vertexCount": int(n_out),
        "sourceVertexCount": int(rest.shape[0]),
        "frameCount": int(n_frames),
        "sourceFps": float(source_fps),
        "indexCount": int(idx_out.size),
        "hasUV": uv_out is not None,
        "hasColor": col_out is not None,
        "bboxMin": [float(x) for x in rest.min(0)],
        "bboxMax": [float(x) for x in rest.max(0)],
        "alignment": {"scale": s, "rmsErrorOfSize": align_err},
        "motion": {
            "maxOffsetOfSize": float(motion.max() / diag),
            "meanOffsetOfSize": float(motion.mean() / diag),
            # Jump from the last frame back to frame 0 vs the median frame-to-frame step.
            # ~1 means it loops cleanly with loop='wrap'; >>1 means play it 'pingpong'.
            "loopJumpVsStep": loop_jump,
        },
        "layout": layout,
    }
    json_path.write_text(json.dumps(meta, indent=2))
    return {"json_path": str(json_path), "bin_path": str(bin_path), "meta": meta}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class Animate3DWebPack(BaseTool):
    name = "animate3d_web_pack"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "character_animation"
    provider = "openmontage"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL
    dependencies = ["python:numpy"]
    install_instructions = "pip install numpy"
    agent_skills = ["threejs-animation"]
    capabilities = ["mesh_vertex_animation_to_threejs"]
    supports = {"offline": True, "local_gpu": False}
    best_for = [
        "Playing an Animate3D mesh animation inside a hand-built three.js film",
        "Exaggerating, retiming or looping a 16-frame Animate3D motion",
    ]
    not_good_for = ["Generating the motion itself (use animate3d_mesh on a GPU box)"]
    input_schema = {
        "type": "object",
        "required": ["obj_path", "trajectory_dir", "output_stem"],
        "properties": {
            "obj_path": {"type": "string", "description": "The base.obj that was animated"},
            "trajectory_dir": {"type": "string", "description": "Animate3D save/mesh_trajectory folder of <frame>.npy"},
            "output_stem": {"type": "string", "description": "Path without extension; writes <stem>.a3d.json + .a3d.bin"},
            "source_fps": {"type": "number", "default": 10.0, "description": "Animate3D gifs are written at 10 fps"},
        },
    }
    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=1024, vram_mb=0, disk_mb=200)
    side_effects = ["writes <output_stem>.a3d.json and <output_stem>.a3d.bin"]
    user_visible_verification = ["Load the pack with animate3d-player.js and scrub a few frames"]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        try:
            res = build_web_pack(
                inputs["obj_path"],
                inputs["trajectory_dir"],
                inputs["output_stem"],
                source_fps=float(inputs.get("source_fps", 10.0)),
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent
            return ToolResult(success=False, error=f"animate3d_web_pack failed: {exc}")
        return ToolResult(
            success=True,
            data=res["meta"],
            artifacts=[res["json_path"], res["bin_path"]],
            duration_seconds=round(time.time() - start, 2),
        )


class Animate3DMesh(BaseTool):
    name = "animate3d_mesh"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "character_animation"
    provider = "animate3d"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU
    install_instructions = (
        "Needs Linux + NVIDIA GPU (~24 GB VRAM). Clone github.com/yanqinJiang/Animate3D, follow its "
        "docs/install.md (python 3.10, torch 1.13.1+cu117, threestudio-3dgs plugin, pytorch3d), download "
        "pretrained_models/animate3d_motion_modules.ckpt, then set ANIMATE3D_ROOT to the checkout and "
        "ANIMATE3D_PYTHON to that env's python. Optional: BLENDER for the FBX export step."
    )
    fallback_tools = ["animated_drawing", "character_rig_renderer"]
    agent_skills = ["threejs-animation", "character-rigging"]
    capabilities = ["animate_static_mesh_from_prompt"]
    supports = {"offline": True, "local_gpu": True, "reference_image": False}
    best_for = [
        "Organic secondary motion on an existing static mesh (wing flap, head turn, breathing, roar)",
        "Turning a one-off prop or creature mesh into a short loopable motion clip",
    ]
    not_good_for = [
        "CPU-only or Windows machines",
        "Comedy timing, walks across the set or multi-object scenes (one object, 16 frames, in place)",
        "Meshes made of many disconnected parts; ARAP only links vertices that share edges",
    ]
    input_schema = {
        "type": "object",
        "required": ["obj_dir", "prompt", "name"],
        "properties": {
            "obj_dir": {"type": "string", "description": "Folder with base.obj, base.mtl, texture_*.png"},
            "prompt": {"type": "string", "description": "Motion, e.g. 'a grey pigeon is flapping its wings'"},
            "name": {"type": "string", "description": "Short id used for Animate3D output folders"},
            "rot_x_degree": {"type": "number", "default": 90.0},
            "rot_z_degree": {"type": "number", "default": 90.0},
            "scale_factor": {"type": "number", "default": 0.76},
            "lambda_arap": {"type": "number", "default": 4.0, "description": "Higher = stiffer, smaller motion"},
            "seed": {"type": "integer"},
            "export_fbx": {"type": "boolean", "default": False},
            "output_dir": {"type": "string", "description": "Where to copy the trajectory, gif, web pack"},
        },
    }
    resource_profile = ResourceProfile(cpu_cores=8, ram_mb=32000, vram_mb=24000, disk_mb=20000, network_required=True)
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = ["obj_dir", "prompt", "seed", "lambda_arap"]
    side_effects = ["writes Animate3D outputs under ANIMATE3D_ROOT", "may download MVDream weights"]
    user_visible_verification = [
        "Watch the 4-view gif: is the motion the one asked for, and does it read from every side?",
        "Check the web pack loopJumpVsStep; above ~2 the loop pops, so play it ping-pong",
    ]

    def _paths(self) -> tuple[Path | None, str | None]:
        root = os.environ.get("ANIMATE3D_ROOT", "").strip()
        py = os.environ.get("ANIMATE3D_PYTHON", "").strip()
        return (Path(root) if root else None), (py or None)

    def get_status(self) -> ToolStatus:
        root, py = self._paths()
        if root is None or py is None or shutil.which(py) is None and not Path(py).exists():
            return ToolStatus.UNAVAILABLE
        if not (root / "pretrained_models" / "animate3d_motion_modules.ckpt").exists():
            return ToolStatus.UNAVAILABLE
        if shutil.which("nvidia-smi") is None:
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 30 * 60.0  # README: ~15 min for mesh animation on an A100-class GPU, plus setup.

    @staticmethod
    def gif_slug(prompt: str) -> str:
        """inference.py names the gif "<sample_idx>-<first 10 prompt words>"; one seed -> idx 0."""
        return "0-" + "-".join(prompt.replace("/", "").split(" ")[:10])

    def build_steps(self, inputs: dict[str, Any]) -> list[tuple[str, list[str], str]]:
        """The README's mesh recipe as (label, argv, cwd-relative-to-root) steps."""
        py = self._paths()[1] or "python"
        name = inputs["name"]
        prompt = inputs["prompt"]
        obj_dir = str(Path(inputs["obj_dir"]).resolve())
        rx = str(float(inputs.get("rot_x_degree", 90.0)))
        rz = str(float(inputs.get("rot_z_degree", 90.0)))
        sc = str(float(inputs.get("scale_factor", 0.76)))
        arap = str(float(inputs.get("lambda_arap", 4.0)))
        ply = f"data/animate3d/mesh/converted_gaussian/{name}.ply"
        geo = [
            f"system.geometry.geometry_convert_from={ply}",
            f"system.geometry.load_ply_cfg.rot_x_degree={rx}",
            f"system.geometry.load_ply_cfg.rot_z_degree={rz}",
            f"system.geometry.load_ply_cfg.scale_factor={sc}",
        ]
        gif_slug = self.gif_slug(prompt)
        frames_dir = f"outputs/animate3d/animation_images/{gif_slug}"
        rgba_dir = f"data/animate3d/mesh/tracking_rgba_images/{gif_slug}"
        steps = [
            ("mesh2gaussian", [py, "tools/mesh_animation/mesh2gaussian.py", "--input_obj", f"{obj_dir}/base.obj",
              "--output_dir", "data/animate3d/mesh/converted_gaussian", "--output_name", name], "."),
            ("render 4 views", [py, "launch.py", "--config", "custom/threestudio-animate3d/configs/visualize_four_view_static.yaml",
              "--test", "--gpu", "0", "name=static_vis", f"tag={name}", "system.prompt_processor.prompt=visualize", *geo], "."),
            ("multi-view video diffusion", [py, "inference.py", "--config", "configs/inference/inference.yaml",
              "--pretrained_unet_path", "pretrained_models/animate3d_motion_modules.ckpt", "--W", "256", "--H", "256",
              "--L", "16", "--N", "4", "--ip_image_root", f"outputs/animate3d/static_vis/{name}/save/images",
              "--ip_image_name", "", "--prompt", prompt, "--save_name", "animate3d/animation_gif"], "."),
            ("split gif", [py, "tools/split_gif.py", "--gif_path", f"outputs/animate3d/animation_gif/{gif_slug}.gif",
              "--output_folder", "outputs/animate3d/animation_images"], "."),
            ("segment foreground", [py, "custom_inference.py", "--folder_path", f"../../{frames_dir}",
              "--save_path", f"../../{rgba_dir}", "--template_mask_folder", f"../../outputs/animate3d/static_vis/{name}/save/images"],
             "tools/tracking_anything"),
            ("fit mesh motion", [py, "launch.py", "--config", "custom/threestudio-animate3d/configs/mesh_animation_frame_16.yaml",
              "--train", "--gpu", "0", f"tag={name}", f"system.prompt_processor.prompt={prompt}", *geo,
              f"data.image_root={rgba_dir}", f"system.connected_vertices_info_path=data/animate3d/mesh/converted_gaussian/{name}.json",
              f"system.loss.lambda_arap={arap}"], "."),
            ("save trajectory", [py, "launch.py", "--config", "custom/threestudio-animate3d/configs/visualize_four_view_frame_16.yaml",
              "--test", "--gpu", "0", "name=mesh_vis", f"tag={name}", "system.prompt_processor.prompt=visualize",
              f"resume=outputs/animate3d/mesh/{name}/ckpts/epoch=0-step=800.ckpt", "system.save_gaussian_trajectory=True"], "."),
        ]
        if inputs.get("export_fbx"):
            blender = os.environ.get("BLENDER", "blender")
            steps.append(("export fbx", [blender, "-b", "-P", "tools/mesh_animation/export_animated_mesh.py", "--",
                          "--obj_dir", obj_dir, "--npy_dir", f"outputs/animate3d/mesh_vis/{name}/save/mesh_trajectory",
                          "--output_path", f"outputs/animate3d/mesh_vis/{name}/save/animate3d_model.fbx",
                          "--theta_x_degree", rx, "--theta_z_degree", rz, "--scale_factor", sc], "."))
        return steps

    def dry_run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        info = super().dry_run(inputs)
        info["steps"] = [{"label": label, "argv": argv, "cwd": cwd} for label, argv, cwd in self.build_steps(inputs)]
        return info

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if self.get_status() != ToolStatus.AVAILABLE:
            return ToolResult(success=False, error="Animate3D is unavailable. " + self.install_instructions)
        root, _ = self._paths()
        assert root is not None
        obj_dir = Path(inputs["obj_dir"])
        if not (obj_dir / "base.obj").exists():
            return ToolResult(success=False, error=f"{obj_dir}/base.obj not found")
        if inputs.get("seed") is not None:
            cfg = root / "configs" / "inference" / "inference.yaml"
            text = cfg.read_text()
            import re

            cfg.write_text(re.sub(r"(?m)^(\s*seed:\s*).*$", rf"\g<1>[{int(inputs['seed'])}]", text, count=1))
        # inference.py silently skips a prompt whose gif already exists; clear it so a re-run re-generates.
        stale = root / "outputs" / "animate3d" / "animation_gif" / f"{self.gif_slug(inputs['prompt'])}.gif"
        if stale.exists():
            stale.unlink()
        start = time.time()
        log: list[str] = []
        for label, argv, cwd in self.build_steps(inputs):
            try:
                self.run_command(argv, cwd=root / cwd, timeout=3 * 3600)
                log.append(f"ok: {label}")
            except (ToolCommandError, OSError) as exc:
                return ToolResult(success=False, error=f"Animate3D step '{label}' failed: {exc}", data={"log": log})
        name = inputs["name"]
        traj = root / "outputs" / "animate3d" / "mesh_vis" / name / "save" / "mesh_trajectory"
        artifacts = [str(traj)]
        data: dict[str, Any] = {"log": log, "trajectory_dir": str(traj)}
        out_dir = inputs.get("output_dir")
        if out_dir:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            shutil.copytree(traj, out / "mesh_trajectory", dirs_exist_ok=True)
            for gif in (root / "outputs" / "animate3d" / "animation_gif").glob("*.gif"):
                shutil.copy2(gif, out / gif.name)
            pack = build_web_pack(obj_dir / "base.obj", traj, out / name)
            data["web_pack"] = pack["meta"]
            artifacts += [pack["json_path"], pack["bin_path"]]
        fbx = root / "outputs" / "animate3d" / "mesh_vis" / name / "save" / "animate3d_model.fbx"
        if fbx.exists():
            artifacts.append(str(fbx))
        return ToolResult(success=True, data=data, artifacts=artifacts, seed=inputs.get("seed"),
                          model="animate3d_motion_modules", duration_seconds=round(time.time() - start, 2))
