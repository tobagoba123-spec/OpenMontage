"""Animate3D bridge: trajectory -> three.js pack, and the GPU recipe wiring."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.base_tool import ToolStatus
from tools.character.animate3d import (
    Animate3DMesh,
    Animate3DWebPack,
    build_web_pack,
    parse_obj,
    similarity_fit,
)

CUBE_OBJ = """mtllib base.mtl
usemtl Material
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
vt 0.25 0.25
vt 0.75 0.75
f 1/1 2/1 3/1 4/1
f 5/2 8/2 7/2 6/2
f 1/1 5/1 6/1 2/1
f 4/2 3/2 7/2 8/2
"""


def _rot(ax: float, az: float) -> np.ndarray:
    cx, sx, cz, sz = np.cos(ax), np.sin(ax), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ rx


@pytest.fixture()
def animated_cube(tmp_path):
    obj = tmp_path / "base.obj"
    obj.write_text(CUBE_OBJ)
    rest = parse_obj(obj)["positions"]
    traj = tmp_path / "mesh_trajectory"
    traj.mkdir()
    G = 0.76 * _rot(np.pi / 2, np.pi / 2)  # Animate3D's default load_ply_cfg
    for f in range(16):
        q = rest.copy()
        q[rest[:, 1] > 0, 1] += 0.2 * np.sin(2 * np.pi * f / 16)  # top face bobs
        np.save(traj / f"{f}.npy", ((G @ q.T).T + 0.3).astype(np.float32))
    return obj, traj, rest


def test_parse_obj_triangulates_quads(tmp_path):
    obj = tmp_path / "q.obj"
    obj.write_text(CUBE_OBJ)
    m = parse_obj(obj)
    assert m["positions"].shape == (8, 3)
    assert len(m["triangles"]) == 8
    assert m["triangles"][0][0] == (0, 0)


def test_similarity_fit_recovers_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    R = _rot(0.4, 1.1)
    dst = 2.5 * src @ R.T + np.array([1.0, -2.0, 0.5])
    s, R2, t = similarity_fit(src, dst)
    assert s == pytest.approx(2.5)
    assert np.allclose(R2, R)
    assert np.allclose(t, [1.0, -2.0, 0.5])


def test_web_pack_round_trip(animated_cube, tmp_path):
    obj, traj, _ = animated_cube
    res = build_web_pack(obj, traj, tmp_path / "out" / "cube")
    meta = res["meta"]
    assert meta["frameCount"] == 16
    assert meta["hasUV"] is True
    assert meta["alignment"]["rmsErrorOfSize"] < 1e-5
    assert meta["indexCount"] == 4 * 2 * 3
    raw = open(res["bin_path"], "rb").read()
    assert raw[:4] == b"A3D1"
    L = meta["layout"]
    N, F = meta["vertexCount"], meta["frameCount"]
    rest_out = np.frombuffer(raw, np.float32, N * 3, L["rest"]["byteOffset"]).reshape(N, 3)
    deltas = np.frombuffer(raw, np.float32, F * N * 3, L["deltas"]["byteOffset"]).reshape(F, N, 3)
    # Frame 0 is the rest pose; motion is back in OBJ space (top face moves along +y only).
    assert np.allclose(deltas[0], 0, atol=1e-5)
    top = rest_out[:, 1] > 0
    assert np.allclose(deltas[4][top], [0, 0.2, 0], atol=1e-4)
    assert np.allclose(deltas[4][~top], 0, atol=1e-4)
    json.loads(open(res["json_path"]).read())


def test_web_pack_rejects_wrong_mesh(animated_cube, tmp_path):
    _, traj, _ = animated_cube
    other = tmp_path / "other.obj"
    other.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    with pytest.raises(ValueError, match="vertices"):
        build_web_pack(other, traj, tmp_path / "x")


def test_web_pack_tool(animated_cube, tmp_path):
    obj, traj, _ = animated_cube
    r = Animate3DWebPack().execute({"obj_path": str(obj), "trajectory_dir": str(traj), "output_stem": str(tmp_path / "p" / "cube")})
    assert r.success, r.error
    assert len(r.artifacts) == 2


def test_mesh_tool_unavailable_without_env(monkeypatch):
    monkeypatch.delenv("ANIMATE3D_ROOT", raising=False)
    monkeypatch.delenv("ANIMATE3D_PYTHON", raising=False)
    tool = Animate3DMesh()
    assert tool.get_status() == ToolStatus.UNAVAILABLE
    r = tool.execute({"obj_dir": "/nope", "prompt": "a pigeon is flapping its wings", "name": "gary"})
    assert not r.success


def test_mesh_tool_recipe_matches_readme(monkeypatch, tmp_path):
    monkeypatch.setenv("ANIMATE3D_ROOT", str(tmp_path))
    monkeypatch.setenv("ANIMATE3D_PYTHON", "python")
    steps = Animate3DMesh().build_steps({"obj_dir": str(tmp_path), "prompt": "A wooden dragon head is roaring.", "name": "dragon", "export_fbx": True})
    labels = [s[0] for s in steps]
    assert labels[0] == "mesh2gaussian" and labels[-1] == "export fbx"
    split = dict((s[0], s[1]) for s in steps)["split gif"]
    assert split[split.index("--gif_path") + 1].endswith("0-A-wooden-dragon-head-is-roaring..gif")
    fit = dict((s[0], s[1]) for s in steps)["fit mesh motion"]
    assert "system.loss.lambda_arap=4.0" in fit
    assert dict((s[0], s[2]) for s in steps)["segment foreground"] == "tools/tracking_anything"
