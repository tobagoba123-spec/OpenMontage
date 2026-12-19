# Animate3D: animate a static 3D model from a text prompt

> Command: `/animate3d` · No-GPU path: `tools/character/animate3d_web/arap-motion.js` · Tools: `animate3d_mesh` (GPU), `animate3d_web_pack` (CPU)
> Upstream: Animate3D, NeurIPS 2024 (github.com/yanqinJiang/Animate3D, Apache-2.0). Not bundled; it runs from its own checkout.

## What it is

You give Animate3D **one finished, textured mesh** and **one sentence of motion** ("a grey pigeon is flapping its wings"). It:

1. turns the mesh into a coarse Gaussian cloud, one point per vertex (`mesh2gaussian.py`),
2. renders it from **4 views** (front, side, back, side),
3. generates a **16-frame multi-view video** of the motion with MV-VDM, a video diffusion model conditioned on those 4 renders, so the object keeps its identity,
4. segments the object out of each frame,
5. fits a per-vertex trajectory to the 4 videos, held together by an **as-rigid-as-possible (ARAP)** loss over the mesh's own edges (~800 steps),
6. saves `mesh_trajectory/<frame>.npy` (one xyz per vertex per frame) and, through Blender, an FBX with one shape key per frame.

The output is **16 frames (about 1.6 s at 10 fps), in place, one object**. It's best for organic loops: a wing flap, a head turn, breathing, a roar or a tail wag. It can't do comedy timing, walks across a set, contact between two characters, or a story beat.

## Hard requirements (check before promising anything)

- Linux, an **NVIDIA GPU with ~24 GB VRAM**, CUDA, and the repo's own env: Python 3.10, **torch 1.13.1+cu117** (not 2.x), the threestudio-3dgs plugin with diff-gaussian-rasterization + simple-knn, and pytorch3d. Install it per its `docs/install.md`.
- Weights: `pretrained_models/animate3d_motion_modules.ckpt` (Hugging Face `yanqinJiang/animate3d`) and MVDream-diffusers, which downloads on first run.
- Set `ANIMATE3D_ROOT` (checkout) and `ANIMATE3D_PYTHON` (that env's python). `BLENDER` is optional, for the FBX.
- It doesn't run on a Windows laptop, a Mac or a CPU-only cloud box. Without one, use `arap-motion.js` (next section). A rented 24 GB+ GPU (A10G/A100/L40S/4090) works. Budget ~15 min of GPU time per clip after setup.

## No GPU? Use `arap-motion.js` (the default path)

`tools/character/animate3d_web/arap-motion.js` rebuilds Animate3D's motion fit so it runs on any computer, in the film page itself, with no Python, no GPU and no Linux:

| Animate3D | arap-motion.js |
|---|---|
| Video diffusion invents the motion from a prompt | **Motion library** (`MOTIONS.flap / peck / lookAround / wave / wag / shiver / breathe`, layered with `combine`). The agent maps the prompt to motions + params |
| ARAP fit over mesh edges, KNN-radius links when there are none | Same: ARAP (local/global, Müller rotation extraction, Jacobi-CG) over welded mesh edges **plus KNN bridges between parts**, so eyes and beak stay on the head |
| Motion stuck to a converted mesh/Gaussian copy | Deforms the **real rig meshes in place** (same materials, toon and ink passes). Root-local, so the root can still move |
| 16 frames | Any frame count (bake 24/s, then Catmull-Rom on playback) |
| 4-view supervision | `fourViewSheet()`: front, right, back and left at chosen times, to check before rendering |

```js
import { bindArap, MOTIONS, combine, under, fourViewSheet } from './arap-motion.js';
const p = gary.o;   // the original rig
const rig = bindArap(THREE, gary.root, {
  groups: { head: under(p.head), wingL: under(p.wings[0]), wingR: under(p.wings[1]), tail: (m) => m.parent === p.torso && m.position.z < -0.3 },
  pin: { feet: under(p.legs[0], p.legs[1]) },          // held still
});
const peck = rig.bake(combine(MOTIONS.peck({ rate: 2, amp: 0.5 }), MOTIONS.wag({ rate: 2 })), { duration: 1, frames: 24 });
rig.apply(peck, t, { loop: 'wrap', amplitude: 1.2 });   // every film frame
rig.release();                                          // restore the rig for keyed shots
```

Groups are **handles**: they move rigidly with the motion. Everything not in a group (body, neck, cheeks) is solved so it bends smoothly between the handles and the pins. Pin what touches the ground. Bake a motion's whole cycles (`duration = n / rate`) so it loops. Measured on the original Gary (12.9k verts, 32 meshes): bind 0.3 s, bake 5–9 s per 1–2 s motion in headless Chromium. Bake once per page load, not per frame.

Use it for organic, attached motion: a neck bending into a peck, the body following a head turn, wing flaps that pull the shoulders. Keep keyed rig transforms for big acting and walking, and `release()` before going back to them.

## Workflow for a three.js film with the real Animate3D (GPU)

1. **Export the rig as a mesh folder.** In the film page, pose the rig (rest pose, wings folded) and run
   `node tools/character/animate3d_web/export-rig.cjs <serve_root> <page.html> <out_dir> "(() => { const g = makeGary(); finishGary(g); return rigToAnimate3DObj(THREE, g.root); })()"`.
   `rig-to-obj.js` welds vertices per part, bakes the flat material colours into a palette `texture_diffuse.png`, writes `base.obj/base.mtl` + the flat PBR maps Animate3D expects, and normalises to about [-1, 1]. The transform it used goes into `export-info.json`.
2. **(Recommended) Make it one surface.** Gary is ~40 separate primitives. ARAP only links vertices that share edges, so eyes, beak and legs aren't held to the body. In Blender: join all → Remesh (voxel ~0.01) → bake the colour back. Re-export as `base.obj`.
3. **Run Animate3D** on the GPU box: `animate3d_mesh` with `obj_dir`, `name`, `prompt`, and `output_dir`. Call `dry_run` first to see the exact 7 commands. **Look at the 4-view render from step 2 before going on.** If the object lies on its side, fix `rot_x_degree/rot_z_degree/scale_factor` (defaults 90/90/0.76 suit Y-up meshes like Rodin's and ours).
4. **Pack for the web:** `animate3d_web_pack(obj_path, trajectory_dir, output_stem)` → `<stem>.a3d.json` + `.a3d.bin`. It fits frame 0 back onto the OBJ, so Animate3D's rotate/scale settings don't matter. It stores frames as offsets from the rest pose. It reports `motion.maxOffsetOfSize` and `loopJumpVsStep`.
5. **Play it in the film** with `animate3d-player.js`:
   ```js
   const clip = await loadAnimate3D(THREE, 'gary_flap.a3d.json', { texture: 'texture_diffuse.png', nearestTexture: true });
   clip.setTime(t, { duration: 1.2, loop: 'pingpong', amplitude: 1.4, timeWarp: easeIO });
   ```
   It smooths between the 16 frames (Catmull-Rom), so 60 fps doesn't step. Options: `amplitude` exaggerates or calms the motion, `timeWarp` adds holds and snaps, `setWeights` limits the motion to one region (e.g. only the wings), and `loop` takes `wrap`, `pingpong` or `once`. Undo the export normalisation with `export-info.json` (`p / scale + center`).

## Animation lessons from Animate3D (apply them to hand-keyed rigs too)

- **Identity first, motion second.** Animate3D conditions every frame on the static model's renders, so the motion never redesigns the character. Same rule for us: animate the approved rig and never reshape it to make a pose work.
- **As rigid as possible.** Real bodies bend at joints and keep their local shape everywhere else. Rotate parts around pivots and don't stretch geometry. When you squash and stretch, keep the volume (y×s, x and z×1/√s). Bigger motion always costs shape fidelity. Animate3D trades it with `lambda_arap` (higher means stiffer and smaller). In our player, push `amplitude` instead.
- **Check every pose from 4 sides.** Animate3D supervises front, side, back and side together, so motion that only reads from the front fails. Before rendering a shot, scrub the key poses from 4 orbit angles. That catches hovering, clipping and props inside bodies.
- **Block, then refine.** Animate3D first reconstructs the big motion from the video, then refines appearance and detail (4D-SDS). Key the big body moves and timing first, then add secondary motion: feathers, tail, blinks.
- **Smoothness vs. variety.** FreeInit iterations make motion steadier but blander. Spline interpolation gives smooth arcs. Keep snappy accents on purpose (holds, overshoot via `timeWarp`) so it doesn't turn floaty.
- **One action per clip.** Prompts work as one plain action ("X is Y-ing"). Compose a scene from several clips; don't ask for a story in one.
- **Loops:** if `loopJumpVsStep` > ~2, the last frame doesn't flow back into the first. Play it `pingpong`, or as `once` into a held pose.

## Honest limits

16 frames, 256 px video, one object, motion stays in place, text alignment is hit-or-miss (try other seeds), and disconnected parts drift. It's useful as a **secondary-motion generator** for a prop or creature. It's not a replacement for keyed character acting. Like `/animated-drawing` and `/ink-art`, this is a creative entry point, not a Rule-Zero pipeline.
