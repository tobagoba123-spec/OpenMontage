---
description: Animate a STATIC 3D mesh (or a three.js character rig) from a one-line motion prompt with Animate3D (multi-view video diffusion) → 16-frame vertex animation, played back in three.js. CPU fallback (ARAP motion library) when there is no 24 GB NVIDIA GPU.
argument-hint: [mesh folder or rig] [motion prompt]
---

Read `skills/creative/animate3d.md`. With no Linux + NVIDIA GPU (the usual case), use `tools/character/animate3d_web/arap-motion.js`: bind the rig, pick motions from `MOTIONS`, bake, apply, and check with `fourViewSheet`. With a GPU, export or prepare the mesh, run `animate3d_mesh` (dry_run first) on a GPU machine, pack the result with `animate3d_web_pack`, and play it with `tools/character/animate3d_web/animate3d-player.js`.

- One object, one simple action ("X is Y-ing"), 16 frames in place: use it for loops and secondary motion, not story beats or walks.
- Real Animate3D needs Linux + NVIDIA GPU (~24 GB VRAM) + the repo's torch 1.13 env; never try it without one.
- Check the 4-view static render before the long fit; fix rot/scale if the object is on its side.

Mesh + motion: $ARGUMENTS
