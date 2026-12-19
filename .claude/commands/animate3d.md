---
description: Animate a STATIC 3D mesh (or a three.js character rig) from a one-line motion prompt with Animate3D (multi-view video diffusion) → 16-frame vertex animation, played back in three.js. Needs a 24 GB NVIDIA GPU.
argument-hint: [mesh folder or rig] [motion prompt]
---

Read `skills/creative/animate3d.md`, then export or prepare the mesh, run `animate3d_mesh` (dry_run first) on a GPU machine, pack the result with `animate3d_web_pack`, and play it with `tools/character/animate3d_web/animate3d-player.js`.

- One object, one simple action ("X is Y-ing"), 16 frames in place: use it for loops and secondary motion, not story beats or walks.
- Hard requirement: Linux + NVIDIA GPU (~24 GB VRAM) + the repo's torch 1.13 env. If there is none, say so instead of trying.
- Check the 4-view static render before the long fit; fix rot/scale if the object is on its side.

Mesh + motion: $ARGUMENTS
