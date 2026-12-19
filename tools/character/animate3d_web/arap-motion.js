// ARAP motion: Animate3D's motion fit, rebuilt to run on any computer (no GPU, no Linux).
//
// Animate3D animates a static mesh in two halves:
//   (a) a video diffusion model invents WHAT moves (4-view video of "X is Y-ing")
//   (b) an as-rigid-as-possible (ARAP) fit moves every vertex so the mesh follows,
//       while each little neighbourhood keeps its shape (edges + KNN bridges).
// Here (a) is replaced by a motion library: named, looping motions that move a few
// handle groups (wings, head, tail...), and (b) is the same ARAP idea, solved on the
// CPU in plain JS (Sorkine & Alexa 2007 local/global, uniform weights, Jacobi-CG).
// The free parts in between (body, neck, cheeks, eyes) bend smoothly and stay
// attached, like Animate3D's fitted motion.
//
// It deforms the REAL rig meshes in place (same materials, toon/ink passes, outlines),
// in the rig root's local space, so the root can still be moved, turned and scaled.
// Baking is deterministic: same rig + motion + options -> same frames.
//
//   import { bindArap, MOTIONS, combine } from './arap-motion.js';
//   const rig = bindArap(THREE, gary.root, {
//     groups: { head: under(gary.head), wingL: under(gary.o.wings[0]), wingR: under(gary.o.wings[1]) },
//     pin:    { feet: under(gary.o.legs[0], gary.o.legs[1]) },
//   });
//   const flap = rig.bake(combine(MOTIONS.flap({ amp: 0.9 }), MOTIONS.lookAround({ amp: 0.35 })), { duration: 2, frames: 48 });
//   // per film frame:
//   rig.apply(flap, t, { loop: 'wrap', amplitude: 1.2 });
//   rig.release();  // back to the original geometry
//
// Check the motion from 4 sides before using it (Animate3D supervises 4 views for the
// same reason): see fourViewSheet() below.

export const under = (...objs) => (mesh) => {
  for (let p = mesh; p; p = p.parent) if (objs.includes(p)) return true;
  return false;
};

// ---------------------------------------------------------------- binding
export function bindArap(THREE, root, opts = {}) {
  const weldEps = opts.weldEps ?? 1e-5;
  const bridgeK = opts.bridgeK ?? 4;
  root.updateMatrixWorld(true);
  const invRoot = root.matrixWorld.clone().invert();
  const skip = opts.skip || (() => false);
  const visible = (o) => { for (let p = o; p && p !== root.parent; p = p.parent) if (!p.visible) return false; return true; };

  const P = []; const keyToId = new Map(); const meshes = []; const usedGeo = new Set();
  root.traverse((m) => {
    if (!m.isMesh || m.isInstancedMesh || m.isSkinnedMesh || !visible(m) || skip(m) || !m.geometry.attributes.position) return;
    if (usedGeo.has(m.geometry)) m.geometry = m.geometry.clone(); // shared geometry would deform twice
    usedGeo.add(m.geometry);
    const toRoot = invRoot.clone().multiply(m.matrixWorld);
    const fromRoot = toRoot.clone().invert();
    const pa = m.geometry.attributes.position; const ids = new Int32Array(pa.count);
    const v = new THREE.Vector3();
    for (let i = 0; i < pa.count; i++) {
      v.fromBufferAttribute(pa, i).applyMatrix4(toRoot);
      const key = `${Math.round(v.x / weldEps)},${Math.round(v.y / weldEps)},${Math.round(v.z / weldEps)}`;
      let id = keyToId.get(key);
      if (id === undefined) { id = P.length / 3; P.push(v.x, v.y, v.z); keyToId.set(key, id); }
      ids[i] = id;
    }
    meshes.push({ mesh: m, ids, fromRoot: fromRoot.elements.slice(), restLocal: new Float32Array(pa.array) });
  });
  const N = P.length / 3; if (!N) throw new Error('bindArap: no meshes');
  const rest = new Float64Array(P);

  // edges from triangles (welded ids)
  const nb = Array.from({ length: N }, () => new Set());
  const parent = new Int32Array(N).map((_, i) => i);
  const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  for (const { mesh, ids } of meshes) {
    const g = mesh.geometry; const idx = g.index ? g.index.array : null; const n = idx ? idx.length : g.attributes.position.count;
    for (let k = 0; k + 2 < n; k += 3) {
      const a = ids[idx ? idx[k] : k], b = ids[idx ? idx[k + 1] : k + 1], c = ids[idx ? idx[k + 2] : k + 2];
      for (const [x, y] of [[a, b], [b, c], [c, a]]) if (x !== y) { nb[x].add(y); nb[y].add(x); parent[find(x)] = find(y); }
    }
  }
  // KNN bridges between different parts (Animate3D's radius-KNN fallback), so eyes stay on the head
  let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < N; i++) for (let j = 0; j < 3; j++) { mn[j] = Math.min(mn[j], rest[i * 3 + j]); mx[j] = Math.max(mx[j], rest[i * 3 + j]); }
  const size = Math.hypot(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
  const r = (opts.bridgeRadius ?? 0.02) * size; const cell = new Map();
  const ck = (x, y, z) => `${Math.floor(x / r)},${Math.floor(y / r)},${Math.floor(z / r)}`;
  for (let i = 0; i < N; i++) { const k = ck(rest[i * 3], rest[i * 3 + 1], rest[i * 3 + 2]); if (!cell.has(k)) cell.set(k, []); cell.get(k).push(i); }
  let bridges = 0;
  for (let i = 0; i < N; i++) {
    const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2]; const ci = find(i); const cand = [];
    const bx = Math.floor(x / r), by = Math.floor(y / r), bz = Math.floor(z / r);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      const list = cell.get(`${bx + dx},${by + dy},${bz + dz}`); if (!list) continue;
      for (const j of list) { if (find(j) === ci) continue; const d = Math.hypot(rest[j * 3] - x, rest[j * 3 + 1] - y, rest[j * 3 + 2] - z); if (d < r) cand.push([d, j]); }
    }
    cand.sort((a, b) => a[0] - b[0]);
    for (const [, j] of cand.slice(0, bridgeK)) if (!nb[i].has(j)) { nb[i].add(j); nb[j].add(i); bridges++; }
  }
  // CSR
  const off = new Int32Array(N + 1); for (let i = 0; i < N; i++) off[i + 1] = off[i] + nb[i].size;
  const adj = new Int32Array(off[N]); for (let i = 0; i < N; i++) { let k = off[i]; for (const j of nb[i]) adj[k++] = j; }

  // groups: name -> Uint8Array mask. First match wins; pins are groups held at identity.
  const groupDefs = { ...(opts.groups || {}) }; const pinDefs = opts.pin || {};
  const all = { ...pinDefs, ...groupDefs };
  const names = Object.keys(all); const label = new Int16Array(N).fill(-1);
  for (const { mesh, ids } of meshes) {
    const gi = names.findIndex((nm) => typeof all[nm] === 'function' && all[nm](mesh));
    if (gi >= 0) for (const id of ids) if (label[id] < 0) label[id] = gi;
  }
  names.forEach((nm, gi) => {
    const sel = all[nm]; if (typeof sel === 'function' || !sel.box) return;
    const [a, b] = sel.box;
    for (let i = 0; i < N; i++) if (label[i] < 0 && rest[i * 3] >= a[0] && rest[i * 3] <= b[0] && rest[i * 3 + 1] >= a[1] && rest[i * 3 + 1] <= b[1] && rest[i * 3 + 2] >= a[2] && rest[i * 3 + 2] <= b[2]) label[i] = gi;
  });

  const rig = new ArapRig(THREE, { N, rest, off, adj, meshes, label, names, pins: new Set(Object.keys(pinDefs)), size });
  rig.stats = { vertices: N, edges: adj.length / 2, bridges, meshes: meshes.length, groups: Object.fromEntries(names.map((nm, gi) => [nm, label.reduce((s, l) => s + (l === gi), 0)])) };
  return rig;
}

// ---------------------------------------------------------------- solver
class ArapRig {
  constructor(THREE, d) { this.THREE = THREE; Object.assign(this, d); this.q = null; }

  // Centroid of a group, and its "joint": group vertices that touch non-group vertices.
  pivotOf(name) {
    const gi = this.names.indexOf(name); if (gi < 0) throw new Error(`unknown group ${name}`);
    const { N, rest, off, adj, label } = this; const s = [0, 0, 0], j = [0, 0, 0]; let n = 0, m = 0;
    for (let i = 0; i < N; i++) {
      if (label[i] !== gi) continue; n++; for (let k = 0; k < 3; k++) s[k] += rest[i * 3 + k];
      for (let e = off[i]; e < off[i + 1]; e++) if (label[adj[e]] !== gi) { m++; for (let k = 0; k < 3; k++) j[k] += rest[i * 3 + k]; break; }
    }
    const centroid = s.map((x) => x / Math.max(n, 1));
    return { centroid, joint: m ? j.map((x) => x / m) : centroid, count: n };
  }

  // motion(t, rig) -> { groupName: THREE.Matrix4 (root-local) }. Returns baked frames.
  bake(motion, o = {}) {
    const { N, rest, off, adj, label, names, pins } = this; const THREE = this.THREE;
    const F = o.frames ?? 48, duration = o.duration ?? 2, iters = o.iterations ?? 6, preroll = o.preroll ?? 8;
    const deg = new Float64Array(N); for (let i = 0; i < N; i++) deg[i] = off[i + 1] - off[i];
    const lam = o.stiffnessToGuess ?? 1e-3;
    const fixed = new Uint8Array(N); const cur = new Float64Array(rest); const target = new Float64Array(N * 3);
    const q = new Float64Array(N * 4); for (let i = 0; i < N; i++) q[i * 4 + 3] = 1;
    const rot = new Float64Array(N * 9);
    const frames = [];
    const ctx = { rig: this, THREE, pivot: (nm) => this.pivotOf(nm), names };

    const setTargets = (t, ramp) => {
      const mats = motion(t, ctx) || {};
      const el = names.map((nm) => {
        if (pins.has(nm)) return null; const M = mats[nm]; if (!M) return undefined;
        if (ramp >= 1) return M.elements;
        // ramp from identity during preroll so frame 0 is reached smoothly from rest
        const pos = new THREE.Vector3(), qu = new THREE.Quaternion(), sc = new THREE.Vector3(); M.decompose(pos, qu, sc);
        return new THREE.Matrix4().compose(pos.multiplyScalar(ramp), new THREE.Quaternion().slerp(qu, ramp), new THREE.Vector3(1, 1, 1).lerp(sc, ramp)).elements;
      });
      for (let i = 0; i < N; i++) {
        const g = label[i]; const e = g >= 0 ? el[g] : undefined;
        if (e === undefined) { fixed[i] = 0; continue; }
        fixed[i] = 1; const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2];
        if (e === null) { target[i * 3] = x; target[i * 3 + 1] = y; target[i * 3 + 2] = z; continue; }
        target[i * 3] = e[0] * x + e[4] * y + e[8] * z + e[12];
        target[i * 3 + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
        target[i * 3 + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
      }
    };

    const solve = () => {
      for (let i = 0; i < N; i++) if (fixed[i]) for (let k = 0; k < 3; k++) cur[i * 3 + k] = target[i * 3 + k];
      const guess = new Float64Array(cur);
      for (let it = 0; it < iters; it++) {
        localStep(N, rest, cur, off, adj, q, rot);
        globalStep(N, rest, cur, guess, off, adj, deg, fixed, rot, lam);
      }
    };

    for (let s = 1; s <= preroll; s++) { setTargets(0, s / preroll); solve(); }
    for (let f = 0; f < F; f++) { setTargets((f / F) * duration, 1); solve(); frames.push(Float32Array.from(cur)); }
    return { frames, duration, F, N };
  }

  // Write a baked motion into the rig meshes. Catmull-Rom between baked frames.
  apply(baked, t, o = {}) {
    const { frames, duration, F } = baked; const loop = o.loop ?? 'wrap'; const amp = o.amplitude ?? 1;
    let u = (t - (o.start ?? 0)) / duration;
    if (loop === 'once') u = Math.min(Math.max(u, 0), 1); else if (loop === 'pingpong') { u = ((u % 2) + 2) % 2; if (u > 1) u = 2 - u; } else u = ((u % 1) + 1) % 1;
    if (o.timeWarp) u = o.timeWarp(u);
    const f = loop === 'wrap' ? u * F : u * (F - 1);
    const idx = (k) => (loop === 'wrap' ? ((k % F) + F) % F : Math.min(Math.max(k, 0), F - 1));
    const i1 = Math.floor(f), s = f - i1, s2 = s * s, s3 = s2 * s;
    const A = frames[idx(i1 - 1)], B = frames[idx(i1)], C = frames[idx(i1 + 1)], D = frames[idx(i1 + 2)];
    const wa = -0.5 * s3 + s2 - 0.5 * s, wb = 1.5 * s3 - 2.5 * s2 + 1, wc = -1.5 * s3 + 2 * s2 + 0.5 * s, wd = 0.5 * s3 - 0.5 * s2;
    const R = this.rest;
    for (const { mesh, ids, fromRoot: e } of this.meshes) {
      const pa = mesh.geometry.attributes.position; const arr = pa.array;
      for (let i = 0; i < ids.length; i++) {
        const v = ids[i] * 3; const p = [0, 0, 0];
        for (let k = 0; k < 3; k++) { const q = v + k; p[k] = R[q] + amp * ((wa * A[q] + wb * B[q] + wc * C[q] + wd * D[q]) - R[q]); }
        arr[i * 3] = e[0] * p[0] + e[4] * p[1] + e[8] * p[2] + e[12];
        arr[i * 3 + 1] = e[1] * p[0] + e[5] * p[1] + e[9] * p[2] + e[13];
        arr[i * 3 + 2] = e[2] * p[0] + e[6] * p[1] + e[10] * p[2] + e[14];
      }
      pa.needsUpdate = true; if (o.normals !== false) mesh.geometry.computeVertexNormals();
      mesh.geometry.computeBoundingSphere();
    }
  }

  release() {
    for (const { mesh, restLocal } of this.meshes) { mesh.geometry.attributes.position.array.set(restLocal); mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals(); mesh.geometry.computeBoundingSphere(); }
  }

  // Same .a3d pack layout the animate3d_web_pack tool writes (root-local positions), for reuse.
  toPack(baked) {
    const { N, rest } = this; const F = baked.F;
    const meta = { format: 'openmontage-animate3d-pack', version: 1, vertexCount: N, frameCount: F, sourceFps: F / baked.duration, generator: 'arap-motion.js' };
    const deltas = new Float32Array(F * N * 3);
    baked.frames.forEach((fr, f) => { for (let i = 0; i < N * 3; i++) deltas[f * N * 3 + i] = fr[i] - rest[i]; });
    return { meta, rest: Float32Array.from(rest), deltas };
  }
}

// Müller et al. 2016 rotation extraction (warm-started quaternion per vertex), on
// A = sum_j (p'_i - p'_j)(p_i - p_j)^T. Writes row-major 3x3 R_i into rot.
function localStep(N, rest, cur, off, adj, q, rot) {
  for (let i = 0; i < N; i++) {
    let a00 = 0, a01 = 0, a02 = 0, a10 = 0, a11 = 0, a12 = 0, a20 = 0, a21 = 0, a22 = 0;
    const px = rest[i * 3], py = rest[i * 3 + 1], pz = rest[i * 3 + 2], cx = cur[i * 3], cy = cur[i * 3 + 1], cz = cur[i * 3 + 2];
    for (let e = off[i]; e < off[i + 1]; e++) {
      const j = adj[e];
      const ex = px - rest[j * 3], ey = py - rest[j * 3 + 1], ez = pz - rest[j * 3 + 2];
      const fx = cx - cur[j * 3], fy = cy - cur[j * 3 + 1], fz = cz - cur[j * 3 + 2];
      a00 += fx * ex; a01 += fx * ey; a02 += fx * ez; a10 += fy * ex; a11 += fy * ey; a12 += fy * ez; a20 += fz * ex; a21 += fz * ey; a22 += fz * ez;
    }
    let qx = q[i * 4], qy = q[i * 4 + 1], qz = q[i * 4 + 2], qw = q[i * 4 + 3];
    let r00, r01, r02, r10, r11, r12, r20, r21, r22;
    for (let it = 0; it < 12; it++) {
      r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qz * qw); r02 = 2 * (qx * qz + qy * qw);
      r10 = 2 * (qx * qy + qz * qw); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qx * qw);
      r20 = 2 * (qx * qz - qy * qw); r21 = 2 * (qy * qz + qx * qw); r22 = 1 - 2 * (qx * qx + qy * qy);
      // omega = sum_k cross(R col_k, A col_k) / |sum_k dot(R col_k, A col_k)|
      const wx = (r10 * a20 - r20 * a10) + (r11 * a21 - r21 * a11) + (r12 * a22 - r22 * a12);
      const wy = (r20 * a00 - r00 * a20) + (r21 * a01 - r01 * a21) + (r22 * a02 - r02 * a22);
      const wz = (r00 * a10 - r10 * a00) + (r01 * a11 - r11 * a01) + (r02 * a12 - r12 * a02);
      const den = Math.abs(r00 * a00 + r10 * a10 + r20 * a20 + r01 * a01 + r11 * a11 + r21 * a21 + r02 * a02 + r12 * a12 + r22 * a22) + 1e-12;
      const ox = wx / den, oy = wy / den, oz = wz / den; const w = Math.hypot(ox, oy, oz);
      if (w < 1e-9) break;
      const h = w / 2, sn = Math.sin(h) / w, dx = ox * sn, dy = oy * sn, dz = oz * sn, dw = Math.cos(h);
      const nx = dw * qx + dx * qw + dy * qz - dz * qy, ny = dw * qy - dx * qz + dy * qw + dz * qx, nz = dw * qz + dx * qy - dy * qx + dz * qw, nw = dw * qw - dx * qx - dy * qy - dz * qz;
      const l = Math.hypot(nx, ny, nz, nw); qx = nx / l; qy = ny / l; qz = nz / l; qw = nw / l;
    }
    q[i * 4] = qx; q[i * 4 + 1] = qy; q[i * 4 + 2] = qz; q[i * 4 + 3] = qw;
    r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qz * qw); r02 = 2 * (qx * qz + qy * qw);
    r10 = 2 * (qx * qy + qz * qw); r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qx * qw);
    r20 = 2 * (qx * qz - qy * qw); r21 = 2 * (qy * qz + qx * qw); r22 = 1 - 2 * (qx * qx + qy * qy);
    const o = i * 9; rot[o] = r00; rot[o + 1] = r01; rot[o + 2] = r02; rot[o + 3] = r10; rot[o + 4] = r11; rot[o + 5] = r12; rot[o + 6] = r20; rot[o + 7] = r21; rot[o + 8] = r22;
  }
}

// (L + lam*D) x = b + lam*D*guess over free vertices, constrained ones held. Jacobi-preconditioned CG.
function globalStep(N, rest, cur, guess, off, adj, deg, fixed, rot, lam) {
  const b = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) {
    if (fixed[i]) continue; const o = i * 9; let bx = 0, by = 0, bz = 0;
    for (let e = off[i]; e < off[i + 1]; e++) {
      const j = adj[e], p = j * 9;
      const ex = rest[i * 3] - rest[j * 3], ey = rest[i * 3 + 1] - rest[j * 3 + 1], ez = rest[i * 3 + 2] - rest[j * 3 + 2];
      const m00 = (rot[o] + rot[p]) / 2, m01 = (rot[o + 1] + rot[p + 1]) / 2, m02 = (rot[o + 2] + rot[p + 2]) / 2;
      const m10 = (rot[o + 3] + rot[p + 3]) / 2, m11 = (rot[o + 4] + rot[p + 4]) / 2, m12 = (rot[o + 5] + rot[p + 5]) / 2;
      const m20 = (rot[o + 6] + rot[p + 6]) / 2, m21 = (rot[o + 7] + rot[p + 7]) / 2, m22 = (rot[o + 8] + rot[p + 8]) / 2;
      bx += m00 * ex + m01 * ey + m02 * ez; by += m10 * ex + m11 * ey + m12 * ez; bz += m20 * ex + m21 * ey + m22 * ez;
      if (fixed[j]) { bx += cur[j * 3]; by += cur[j * 3 + 1]; bz += cur[j * 3 + 2]; }
    }
    const l = lam * deg[i];
    b[i * 3] = bx + l * guess[i * 3]; b[i * 3 + 1] = by + l * guess[i * 3 + 1]; b[i * 3 + 2] = bz + l * guess[i * 3 + 2];
  }
  const diag = new Float64Array(N); for (let i = 0; i < N; i++) diag[i] = deg[i] * (1 + lam) || 1;
  const Ax = (x, out) => {
    for (let i = 0; i < N; i++) {
      if (fixed[i]) { out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = 0; continue; }
      let sx = diag[i] * x[i * 3], sy = diag[i] * x[i * 3 + 1], sz = diag[i] * x[i * 3 + 2];
      for (let e = off[i]; e < off[i + 1]; e++) { const j = adj[e]; if (fixed[j]) continue; sx -= x[j * 3]; sy -= x[j * 3 + 1]; sz -= x[j * 3 + 2]; }
      out[i * 3] = sx; out[i * 3 + 1] = sy; out[i * 3 + 2] = sz;
    }
  };
  const x = cur, r = new Float64Array(N * 3), z = new Float64Array(N * 3), p = new Float64Array(N * 3), Ap = new Float64Array(N * 3);
  Ax(x, Ap); let rz = 0, bn = 0;
  for (let i = 0; i < N * 3; i++) { const fr = fixed[(i / 3) | 0]; r[i] = fr ? 0 : b[i] - Ap[i]; z[i] = r[i] / diag[(i / 3) | 0]; p[i] = z[i]; rz += r[i] * z[i]; bn += fr ? 0 : b[i] * b[i]; }
  const tol = 1e-10 * (bn || 1);
  for (let it = 0; it < 300 && rz > tol; it++) {
    Ax(p, Ap); let pAp = 0; for (let i = 0; i < N * 3; i++) pAp += p[i] * Ap[i];
    const alpha = rz / (pAp || 1e-30); let rz2 = 0;
    for (let i = 0; i < N * 3; i++) { x[i] += alpha * p[i]; r[i] -= alpha * Ap[i]; z[i] = r[i] / diag[(i / 3) | 0]; rz2 += r[i] * z[i]; }
    const beta = rz2 / rz; rz = rz2; for (let i = 0; i < N * 3; i++) p[i] = z[i] + beta * p[i];
  }
}

// ---------------------------------------------------------------- motion library
// Each motion: (t, ctx) => { group: Matrix4 }. All are cycles that return to rest at t = k/rate,
// so a bake with duration = n/rate loops cleanly. Axes are root-local (y up, character faces +z).
const rotAbout = (THREE, pivot, axis, angle) => {
  const T = new THREE.Matrix4().makeTranslation(pivot[0], pivot[1], pivot[2]);
  const R = new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...axis).normalize(), angle);
  return T.multiply(R).multiply(new THREE.Matrix4().makeTranslation(-pivot[0], -pivot[1], -pivot[2]));
};
const cyc = (t, rate) => 0.5 - 0.5 * Math.cos(2 * Math.PI * rate * t); // 0 -> 1 -> 0
const osc = (t, rate) => Math.sin(2 * Math.PI * rate * t);             // 0 -> 1 -> 0 -> -1 -> 0
const has = (ctx, g) => ctx.names.includes(g);

export const MOTIONS = {
  // both wings up/down about their shoulder joints (roll about z, mirrored by side)
  flap: ({ rate = 2, amp = 0.9, groups = ['wingL', 'wingR'] } = {}) => (t, ctx) => {
    const out = {};
    for (const g of groups) if (has(ctx, g)) { const pv = ctx.pivot(g); const side = Math.sign(pv.centroid[0] - pv.joint[0]) || 1; out[g] = rotAbout(ctx.THREE, pv.joint, [0, 0, 1], side * amp * cyc(t, rate)); }
    return out;
  },
  // one wing waves hello: up, then side-to-side
  wave: ({ rate = 1, amp = 1.2, group = 'wingR' } = {}) => (t, ctx) => {
    if (!has(ctx, group)) return {}; const pv = ctx.pivot(group); const side = Math.sign(pv.centroid[0] - pv.joint[0]) || 1;
    const lift = rotAbout(ctx.THREE, pv.joint, [0, 0, 1], side * amp * cyc(t, rate));
    return { [group]: lift.multiply(rotAbout(ctx.THREE, pv.centroid, [0, 1, 0], 0.35 * osc(t, rate * 3) * cyc(t, rate))) };
  },
  // pigeon head bob / peck: head pitches forward about the neck and pushes out
  peck: ({ rate = 2, amp = 0.45, push = 0.06, group = 'head' } = {}) => (t, ctx) => {
    if (!has(ctx, group)) return {}; const pv = ctx.pivot(group); const k = cyc(t, rate);
    const M = rotAbout(ctx.THREE, pv.joint, [1, 0, 0], amp * k); M.premultiply(new ctx.THREE.Matrix4().makeTranslation(0, 0, push * ctx.rig.size * k));
    return { [group]: M };
  },
  // look left, look right
  lookAround: ({ rate = 0.5, amp = 0.5, tilt = 0.12, group = 'head' } = {}) => (t, ctx) => {
    if (!has(ctx, group)) return {}; const pv = ctx.pivot(group);
    return { [group]: rotAbout(ctx.THREE, pv.joint, [0, 1, 0], amp * osc(t, rate)).multiply(rotAbout(ctx.THREE, pv.joint, [0, 0, 1], tilt * osc(t, rate * 2))) };
  },
  // nervous shiver: tiny fast wobble on every listed group
  shiver: ({ rate = 9, amp = 0.05, groups = ['head', 'wingL', 'wingR', 'tail'] } = {}) => (t, ctx) => {
    const out = {};
    groups.forEach((g, n) => { if (has(ctx, g)) { const pv = ctx.pivot(g); out[g] = rotAbout(ctx.THREE, pv.joint, [n % 2, 1 - (n % 2), 0.3], amp * osc(t + n * 0.037, rate)); } });
    return out;
  },
  // tail wag side to side
  wag: ({ rate = 3, amp = 0.5, group = 'tail' } = {}) => (t, ctx) => {
    if (!has(ctx, group)) return {}; const pv = ctx.pivot(group);
    return { [group]: rotAbout(ctx.THREE, pv.joint, [0, 1, 0], amp * osc(t, rate)) };
  },
  // breathing: the chest handle swells a little (volume-ish, ARAP spreads it)
  breathe: ({ rate = 0.6, amp = 0.04, group = 'chest' } = {}) => (t, ctx) => {
    if (!has(ctx, group)) return {}; const c = ctx.pivot(group).centroid; const s = 1 + amp * cyc(t, rate);
    const M = new ctx.THREE.Matrix4().makeTranslation(...c).multiply(new ctx.THREE.Matrix4().makeScale(s, 1 + amp * 0.5 * cyc(t, rate), s)).multiply(new ctx.THREE.Matrix4().makeTranslation(-c[0], -c[1], -c[2]));
    return { [group]: M };
  },
};

// Layer motions. When two motions drive the same group their transforms are composed (later on top).
export const combine = (...motions) => (t, ctx) => {
  const out = {};
  for (const m of motions) for (const [g, M] of Object.entries(m(t, ctx))) out[g] = out[g] ? M.clone().multiply(out[g]) : M;
  return out;
};

// ---------------------------------------------------------------- 4-side check
// Renders the rig at the given times from front, right, back, left into one canvas
// (rows = times, columns = views). Returns a canvas; call .toDataURL() to save it.
export function fourViewSheet(THREE, renderer, scene, target, { times = [0], baked, rig, applyOpts = {}, cell = 320, distance } = {}) {
  const box = new THREE.Box3().setFromObject(target); const c = box.getCenter(new THREE.Vector3()); const r = box.getSize(new THREE.Vector3()).length() / 2;
  const cam = new THREE.PerspectiveCamera(30, 1, 0.01, 100); const d = distance ?? r / Math.sin((15 * Math.PI) / 180) * 1.1;
  const sheet = document.createElement('canvas'); sheet.width = cell * 4; sheet.height = cell * times.length; const sx = sheet.getContext('2d');
  const prevTarget = renderer.getRenderTarget();
  const rt = new THREE.WebGLRenderTarget(cell, cell); rt.texture.colorSpace = THREE.SRGBColorSpace; const px = new Uint8Array(cell * cell * 4); const img = sx.createImageData(cell, cell);
  times.forEach((t, row) => {
    if (baked && rig) rig.apply(baked, t, applyOpts);
    [0, 90, 180, 270].forEach((deg, col) => {
      const a = (deg * Math.PI) / 180; cam.position.set(c.x + d * Math.sin(a), c.y + d * 0.18, c.z + d * Math.cos(a)); cam.lookAt(c);
      renderer.setRenderTarget(rt); renderer.render(scene, cam); renderer.readRenderTargetPixels(rt, 0, 0, cell, cell, px);
      for (let y = 0; y < cell; y++) img.data.set(px.subarray((cell - 1 - y) * cell * 4, (cell - y) * cell * 4), y * cell * 4);
      sx.putImageData(img, col * cell, row * cell);
    });
  });
  renderer.setRenderTarget(prevTarget); rt.dispose();
  return sheet;
}
