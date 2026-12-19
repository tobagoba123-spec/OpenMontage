// Animate3D pack player for three.js films.
//
// Plays the .a3d.json/.a3d.bin pack written by the `animate3d_web_pack` tool
// (tools/character/animate3d.py). Animate3D only gives 16 frames at ~10 fps, so
// this player adds what a cartoon needs on top:
//   * Catmull-Rom interpolation between frames -> smooth 60 fps, no stepping
//   * amplitude   -> exaggerate (>1) or calm (<1) the motion around the rest pose
//                    (Animate3D trades motion size for shape fidelity via ARAP;
//                    pushing amplitude here is cheaper than retraining)
//   * loop modes  -> 'wrap', 'pingpong' (seamless even if the clip does not loop), 'once'
//   * timeWarp    -> any easing (holds, anticipation, snap) over the clip's 0..1 time
//   * weights     -> per-vertex mask so only part of the mesh moves (e.g. wings only)
//
// Deterministic: setTime(t) depends only on t, so it fits our frame-by-frame renders.
//
// Usage:
//   import * as THREE from 'three';
//   import { loadAnimate3D } from './animate3d-player.js';
//   const clip = await loadAnimate3D(THREE, 'gary_flap.a3d.json', { texture: 'texture_diffuse.png' });
//   scene.add(clip.mesh);
//   // per frame:
//   clip.setTime(t, { duration: 1.2, loop: 'pingpong', amplitude: 1.4 });

export async function loadAnimate3D(THREE, jsonUrl, opts = {}) {
  const meta = await (await fetch(jsonUrl)).json();
  const binUrl = new URL(meta.bin, new URL(jsonUrl, location.href)).href;
  const buffer = await (await fetch(binUrl)).arrayBuffer();
  let map = null;
  if (opts.texture) {
    map = await new THREE.TextureLoader().loadAsync(opts.texture);
    map.colorSpace = THREE.SRGBColorSpace;
    map.flipY = true;
    if (opts.nearestTexture) { map.magFilter = map.minFilter = THREE.NearestFilter; map.generateMipmaps = false; }
  }
  return new Animate3DClip(THREE, meta, buffer, { ...opts, map });
}

export class Animate3DClip {
  constructor(THREE, meta, buffer, opts = {}) {
    if (new TextDecoder().decode(new Uint8Array(buffer, 0, 4)) !== 'A3D1') throw new Error('not an Animate3D pack');
    this.meta = meta;
    const L = meta.layout;
    const f32 = (k, n) => new Float32Array(buffer.slice(L[k].byteOffset, L[k].byteOffset + n * 4));
    this.N = meta.vertexCount;
    this.F = meta.frameCount;
    this.rest = f32('rest', this.N * 3);
    this.deltas = f32('deltas', this.F * this.N * 3);
    const geo = new THREE.BufferGeometry();
    this.pos = new THREE.BufferAttribute(new Float32Array(this.rest), 3);
    geo.setAttribute('position', this.pos);
    if (meta.hasUV) geo.setAttribute('uv', new THREE.BufferAttribute(f32('uv', this.N * 2), 2));
    if (meta.hasColor) geo.setAttribute('color', new THREE.BufferAttribute(f32('color', this.N * 3), 3));
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer.slice(L.index.byteOffset, L.index.byteOffset + meta.indexCount * 4)), 1));
    geo.computeVertexNormals();
    this.geometry = geo;
    const material = opts.material || new THREE.MeshStandardMaterial({
      map: opts.map || null, vertexColors: !!meta.hasColor && !opts.map, roughness: 0.6,
    });
    this.mesh = new THREE.Mesh(geo, material);
    this.weights = null;
  }

  // Per-vertex 0..1 mask, e.g. from a function of the rest position: clip.setWeights((x,y,z)=> x>0.2?1:0)
  setWeights(fn) {
    const w = new Float32Array(this.N);
    for (let i = 0; i < this.N; i++) w[i] = fn(this.rest[i * 3], this.rest[i * 3 + 1], this.rest[i * 3 + 2], i);
    this.weights = w;
  }

  // Map seconds -> continuous frame index according to loop mode.
  frameAt(t, o = {}) {
    const F = this.F;
    const duration = o.duration ?? F / (this.meta.sourceFps || 10);
    const loop = o.loop ?? 'wrap';
    let u = (t - (o.start ?? 0)) / duration;
    if (loop === 'once') u = Math.min(Math.max(u, 0), 1);
    else if (loop === 'pingpong') { u = ((u % 2) + 2) % 2; if (u > 1) u = 2 - u; }
    else u = ((u % 1) + 1) % 1;
    if (o.timeWarp) u = o.timeWarp(u);
    // 'wrap' spans all F frames and returns to 0; others end on the last frame.
    return loop === 'wrap' ? u * F : u * (F - 1);
  }

  setTime(t, o = {}) {
    const f = this.frameAt(t, o);
    this.setFrame(f, o);
  }

  // Continuous frame index; Catmull-Rom through neighbouring frames.
  setFrame(f, o = {}) {
    const F = this.F, N = this.N, D = this.deltas, R = this.rest, P = this.pos.array, W = this.weights;
    const amp = o.amplitude ?? 1;
    const wrap = (o.loop ?? 'wrap') === 'wrap';
    const idx = (k) => (wrap ? ((k % F) + F) % F : Math.min(Math.max(k, 0), F - 1));
    const i1 = Math.floor(f), s = f - i1;
    const a = idx(i1 - 1) * N * 3, b = idx(i1) * N * 3, c = idx(i1 + 1) * N * 3, d = idx(i1 + 2) * N * 3;
    const s2 = s * s, s3 = s2 * s;
    const wa = -0.5 * s3 + s2 - 0.5 * s, wb = 1.5 * s3 - 2.5 * s2 + 1, wc = -1.5 * s3 + 2 * s2 + 0.5 * s, wd = 0.5 * s3 - 0.5 * s2;
    for (let v = 0; v < N; v++) {
      const k = amp * (W ? W[v] : 1);
      for (let j = 0; j < 3; j++) {
        const q = v * 3 + j;
        P[q] = R[q] + k * (wa * D[a + q] + wb * D[b + q] + wc * D[c + q] + wd * D[d + q]);
      }
    }
    this.pos.needsUpdate = true;
    if (o.normals !== false) this.geometry.computeVertexNormals();
  }
}
