// Export a procedural three.js rig (e.g. Gary) as an Animate3D-ready mesh folder:
//   base.obj, base.mtl, texture_diffuse.png, texture_normal.png, texture_metallic.png,
//   texture_roughness.png, texture_pbr.png
//
// Animate3D's mesh2gaussian.py needs a UV-textured OBJ (it averages the texture
// onto vertices). Our rigs use flat material colours, so we bake every colour into
// a small palette texture and point each face's UVs at its colour cell.
//
// Vertices are welded by position inside each mesh. That matters: Animate3D's ARAP
// loss links vertices along mesh edges, so a sphere exported as a soup of split
// triangles would tear apart. Separate parts (eyes, beak, legs) stay separate
// components; Animate3D still moves them from the video, but nothing holds them to
// the body. For tighter results remesh into one surface first (see the skill doc).
//
// Usage (browser, after the rig is posed):
//   import { rigToAnimate3DObj } from './rig-to-obj.js';
//   const out = rigToAnimate3DObj(THREE, gary.root, { normalize: true });
//   // out.files: { 'base.obj': text, 'base.mtl': text, 'texture_diffuse.png': dataURL, ... }
//   // out.transform: { center, scale } -> place the animated pack back: pos = p / scale + center

export function rigToAnimate3DObj(THREE, root, opts = {}) {
  const cell = opts.cellPx ?? 8, cols = 16;
  const weldEps = opts.weldEps ?? 1e-5;
  root.updateMatrixWorld(true);

  const palette = []; const palIndex = new Map();
  const colorOf = (m) => {
    const c = m && m.color ? m.color : new THREE.Color(1, 1, 1);
    const hex = '#' + c.getHexString(THREE.SRGBColorSpace ?? undefined);
    if (!palIndex.has(hex)) { palIndex.set(hex, palette.length); palette.push(hex); }
    return palIndex.get(hex);
  };
  const isVisible = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
  const skip = opts.skip || (() => false);

  const V = []; const F = []; // F: [a, b, c, paletteIdx]
  let skipped = 0;
  root.traverse((o) => {
    if (!o.isMesh || o.isInstancedMesh || o.isSkinnedMesh || !isVisible(o) || skip(o)) { if (o.isInstancedMesh || o.isSkinnedMesh) skipped++; return; }
    const g = o.geometry; const posA = g.attributes.position; if (!posA) return;
    const mw = o.matrixWorld; const flip = mw.determinant() < 0;
    const local = new Map(); const remap = new Int32Array(posA.count);
    const p = new THREE.Vector3();
    for (let i = 0; i < posA.count; i++) {
      p.fromBufferAttribute(posA, i).applyMatrix4(mw);
      const key = `${Math.round(p.x / weldEps)},${Math.round(p.y / weldEps)},${Math.round(p.z / weldEps)}`;
      let id = local.get(key);
      if (id === undefined) { id = V.length; V.push([p.x, p.y, p.z]); local.set(key, id); }
      remap[i] = id;
    }
    const index = g.index ? g.index.array : null;
    const triCount = (index ? index.length : posA.count) / 3;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    const groups = g.groups && g.groups.length ? g.groups : [{ start: 0, count: triCount * 3, materialIndex: 0 }];
    for (const gr of groups) {
      const pal = colorOf(mats[gr.materialIndex ?? 0] || mats[0]);
      for (let k = gr.start; k < gr.start + gr.count; k += 3) {
        const i0 = index ? index[k] : k, i1 = index ? index[k + 1] : k + 1, i2 = index ? index[k + 2] : k + 2;
        const a = remap[i0], b = remap[i1], c = remap[i2];
        if (a === b || b === c || a === c) continue; // degenerate after weld (sphere poles)
        F.push(flip ? [a, c, b, pal] : [a, b, c, pal]);
      }
    }
  });
  if (!V.length) throw new Error('rigToAnimate3DObj: no visible meshes');

  // Optional normalise to Animate3D's expected range (Rodin-style, about [-1, 1]).
  let center = [0, 0, 0], scale = 1;
  if (opts.normalize !== false) {
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (const v of V) for (let j = 0; j < 3; j++) { mn[j] = Math.min(mn[j], v[j]); mx[j] = Math.max(mx[j], v[j]); }
    center = mn.map((m, j) => (m + mx[j]) / 2);
    scale = 2 / Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
  }

  const rows = Math.ceil(palette.length / cols);
  const lines = ['# exported by OpenMontage rig-to-obj.js for Animate3D', 'mtllib base.mtl', 'usemtl Material'];
  for (const v of V) lines.push(`v ${((v[0] - center[0]) * scale).toFixed(6)} ${((v[1] - center[1]) * scale).toFixed(6)} ${((v[2] - center[2]) * scale).toFixed(6)}`);
  palette.forEach((_, i) => {
    const u = ((i % cols) + 0.5) / cols, vv = 1 - (Math.floor(i / cols) + 0.5) / rows;
    lines.push(`vt ${u.toFixed(6)} ${vv.toFixed(6)}`);
  });
  for (const [a, b, c, t] of F) lines.push(`f ${a + 1}/${t + 1} ${b + 1}/${t + 1} ${c + 1}/${t + 1}`);

  const mtl = [
    'newmtl Material', 'Ka 1.000000 1.000000 1.000000', 'Kd 1.000000 1.000000 1.000000', 'Ks 0.500000 0.500000 0.500000',
    'Ns 96.078431', 'Ni 1.000000', 'd 1.000000', 'illum 2', 'map_Kd texture_diffuse.png', 'map_Bump texture_normal.png',
    'map_Ks texture_metallic.png', 'map_Ns texture_roughness.png', 'map_Pr texture_pbr.png', '',
  ].join('\n');

  const files = { 'base.obj': lines.join('\n') + '\n', 'base.mtl': mtl };
  if (typeof document !== 'undefined') {
    const canvas = (w, h, draw) => { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); return c.toDataURL('image/png'); };
    files['texture_diffuse.png'] = canvas(cols * cell, rows * cell, (x) => palette.forEach((hex, i) => { x.fillStyle = hex; x.fillRect((i % cols) * cell, Math.floor(i / cols) * cell, cell, cell); }));
    const flat = (col) => canvas(cols * cell, rows * cell, (x, w, h) => { x.fillStyle = col; x.fillRect(0, 0, w, h); });
    files['texture_normal.png'] = flat('#8080ff');
    files['texture_metallic.png'] = flat('#000000');
    files['texture_roughness.png'] = flat('#999999');
    files['texture_pbr.png'] = flat('#000000');
  }
  return {
    files, palette,
    stats: { vertices: V.length, triangles: F.length, colors: palette.length, skippedMeshes: skipped },
    transform: { center, scale },
  };
}
