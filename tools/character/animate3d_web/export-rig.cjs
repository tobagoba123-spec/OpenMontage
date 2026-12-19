// Headless runner: open a three.js page, run rigToAnimate3DObj on a rig, write the
// Animate3D mesh folder to disk.
//
//   node export-rig.cjs <serve_root> <page.html> <out_dir> "<async js returning rigToAnimate3DObj(...) output>"
//
// Example (a film page that defines makeGary and exposes window.THREE + window.rigToAnimate3DObj):
//   node export-rig.cjs ./src film.html ./gary_obj "(() => { const g = makeGary(); finishGary(g); return rigToAnimate3DObj(THREE, g.root); })()"
const { chromium } = require('playwright');
const http = require('http'); const fs = require('fs'); const path = require('path');

const [, , rootArg, page, outDir, expr] = process.argv;
if (!rootArg || !page || !outDir || !expr) { console.error('usage: node export-rig.cjs <serve_root> <page.html> <out_dir> "<js>"'); process.exit(2); }
const root = path.resolve(rootArg);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.bin': 'application/octet-stream' };
const srv = http.createServer((q, r) => {
  const f = path.join(root, decodeURIComponent(q.url.split('?')[0]));
  if (!f.startsWith(root) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r);
});
srv.listen(0, async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  try {
    const p = await b.newPage();
    p.on('pageerror', (e) => console.log('ERR', e.message));
    await p.goto(`http://localhost:${srv.address().port}/${page}`);
    await p.waitForFunction(() => window.ready !== undefined, null, { timeout: 60000 });
    await p.evaluate(() => window.ready);
    const out = await p.evaluate(expr);
    fs.mkdirSync(outDir, { recursive: true });
    for (const [name, data] of Object.entries(out.files)) {
      const buf = data.startsWith('data:') ? Buffer.from(data.split(',')[1], 'base64') : Buffer.from(data, 'utf8');
      fs.writeFileSync(path.join(outDir, name), buf);
    }
    fs.writeFileSync(path.join(outDir, 'export-info.json'), JSON.stringify({ stats: out.stats, transform: out.transform, palette: out.palette }, null, 2));
    console.log('wrote', outDir, JSON.stringify(out.stats));
  } finally { await b.close(); srv.close(); }
});
