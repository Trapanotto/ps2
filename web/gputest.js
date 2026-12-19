// Replays GS recordings through the software and the WebGPU renderer and compares the results
// (see gputest.html). URL parameters: wasm, dump, frames, every, resync=0, auto=run|bench|synth,
// save=<name> (with `serve.mjs --save /save=<dir>`: per compared frame <name>_fNNNN.png with
// software | WebGPU | difference side by side, and the log as <name>.txt), from=<n> (compare only
// frames after n).

import { createGpuRenderer } from './gpu.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
$('wasm').value = params.get('wasm') || '/gsr/ps2_core.wasm';
$('dump').value = params.get('dump') || '/dumps/gs1200.dump';
if (params.get('frames')) $('frames').value = params.get('frames');
if (params.get('every')) $('every').value = params.get('every');
if (params.get('resync') === '0') $('resync').checked = false;
if (params.get('show') === '0') $('show').checked = false;

const logEl = $('log');
const lines = [];
function log(s) {
  lines.push(s);
  logEl.textContent = lines.join('\n');
  logEl.scrollTop = logEl.scrollHeight;
  console.log(s);
}
window.gputestLog = lines;

let gpu = null;
async function renderer() {
  if (!gpu) {
    gpu = await createGpuRenderer({});
    const i = gpu.adapterInfo;
    log(`WebGPU: ${i.vendor || '?'} ${i.architecture || ''} ${i.description || ''} | Zeitstempel: ${gpu.hasTimestamps ? 'ja' : 'nein'}`);
  }
  return gpu;
}

async function loadCore(url, dumpBytes) {
  const bytes = await (await fetch(url, { cache: 'no-store' })).arrayBuffer();
  const mod = await WebAssembly.compile(bytes);
  const env = {};
  for (const imp of WebAssembly.Module.imports(mod)) if (imp.kind === 'function') env[imp.name] = () => 0;
  const inst = await WebAssembly.instantiate(mod, { env });
  const x = inst.exports;
  if (!x.gsr2_run) throw new Error('Modul ohne Testexporte (mit RUSTFLAGS="--cfg gs_replay_wasm" bauen)');
  const p = x.ps2_alloc(dumpBytes.length);
  new Uint8Array(x.memory.buffer, p, dumpBytes.length).set(dumpBytes);
  x.gsr_init(p, dumpBytes.length);
  return x;
}

// Submits the recorded package; returns its size in bytes (ops, primitives, states, tiles,
// index, upload).
function submitPkg(x, g) {
  const pkg = x.gsr2_pkg();
  const h = new Uint32Array(x.memory.buffer, pkg, 24);
  const bytes = (h[1] + h[3] + h[5] + h[7] + h[9]) * 4 + h[11];
  g.submit(x.memory, pkg, { vramPtr: x.gsr2_vram_ptr(), clutPtr: x.gsr2_clut_ptr() });
  x.gsr2_consumed();
  return bytes;
}

// Stores a PNG of software | WebGPU | difference (x8, green where > 2) under /save/.
async function saveImage(name, w, h, sw, gp) {
  const c = new OffscreenCanvas(w * 3, h);
  const cx = c.getContext('2d');
  cx.putImageData(new ImageData(new Uint8ClampedArray(sw), w, h), 0, 0);
  if (gp && gp.w === w && gp.h === h) {
    cx.putImageData(new ImageData(new Uint8ClampedArray(gp.rgba), w, h), w, 0);
    cx.putImageData(new ImageData(diffImage(sw, gp.rgba), w, h), 2 * w, 0);
  }
  const blob = await c.convertToBlob({ type: 'image/png' });
  await fetch(`/save/${name}.png`, { method: 'PUT', body: blob });
}

// ---- comparison ----
function cmpVram(a, b) {
  let diff = 0, maxd = 0;
  const pages = new Map();
  for (let i = 0; i < a.length; i++) {
    const u = a[i], v = b[i];
    if (u === v) continue;
    diff++;
    for (let s = 0; s < 32; s += 8) maxd = Math.max(maxd, Math.abs(((u >>> s) & 255) - ((v >>> s) & 255)));
    const p = i >> 11;
    pages.set(p, (pages.get(p) || 0) + 1);
  }
  const top = [...pages.entries()].sort((p, q) => q[1] - p[1]).slice(0, 6).map(([p, n]) => `${p}:${n}`).join(' ');
  return { diff, maxd, exact: 100 * (1 - diff / a.length), top };
}

function cmpImage(sw, w, h, gp) {
  if (!gp || gp.w !== w || gp.h !== h) return { sizeMismatch: true, gw: gp && gp.w, gh: gp && gp.h };
  let diff = 0, maxd = 0, big = 0, sum = 0;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  const hist = new Array(9).fill(0);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      let d = 0;
      for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(sw[o + c] - gp.rgba[o + c]));
      if (!d) continue;
      diff++;
      sum += d;
      maxd = Math.max(maxd, d);
      hist[Math.min(8, Math.ceil(Math.log2(d + 1)))]++;
      if (d > 2) big++;
      x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
    }
  }
  return { diff, maxd, big, mean: sum / (w * h), exact: 100 * (1 - diff / (w * h)), box: x1 < 0 ? '-' : `${x0},${y0}-${x1},${y1}`, hist };
}

function show(id, w, h, rgba, scale = 0.5) {
  if (!$('show').checked) return;
  const c = $(id);
  const tmp = new OffscreenCanvas(w, h);
  tmp.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  c.width = Math.round(w * scale);
  c.height = Math.round(h * scale);
  c.getContext('2d').drawImage(tmp, 0, 0, c.width, c.height);
}

function diffImage(sw, gp) {
  const out = new Uint8ClampedArray(sw.length);
  for (let i = 0; i < sw.length; i += 4) {
    let d = 0;
    for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(sw[i + c] - gp[i + c]));
    out[i] = d ? Math.min(255, 64 + d * 8) : 0;
    out[i + 1] = d > 2 ? 255 : 0;
    out[i + 2] = 0;
    out[i + 3] = 255;
  }
  return out;
}

// Replays `frames` frames of `dumpUrl` through both renderers; returns a summary.
async function compare(dumpUrl, frames, every, resync, label = dumpUrl) {
  const g = await renderer();
  const dump = new Uint8Array(await (await fetch(dumpUrl, { cache: 'no-store' })).arrayBuffer());
  const x = await loadCore($('wasm').value, dump);
  const sum = { vramMin: 100, dispMin: 100, maxdV: 0, maxdD: 0, frames: 0, worst: null, bigPx: 0, diffPx: 0 };
  const save = params.get('save');
  const from = Number(params.get('from') || 0);
  const st = [0, 1, 2, 8, 9];
  let st0 = st.map((i) => x.gsr2_stat(i));
  let pkgBytes = 0, pkgFrames = 0;
  for (let f = 1; f <= frames; f++) {
    if (x.gsr_run(1) === 0) break;
    x.gsr2_run(1);
    pkgBytes += submitPkg(x, g);
    pkgFrames++;
    sum.frames = f;
    if (f <= from || (f % every !== 0 && f !== frames)) continue;
    const st1 = st.map((i) => x.gsr2_stat(i));
    const d = st1.map((v, k) => (v - st0[k]) / pkgFrames);
    const pstat = `je Bild: ${d[0].toFixed(1)} Batches, ${d[1].toFixed(0)} Prims, ${d[2].toFixed(0)} Kachelref., ${d[3].toFixed(1)} Ops, Upload ${(d[4] / 1024).toFixed(0)} KB, Paket ${(pkgBytes / pkgFrames / 1024).toFixed(0)} KB`;
    st0 = st1;
    pkgBytes = 0;
    pkgFrames = 0;
    const [vg, dg] = [await g.readVram(), await g.readDisplay()];
    const vs = new Uint32Array(x.memory.buffer, x.gsr_vram_ptr(), 1 << 20);
    const cv = cmpVram(vs, vg);
    const sz = x.gsr_out_size();
    const w = sz & 0xFFFF, h = sz >>> 16;
    const swImg = new Uint8Array(x.memory.buffer, x.gsr_out_ptr(), w * h * 4).slice();
    const cd = cmpImage(swImg, w, h, dg);
    show('cs', w, h, swImg);
    if (dg) show('cg', dg.w, dg.h, dg.rgba);
    if (dg && !cd.sizeMismatch) show('cd', w, h, diffImage(swImg, dg.rgba));
    const dtxt = cd.sizeMismatch ? `Größe ${w}x${h} / GPU ${cd.gw}x${cd.gh}` :
      `Bild ${cd.exact.toFixed(3)} % exakt, ${cd.diff} px abweichend (${cd.big} > 2), max ${cd.maxd}, Mittel ${cd.mean.toFixed(4)}, Bereich ${cd.box}, log2-Hist [${cd.hist.join(' ')}]`;
    log(`${label} Bild ${f}: VRAM ${cv.exact.toFixed(4)} % exakt (${cv.diff} Worte, max Byte-Diff ${cv.maxd}, Seiten ${cv.top || '-'}) | ${dtxt} | ${pstat}`);
    if (save) await saveImage(`${save}_f${String(f).padStart(4, '0')}`, w, h, swImg, dg);
    if (cv.exact < sum.vramMin) sum.worst = f;
    sum.vramMin = Math.min(sum.vramMin, cv.exact);
    sum.maxdV = Math.max(sum.maxdV, cv.maxd);
    if (!cd.sizeMismatch) {
      sum.dispMin = Math.min(sum.dispMin, cd.exact);
      sum.maxdD = Math.max(sum.maxdD, cd.maxd);
      sum.bigPx = Math.max(sum.bigPx, cd.big);
      sum.diffPx = Math.max(sum.diffPx, cd.diff);
    } else sum.dispMin = -1;
    if (resync) x.gsr2_resync();
  }
  if (g.errors.length) log(`WebGPU-Fehler: ${g.errors.join(' | ')}`);
  return sum;
}

// GPU path only: recording CPU time, submit CPU time and GPU time per frame.
async function bench(dumpUrl, frames, seg = 100) {
  const g = await renderer();
  const dump = new Uint8Array(await (await fetch(dumpUrl, { cache: 'no-store' })).arrayBuffer());
  const x = await loadCore($('wasm').value, dump);
  // Software reference timing on the same frames.
  let f = 0;
  while (f < frames) {
    const n = Math.min(seg, frames - f);
    let rec = 0, sub = 0, sw = 0, gsum = 0, gn = 0, wall = 0;
    const st0 = [0, 2, 6, 8].map((i) => x.gsr2_stat(i));
    for (let k = 0; k < n; k++) {
      let t = performance.now();
      if (x.gsr_run(1) === 0) { f = frames; break; }
      sw += performance.now() - t;
      t = performance.now();
      x.gsr2_run(1);
      const pkg = x.gsr2_pkg();
      rec += performance.now() - t;
      t = performance.now();
      g.submit(x.memory, pkg, { vramPtr: x.gsr2_vram_ptr(), clutPtr: x.gsr2_clut_ptr() });
      x.gsr2_consumed();
      sub += performance.now() - t;
      const before = g.stats.gpuMs;
      await g.idle();
      wall += performance.now() - t;
      // Give the timestamp readback a chance to land.
      await new Promise((r) => setTimeout(r, 0));
      if (g.stats.gpuMs !== null && g.stats.gpuMs !== before) { gsum += g.stats.gpuMs; gn++; }
    }
    const st = [0, 2, 6, 8].map((i, j) => (x.gsr2_stat(i) - st0[j]) / n);
    log(`Bilder ${f + 1}-${f + n}: Software ${(sw / n).toFixed(2)} ms | Aufzeichnung ${(rec / n).toFixed(2)} ms + Übergabe ${(sub / n).toFixed(2)} ms CPU | GPU ${gn ? (gsum / gn).toFixed(2) : '?'} ms (${gn} Messungen), Übergabe bis fertig ${(wall / n).toFixed(2)} ms | ${st[0].toFixed(1)} Batches, ${st[3].toFixed(1)} Ops, ${st[1].toFixed(0)} Kachelreferenzen, ${st[2].toFixed(1)} Teilungen (Feedback)`);
    f += n;
  }
}

// Sustained throughput: packages submitted back to back (at most two in flight, no
// presentation), each one `reps` times. Wall time per package is then the GPU cost when the
// GPU is the bottleneck. CPU = recording + submit of one package.
async function tput(dumpUrl, frames, reps, gap = 0, seg = 100) {
  const g = await renderer();
  const dump = new Uint8Array(await (await fetch(dumpUrl, { cache: 'no-store' })).arrayBuffer());
  const x = await loadCore($('wasm').value, dump);
  let f = 0;
  while (f < frames) {
    const n = Math.min(seg, frames - f);
    let cpu = 0, gsum = 0, gn = 0, idle = 0;
    const t0 = performance.now();
    for (let k = 0; k < n; k++) {
      if (gap) {
        // Pause between frames (as when the CPU emulation takes longer than the GPU work).
        await g.idle();
        const tg = performance.now();
        await new Promise((r) => setTimeout(r, gap));
        idle += performance.now() - tg;
      }
      const before = g.stats.gpuMs;
      let t = performance.now();
      x.gsr2_run(1);
      const pkg = x.gsr2_pkg();
      const src = { vramPtr: x.gsr2_vram_ptr(), clutPtr: x.gsr2_clut_ptr() };
      for (let r = 0; r < reps; r++) {
        while (g.busy()) await g.idle();
        g.submit(x.memory, pkg, src);
      }
      x.gsr2_consumed();
      cpu += performance.now() - t;
      await new Promise((r) => setTimeout(r, 0));
      if (g.stats.gpuMs !== null && g.stats.gpuMs !== before) { gsum += g.stats.gpuMs; gn++; }
    }
    await g.idle();
    const wall = performance.now() - t0 - idle;
    log(`Bilder ${f + 1}-${f + n}: ${(wall / (n * reps)).toFixed(2)} ms je Paket (Wand ohne Pausen, ${reps}x je Bild, Pause ${gap} ms) | Zeitstempel ${gn ? (gsum / gn).toFixed(2) : '?'} ms (${gn}) | CPU ${(cpu / n).toFixed(2)} ms je Bild`);
    f += n;
  }
}

// Per-dispatch GPU times of frames from+1..from+frames.
async function prof(dumpUrl, from, frames) {
  const g = await renderer();
  const dump = new Uint8Array(await (await fetch(dumpUrl, { cache: 'no-store' })).arrayBuffer());
  const x = await loadCore($('wasm').value, dump);
  for (let f = 0; f < from; f++) { x.gsr2_run(1); submitPkg(x, g); }
  await g.idle();
  const byOp = {};
  const draws = [];
  for (let f = 0; f < frames; f++) {
    x.gsr2_run(1);
    const pkg = x.gsr2_pkg();
    const r = await g.profile(x.memory, pkg, { vramPtr: x.gsr2_vram_ptr(), clutPtr: x.gsr2_clut_ptr() }, Number(params.get('reps') || 10));
    x.gsr2_consumed();
    let tot = 0;
    r.forEach((e, i) => {
      const k = ['?', 'draw', 'upload', 'copy', 'clut'][e.op];
      byOp[k] = (byOp[k] || 0) + e.ms;
      tot += e.ms;
      if (e.op === 1) draws.push({ f: from + f + 1, i, n: e.n, ms: e.ms });
    });
    log(`Bild ${from + f + 1}: ${tot.toFixed(2)} ms in ${r.length} Dispatches: ` + r.map((e) => `${['?', 'D', 'U', 'C', 'L'][e.op]}${e.n}:${e.ms.toFixed(2)}`).join(' '));
  }
  log('Summe je Op: ' + Object.entries(byOp).map(([k, v]) => `${k} ${(v / frames).toFixed(2)} ms`).join(', '));
}

async function synth() {
  const list = await (await fetch('/synth/index.json', { cache: 'no-store' })).json();
  const rows = [];
  for (const t of list) {
    const s = await compare(`/synth/${t.file}`, t.frames || 1, 1, false, t.name);
    rows.push(`${t.name.padEnd(28)} VRAM min ${s.vramMin.toFixed(4)} % (max Byte-Diff ${s.maxdV}) | Bild min ${s.dispMin.toFixed(4)} % (max ${s.maxdD}, ${s.bigPx} px > 2)`);
  }
  log('\n=== Zusammenfassung synthetische Tests ===\n' + rows.join('\n'));
  window.gputestDone = true;
}

async function guarded(fn) {
  try {
    await fn();
  } catch (e) {
    log(`FEHLER: ${e && e.stack ? e.stack : e}`);
  }
  window.gputestDone = true;
}

$('run').onclick = () => guarded(async () => {
  const s = await compare($('dump').value, Number($('frames').value), Number($('every').value), $('resync').checked);
  log(`=== Minimum: VRAM ${s.vramMin.toFixed(4)} % (Bild ${s.worst}), Bild ${s.dispMin.toFixed(4)} %, max Diff VRAM ${s.maxdV} / Bild ${s.maxdD}, höchstens ${s.diffPx} px abweichend (${s.bigPx} > 2)`);
  const save = params.get('save');
  if (save) await fetch(`/save/${save}.txt`, { method: 'PUT', body: lines.join('\n') });
});
$('bench').onclick = () => guarded(() => bench($('dump').value, Number($('frames').value)));
$('synth').onclick = () => guarded(synth);
const auto = params.get('auto');
if (auto === 'run') $('run').click();
if (auto === 'bench') $('bench').click();
if (auto === 'synth') $('synth').click();
if (auto === 'tput') guarded(() => tput($('dump').value, Number($('frames').value), Number(params.get('reps') || 1), Number(params.get('gap') || 0)));
if (auto === 'prof') guarded(() => prof($('dump').value, Number(params.get('from') || 0), Number($('frames').value)));
