// Replays GS recordings through the software and the WebGPU renderer and compares the results
// (see gputest.html). URL parameters: wasm, dump, frames, every, resync=0, auto=run|bench|synth,
// save=<name> (with `serve.mjs --save /save=<dir>`: per compared frame <name>_fNNNN.png with
// software | WebGPU | difference side by side, and the log as <name>.txt), from=<n> (compare only
// frames after n).

import { createGpuRenderer } from './gpu.js';
import { F64_WGSL } from './gpu_shaders.js';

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
  let diff = 0, maxd = 0, chan = 0;
  const pages = new Map();
  const ex = [];
  for (let i = 0; i < a.length; i++) {
    const u = a[i], v = b[i];
    if (u === v) continue;
    diff++;
    chan |= u ^ v;
    if (ex.length < 4) ex.push(`${i.toString(16)}:${u.toString(16)}/${v.toString(16)}`);
    for (let s = 0; s < 32; s += 8) maxd = Math.max(maxd, Math.abs(((u >>> s) & 255) - ((v >>> s) & 255)));
    const p = i >> 11;
    pages.set(p, (pages.get(p) || 0) + 1);
  }
  const top = [...pages.entries()].sort((p, q) => q[1] - p[1]).slice(0, 6).map(([p, n]) => `${p}:${n}`).join(' ');
  return { diff, maxd, exact: 100 * (1 - diff / a.length), top: top && `${top}; Bits ${(chan >>> 0).toString(16)}; z. B. ${ex.join(' ')}` };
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

// Self-test of the shaders' binary64 emulation against JavaScript numbers (IEEE binary64):
// addition, multiplication, division, k-fold stepped addition and the integer conversions.
async function f64test(n = 20000) {
  const g = await renderer();
  const dev = g.device;
  const code = F64_WGSL + `
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&inp) / 5u) { return; }
  let a = vec2<u32>(inp[i * 5u], inp[i * 5u + 1u]);
  let b = vec2<u32>(inp[i * 5u + 2u], inp[i * 5u + 3u]);
  let k = inp[i * 5u + 4u];
  let r = array<vec2<u32>, 4>(f_add(a, b), f_mul(a, b), f_div(a, b), f_step(a, b, k));
  for (var j = 0u; j < 4u; j++) { outp[i * 11u + j * 2u] = r[j].x; outp[i * 11u + j * 2u + 1u] = r[j].y; }
  outp[i * 11u + 8u] = u32(f_floor_i32(a));
  outp[i * 11u + 9u] = u32(f_trunc_i32(a));
  outp[i * 11u + 10u] = f_to_u32(a);
}`;
  const mod = dev.createShaderModule({ code });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === 'error');
  if (errs.length) throw new Error(errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
  const pipe = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
  // Test values: random magnitudes, integers, dyadic fractions, binade edges, specials.
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) >>> 0; return seed / 4294967296; };
  const f64 = new Float64Array(1);
  const u32 = new Uint32Array(f64.buffer);
  const val = () => {
    const t = rnd();
    if (t < 0.3) return (rnd() - 0.5) * 2 ** Math.floor(rnd() * 80 - 40);
    if (t < 0.45) return Math.floor((rnd() - 0.5) * 2 ** Math.floor(rnd() * 34));
    if (t < 0.6) return Math.floor((rnd() - 0.5) * 4096) / 2 ** Math.floor(rnd() * 12);
    if (t < 0.7) return (rnd() < 0.5 ? -1 : 1) * 2 ** Math.floor(rnd() * 60 - 30) * (1 + (rnd() < 0.5 ? -1 : 1) * Number.EPSILON * Math.floor(rnd() * 4));
    if (t < 0.8) return (rnd() - 0.5) * 300 + (rnd() - 0.5) * 1e-9;
    if (t < 0.97) { const x = (rnd() - 0.5) * 2 ** Math.floor(rnd() * 20 - 4); return x * (1 / (1 + Math.floor(rnd() * 1000))); }
    return [0, -0, Infinity, -Infinity, NaN, 1, -1, 0.5, 2 ** 31, -(2 ** 31), 2 ** 32, 4294967295.5][Math.floor(rnd() * 12)];
  };
  const inp = new Uint32Array(n * 5);
  const cases = [];
  for (let i = 0; i < n; i++) {
    const a = val();
    // Steps: mostly gradient-like (small relative to a), sometimes arbitrary.
    let b = rnd() < 0.6 ? a * (rnd() - 0.5) * 2 ** -Math.floor(rnd() * 14) : val();
    if (rnd() < 0.1) b = val() / 3;
    const k = rnd() < 0.2 ? Math.floor(rnd() * 2048) : Math.floor(rnd() * 64);
    cases.push([a, b, k]);
    for (const [j, v] of [[0, a], [2, b]]) { f64[0] = v; inp[i * 5 + j] = u32[0]; inp[i * 5 + j + 1] = u32[1]; }
    inp[i * 5 + 4] = k;
  }
  const S = GPUBufferUsage;
  const bi = dev.createBuffer({ size: inp.byteLength, usage: S.STORAGE | S.COPY_DST });
  const bo = dev.createBuffer({ size: n * 44, usage: S.STORAGE | S.COPY_SRC });
  const br = dev.createBuffer({ size: n * 44, usage: S.MAP_READ | S.COPY_DST });
  dev.queue.writeBuffer(bi, 0, inp);
  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bi } }, { binding: 1, resource: { buffer: bo } }] }));
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  enc.copyBufferToBuffer(bo, 0, br, 0, n * 44);
  dev.queue.submit([enc.finish()]);
  await br.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(br.getMappedRange().slice(0));
  br.unmap();
  const sat = (v, lo, hi) => (Number.isNaN(v) ? 0 : Math.min(hi, Math.max(lo, v)));
  const bits = (v) => { f64[0] = v; return [u32[0], u32[1]]; };
  const same = (o, v) => {
    const [x, y] = bits(v);
    if (Number.isNaN(v)) return ((o[1] >>> 20) & 0x7FF) === 0x7FF && ((o[1] & 0xFFFFF) | o[0]) !== 0;
    return o[0] === x && o[1] === y;
  };
  const tiny = (v) => v !== 0 && Math.abs(v) < 2 ** -1022;
  const bad = { add: 0, mul: 0, div: 0, step: 0, floor: 0, trunc: 0, u32: 0 };
  const ex = [];
  for (let i = 0; i < n; i++) {
    const [a, b, k] = cases[i];
    const o = out.subarray(i * 11, i * 11 + 11);
    let st = a;
    for (let j = 0; j < k; j++) st += b;
    const ref = [a + b, a * b, a / b, st];
    ['add', 'mul', 'div', 'step'].forEach((name, j) => {
      if (tiny(ref[j])) return;
      if (!same([o[j * 2], o[j * 2 + 1]], ref[j])) { bad[name]++; if (ex.length < 12) ex.push(`${name} a=${a} b=${b} k=${k}: GPU ${o[j * 2 + 1].toString(16)}:${o[j * 2].toString(16)} JS ${ref[j]}`); }
    });
    if ((o[8] | 0) !== sat(Math.floor(a), -(2 ** 31), 2 ** 31 - 1)) { bad.floor++; if (ex.length < 12) ex.push(`floor ${a}: ${o[8] | 0}`); }
    if ((o[9] | 0) !== sat(Math.trunc(a), -(2 ** 31), 2 ** 31 - 1)) { bad.trunc++; if (ex.length < 12) ex.push(`trunc ${a}: ${o[9] | 0}`); }
    if (o[10] !== sat(Math.trunc(a), 0, 2 ** 32 - 1)) { bad.u32++; if (ex.length < 12) ex.push(`u32 ${a}: ${o[10]}`); }
  }
  log(`f64-Selbsttest, ${n} Fälle: Abweichungen ${JSON.stringify(bad)}${ex.length ? '\n  ' + ex.join('\n  ') : ''}`);
  const save = params.get('save');
  if (save) await fetch(`/save/${save}.txt`, { method: 'PUT', body: lines.join('\n') });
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
if (auto === 'f64') guarded(() => f64test(Number(params.get('n') || 20000)));
if (auto === 'prof') guarded(() => prof($('dump').value, Number(params.get('from') || 0), Number($('frames').value)));
