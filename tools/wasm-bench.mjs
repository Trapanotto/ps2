// WASM timing and JIT verification under Node.
//
//   node tools/wasm-bench.mjs <ps2_core.wasm> loops [reps]     throughput workloads (integer, load/store,
//        FPU, COP2, MMI, 128-bit copy; fixed work with a checksum), VU1 micro program, demo; JIT off/on
//        (ONLY=mmi,copy128 runs just the named workloads)
//   node tools/wasm-bench.mjs <ps2_core.wasm> vu1 [reps]       only the VU1 workload (ns per pair)
//   node tools/wasm-bench.mjs <ps2_core.wasm> bios <bios.bin> [frames] [reps]
//        BIOS boot, ms per 50-frame segment, JIT off/on interleaved (`reps` runs each)
//   node tools/wasm-bench.mjs <ps2_core.wasm> verify <bios.bin|demo> [frames] [press frames, comma-separated]
//        state / frame-buffer hashes every 100 frames (and at the end), JIT off and on; a press
//        is <frame>[:<buttons hex>] (default Cross), held for 10 frames
//
// Environment: CPU=1 measures process CPU time instead of wall time. DISC=<image> inserts a
// disc image (read on demand through env.disc_read, like web/worker.js), FASTBOOT=1 skips the
// BIOS intro. MC=formatted|blank inserts a new memory card in slot 1 (verify).
import { readFileSync, openSync, readSync, fstatSync } from 'node:fs';
import { createJitHost } from '../web/jit.js';

const [wasmPath, cmd = 'loops', ...rest] = process.argv.slice(2);
const bytes = readFileSync(wasmPath);
const module = new WebAssembly.Module(bytes);
const clk = process.env.CPU ? () => { const u = process.cpuUsage(); return (u.user + u.system) / 1000; } : () => performance.now();

// Disc image host for env.disc_read: reads blocks straight from the file (positions above
// 4 GiB included).
const disc = process.env.DISC ? { fd: openSync(process.env.DISC, 'r'), block: 2048 } : null;
function discRead(ex, lba, count, ptr) {
  const len = count * disc.block;
  const n = readSync(disc.fd, new Uint8Array(ex.memory.buffer, ptr, len), 0, len, (lba >>> 0) * disc.block);
  return Math.floor(n / disc.block);
}
function insertDisc(x) {
  const size = fstatSync(disc.fd).size;
  const head = new Uint8Array(Math.min(65536, size));
  readSync(disc.fd, head, 0, head.length, 0);
  disc.block = x.ps2_disc_probe(put(x, head), head.length, size % 0x100000000, Math.floor(size / 0x100000000));
  const msg = () => new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_disc_msg_ptr(), x.ps2_disc_msg_len()));
  if (!disc.block) throw new Error('disc: ' + msg());
  const name = new TextEncoder().encode(process.env.DISC.split(/[\\/]/).pop());
  x.ps2_disc_insert(put(x, name), name.length);
  return msg();
}

async function fresh(jitOn) {
  const jit = createJitHost();
  let ex = null;
  const instance = new WebAssembly.Instance(module, { env: { ...jit.env, disc_read: (l, c, p) => (disc ? discRead(ex, l, c, p) : -1) } });
  ex = instance.exports;
  const x = Object.create(instance.exports);
  jit.attach(instance.exports);
  x.ps2_init();
  if (disc) {
    const d = insertDisc(x);
    if (!jitOn) console.log('disc: ' + d);
  }
  if (process.env.FASTBOOT) x.ps2_fast_boot(1);
  x.ps2_jit_enable(jitOn ? 1 : 0);
  // JIT_CONFIG=key=value,...: ps2_jit_config (0 threshold, 1 batch, 2 share, ..., 9 inline MMI, 10 float mode:
  // 0 fast, 1 accurate).
  for (const kv of (process.env.JIT_CONFIG || '').split(',').filter(Boolean)) {
    const [k, v] = kv.split('=').map(Number);
    x.ps2_jit_config(k, v);
  }
  x.jit = jit;
  return x;
}

function put(x, data) {
  const p = x.ps2_alloc(data.length);
  new Uint8Array(x.memory.buffer, p, data.length).set(data);
  return p;
}

const hex = (lo, hi) => (BigInt(hi >>> 0) << 32n | BigInt(lo >>> 0)).toString(16).padStart(16, '0');
const stateHash = (x) => hex(x.ps2_jit_hash(0), x.ps2_jit_hash(1));
const fbHash = (x) => hex(x.ps2_jit_hash(2), x.ps2_jit_hash(3));
const jitSummary = (x) => {
  const s = (i) => x.ps2_jit_stat(i);
  return `modules ${x.jit.stats.modules} regions ${s(1)} hops ${s(27)} blocks ${s(2)} instrs ${s(3)} wasm ${(s(4) / 1024).toFixed(0)} KiB ` +
    `compile ${x.jit.stats.compileMs.toFixed(0)} ms (max ${x.jit.stats.maxCompileMs.toFixed(1)}) calls ${s(6)} resumes ${s(7)} ` +
    `jit cycles ${(100 * s(18) / x.ps2_cycles()).toFixed(1)}% interp [${[19, 20, 21, 22, 23].map((i) => (100 * s(i) / x.ps2_cycles()).toFixed(1)).join(' ')}]% invalidated ${s(8)} freed ${s(9)} live ${s(11)} exits [${[12, 13, 14, 15, 16, 17].map(s).join(' ')}] next same/other/none [${[24, 25, 26].map(s).join(' ')}] reasons ${[...Array(32).keys()].filter((i) => s(32 + i)).map((i) => i + ':' + s(32 + i)).join(' ')}`;
};

// Minimal ELF32 LE MIPS executable: one PT_LOAD at 0x00200000 = entry.
function elf(words) {
  const code = new Uint8Array(new Uint32Array(words).buffer);
  const hdr = 0x34, ph = 0x20, off = 0x100;
  const b = new Uint8Array(off + code.length);
  const v = new DataView(b.buffer);
  b.set([0x7f, 0x45, 0x4c, 0x46, 1, 1, 1], 0);
  v.setUint16(0x10, 2, true); v.setUint16(0x12, 8, true); v.setUint32(0x14, 1, true);
  v.setUint32(0x18, 0x200000, true); v.setUint32(0x1c, hdr, true);
  v.setUint16(0x28, hdr, true); v.setUint16(0x2a, ph, true); v.setUint16(0x2c, 1, true);
  v.setUint32(hdr + 0, 1, true); v.setUint32(hdr + 4, off, true); v.setUint32(hdr + 8, 0x200000, true);
  v.setUint32(hdr + 12, 0x200000, true); v.setUint32(hdr + 16, code.length, true); v.setUint32(hdr + 20, code.length, true);
  v.setUint32(hdr + 24, 7, true);
  b.set(code, off);
  return b;
}

// Throughput workloads: a fixed number of iterations of a loop body whose results feed the
// next iteration and memory (nothing an idle / loop skip can shortcut), then `done: j done`.
// Time to reach `done` over instructions executed = ns per guest instruction; the final
// registers and the 4 KiB buffer at 0x300000 form a checksum that must match with the JIT
// off and on.
const R = (f, rs, rt, rd, sa = 0) => (rs << 21 | rt << 16 | rd << 11 | sa << 6 | f) >>> 0;
const I = (op, rs, rt, imm) => (op << 26 | rs << 21 | rt << 16 | (imm & 0xffff)) >>> 0;
const F = (f, ft, fs, fd) => (0x11 << 26 | 0x10 << 21 | ft << 16 | fs << 11 | fd << 6 | f) >>> 0;
const V = (f, ft, fs, fd, dest = 0xf) => (0x12 << 26 | 1 << 25 | dest << 21 | ft << 16 | fs << 11 | fd << 6 | f) >>> 0;
const M = (f, sub, rs, rt, rd, sa = sub) => (0x1c << 26 | rs << 21 | rt << 16 | rd << 11 | sa << 6 | f) >>> 0;
const [T0, T1, T2, T3, T4, T5, T6, T7, S0, S1, S2, S3, S4, S5, T8, T9] = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25];
const BUF = 0x300000;
// Common prologue: t9 = iterations, s4 = buffer, s1 = s4, seeds in t0..t3.
const prologue = (n) => [I(0x0f, 0, T9, n >>> 16), I(0x0d, T9, T9, n & 0xffff), I(0x0f, 0, S4, BUF >>> 16), R(0x21, S4, 0, S1),
  I(0x09, 0, T0, 0x1234), I(0x09, 0, T1, 0x5678), I(0x09, 0, T2, 0x0f0f), I(0x09, 0, T3, 7)];
// Closes the loop body `b` (started at word `top`): t9--, bne back, then done: j done.
function loop(pre, body) {
  const top = pre.length;
  const w = [...pre, ...body, I(0x09, T9, T9, -1)];
  w.push(I(0x05, T9, 0, top - (w.length + 1)), 0);
  const done = w.length;
  w.push((0x08000000 | ((0x200000 >>> 2) + done)) >>> 0, 0);
  return { words: w, done: 0x200000 + 4 * done, body: body.length + 3 };
}
const fbits = (v) => new Uint32Array(new Float32Array([v]).buffer)[0];
const li = (r, v) => [I(0x0f, 0, r, v >>> 16), I(0x0d, r, r, v & 0xffff)];
const WORKLOADS = [
  // dependent integer chain
  ['int', 4_000_000, (n) => loop(prologue(n), [R(0x21, T1, T0, T1), R(0x26, T0, T1, T0), R(0x00, 0, T1, T2, 3), R(0x23, T0, T2, T0),
    R(0x02, 0, T0, T3, 5), R(0x21, T1, T3, T1), R(0x2d, S0, T1, S0), R(0x2a, T0, T1, T4), R(0x21, S0, T4, S0)])],
  // loads and stores walking a 4 KiB buffer
  ['load/store', 3_000_000, (n) => loop(prologue(n), [I(0x23, S1, T0, 0), R(0x21, T1, T0, T1), I(0x2b, S1, T1, 4), I(0x37, S1, T2, 8),
    R(0x2d, T3, T2, T3), I(0x3f, S1, T3, 16), I(0x20, S1, T4, 5), R(0x21, T1, T4, T1), I(0x28, S1, T1, 24),
    I(0x09, S2, S2, 32), I(0x0c, S2, S2, 0xfe0), R(0x21, S4, S2, S1)])],
  // FPU: add / mul / sub / div / compare + branch
  ['fpu', 2_000_000, (n) => loop([...prologue(n), ...li(T0, fbits(1.5)), ...li(T1, fbits(0.999)), ...li(T2, fbits(1000)), ...li(T3, fbits(3))].concat(
    [[T0, 1], [T1, 5], [T2, 9], [T3, 7], [T0, 2]].map(([r, f]) => (0x11 << 26 | 4 << 21 | r << 16 | f << 11) >>> 0)), [
    F(0, 2, 1, 1), F(2, 5, 1, 3), F(1, 1, 3, 4), F(3, 7, 4, 6), F(0, 6, 8, 8), F(0x34, 9, 8, 0),
    (0x11 << 26 | 8 << 21 | 0 << 16 | 2) >>> 0, 0, F(1, 9, 8, 8), I(0x39, S4, 8, 0x40)])],
  // COP2 macro: matrix x vector (MULAx / MADDAy / MADDAz / MADDw), add, lqc2 / sqc2
  ['cop2', 2_000_000, (n) => loop([...prologue(n), ...li(T0, fbits(0.5)), (0x12 << 26 | 5 << 21 | T0 << 16 | 4 << 11) >>> 0,
    (0x12 << 26 | 5 << 21 | T0 << 16 | 5 << 11) >>> 0, (0x12 << 26 | 5 << 21 | T0 << 16 | 6 << 11) >>> 0,
    (0x12 << 26 | 5 << 21 | T0 << 16 | 7 << 11) >>> 0], [
    I(0x36, S1, 1, 0), V(0x3c, 1, 4, 0x06), V(0x3d, 1, 5, 0x02), V(0x3e, 1, 6, 0x02), V(0x0b, 1, 7, 2),
    V(0x28, 3, 2, 3), I(0x3e, S1, 3, 16), V(0x2c, 2, 1, 8, 0x8), I(0x09, S2, S2, 32), I(0x0c, S2, S2, 0xfe0), R(0x21, S4, S2, S1)])],
  // MMI, motion-compensation-like: widen bytes to halfwords, add a residual, clamp to
  // 0..255, pack, saturating byte add, funnel shift; lq / sq on the buffer
  ['mmi', 2_000_000, (n) => loop([...prologue(n), I(0x09, 0, T4, 0xff), M(0x29, 0x1b, 0, T4, T4), M(0x09, 0x0e, T4, T4, T4)], [
    I(0x1e, S1, T0, 0), I(0x1e, S1, T1, 16), M(0x08, 0x1a, 0, T0, T2), M(0x28, 0x1a, 0, T0, T3), M(0x08, 0x04, T2, T1, T2),
    M(0x08, 0x04, T3, T1, T3), M(0x08, 0x07, T2, 0, T2), M(0x08, 0x07, T3, 0, T3), M(0x28, 0x07, T2, T4, T2), M(0x28, 0x07, T3, T4, T3),
    M(0x08, 0x1b, T3, T2, T5), M(0x28, 0x18, T5, T0, T6), M(0x08, 0x00, T7, T6, T7), M(0x36, 0, 0, T7, T8, 3),
    I(0x01, S2, 0x18, 5), M(0x28, 0x1b, T8, T6, T8), I(0x1f, S1, T6, 0), I(0x1f, S1, T8, 16),
    I(0x09, S2, S2, 32), I(0x0c, S2, S2, 0xfe0), R(0x21, S4, S2, S1)])],
  // 128-bit copy loop (context save / restore, memcpy): four lq, four sq
  ['copy128', 2_000_000, (n) => loop([...prologue(n), I(0x09, 0, S5, 0x800), R(0x21, S1, S5, S3)], [
    I(0x1e, S1, T0, 0), I(0x1e, S1, T1, 16), I(0x1e, S1, T2, 32), I(0x1e, S1, T3, 48),
    I(0x1f, S3, T0, 0), I(0x1f, S3, T1, 16), I(0x1f, S3, T2, 32), I(0x1f, S3, T3, 48),
    I(0x09, S2, S2, 64), I(0x0c, S2, S2, 0x7c0), R(0x21, S4, S2, S1), R(0x21, S1, S5, S3)])],
];

async function workRun(build, n, jitOn) {
  const x = await fresh(jitOn);
  const { words, done, body } = build(n);
  const e = elf(words);
  if (x.ps2_load_elf(put(x, e), e.length) !== 0) throw new Error('load');
  // GPU mode: no software display composition per frame (the workloads draw nothing).
  x.ps2_gpu_enable(1);
  const t = clk();
  let f = 0;
  for (; f < 5000 && (x.ps2_pc() >>> 0) !== done && (x.ps2_pc() >>> 0) !== done + 4; f++) {
    x.ps2_run_frame();
    x.ps2_gpu_pkg();
    x.ps2_gpu_consumed();
  }
  const el = clk() - t;
  let h = 0x811c9dc5;
  const mix = (v) => { h = Math.imul(h ^ (v >>> 0), 0x01000193) >>> 0; };
  for (let r = 1; r < 32; r++) mix(x.ps2_gpr(r));
  new Uint32Array(x.memory.buffer, x.ps2_ram_ptr() + BUF, 1024).forEach(mix);
  return { ns: el * 1e6 / (n * body), frames: f, sum: h.toString(16), x };
}

async function demoRun(jitOn, frames = 120) {
  const x = await fresh(jitOn);
  const d = readFileSync(new URL('../web/demo.elf', import.meta.url));
  x.ps2_load_elf(put(x, d), d.length);
  const t = clk();
  for (let f = 0; f < frames; f++) x.ps2_run_frame();
  return { ms: (clk() - t) / frames, x };
}

const stats = (a) => {
  const s = [...a].sort((p, q) => p - q);
  return { min: s[0], max: s[s.length - 1] };
};
const fmt = (a, d = 2) => { const s = stats(a); return `${s.min.toFixed(d)} (..${s.max.toFixed(d)})`; };

// VU1: transform / clip / perspective loop over 600 vertices per run (`vu::jit::fuzz::bench`),
// 5 runs = 3000 vertices per "frame", 60 frames; ns per instruction pair, recompiler off / on.
async function vu1Bench(reps) {
  const verts = 600, runs = 300;
  const off = [], on = [];
  const hashes = {};
  for (let r = 0; r < reps; r++) {
    for (const j of [0, 1]) {
      const x = await fresh(false);
      const t = clk();
      const pairs = x.ps2_vu1_bench(verts, runs, j);
      const el = clk() - t;
      (j ? on : off).push(el * 1e6 / pairs);
      hashes[j] = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_jit_msg_ptr(), x.ps2_jit_msg_len()));
      if (r === 0 && j) console.log(`vu1        ${pairs} pairs per measurement, ${x.jit.stats.modules} modules, compile ${x.jit.stats.compileMs.toFixed(1)} ms`);
    }
  }
  const ok = hashes[0] === hashes[1] ? `state ${hashes[0]}` : `STATE MISMATCH off ${hashes[0]} on ${hashes[1]}`;
  console.log(`vu1        ns/pair   off ${fmt(off)}  on ${fmt(on)}  speed-up ${(stats(off).min / stats(on).min).toFixed(2)}x | ${ok}`);
}

if (cmd === 'vu1') {
  await vu1Bench(Number(rest[0] || 3));
} else if (cmd === 'loops') {
  const reps = Number(rest[0] || 3);
  // ONLY=name,...: just these workloads (no VU1 / demo).
  const only = process.env.ONLY ? process.env.ONLY.split(",") : null;
  for (const [name, n, build] of WORKLOADS) {
    if (only && !only.includes(name)) continue;
    const off = [], on = [];
    let a, b;
    for (let r = 0; r < reps; r++) {
      a = await workRun(build, n, false);
      off.push(a.ns);
      b = await workRun(build, n, true);
      on.push(b.ns);
    }
    const ok = a.sum === b.sum ? `checksum ${a.sum}` : `CHECKSUM MISMATCH off ${a.sum} on ${b.sum}`;
    console.log(`${name.padEnd(10)} ns/instr  off ${fmt(off)}  on ${fmt(on)}  speed-up ${(stats(off).min / stats(on).min).toFixed(2)}x | ${ok}, ${b.frames} frames, loop skips ${b.x.ps2_jit_stat(30)} idle ${b.x.ps2_jit_stat(29)} | ${jitSummary(b.x)}`);
  }
  if (only) process.exit(0);
  await vu1Bench(reps);
  const off = [], on = [];
  let last;
  for (let r = 0; r < reps; r++) {
    off.push((await demoRun(false)).ms);
    last = await demoRun(true);
    on.push(last.ms);
  }
  console.log(`demo       ms/frame  off ${fmt(off)}  on ${fmt(on)}  speed-up ${(stats(off).min / stats(on).min).toFixed(2)}x | ${jitSummary(last.x)}`);
} else if (cmd === 'bios') {
  const [biosPath, framesArg, repsArg] = rest;
  const n = Number(framesArg || 800), reps = Number(repsArg || 2);
  const d = readFileSync(biosPath);
  const seg = { false: [], true: [] };
  for (let r = 0; r < reps; r++) {
    for (const on of [false, true]) {
      const x = await fresh(on);
      x.ps2_load_bios(put(x, d), d.length);
      const per = [];
      const t = clk();
      for (let f = 0; f < n; f++) {
        const t0 = clk();
        x.ps2_run_frame();
        per.push(clk() - t0);
      }
      const el = clk() - t;
      const chunks = [];
      for (let i = 0; i < n; i += 50) chunks.push(per.slice(i, i + 50).reduce((a, b) => a + b, 0) / Math.min(50, n - i));
      seg[on].push(chunks);
      console.log(`run ${r} jit ${on ? 'on ' : 'off'}: ${(el / 1000).toFixed(2)} s, ms/frame per 50: ${chunks.map((c) => c.toFixed(1)).join(' ')}` +
        ` | state ${stateHash(x)} fb ${fbHash(x)}${on ? ' | ' + jitSummary(x) : ''}`);
    }
  }
  const minSeg = (runs) => runs[0].map((_, i) => Math.min(...runs.map((c) => c[i])));
  const a = minSeg(seg.false), b = minSeg(seg.true);
  console.log(`min ms/frame per 50 off: ${a.map((c) => c.toFixed(1)).join(' ')}`);
  console.log(`min ms/frame per 50 on : ${b.map((c) => c.toFixed(1)).join(' ')}`);
  console.log(`ratio off/on          : ${a.map((c, i) => (c / b[i]).toFixed(2)).join(' ')}`);
  const tot = (s) => s.reduce((p, q) => p + q, 0);
  console.log(`total (sum of minima) off ${tot(a).toFixed(0)} on ${tot(b).toFixed(0)} => ${(tot(a) / tot(b)).toFixed(2)}x`);
} else if (cmd === 'verify') {
  const [what, framesArg, pressArg] = rest;
  const n = Number(framesArg || 800);
  const presses = pressArg ? pressArg.split(',').map((p) => { const [f, b] = p.split(':'); return [Number(f), b ? parseInt(b, 16) : 1 << 14]; }) : [];
  const lines = {};
  for (const on of [false, true]) {
    const x = await fresh(on);
    if (what === 'demo') {
      const d = readFileSync(new URL('../web/demo.elf', import.meta.url));
      x.ps2_load_elf(put(x, d), d.length);
    } else {
      const d = readFileSync(what);
      x.ps2_load_bios(put(x, d), d.length);
    }
    if (process.env.MC) x.ps2_mc_new(0, process.env.MC === 'blank' ? 0 : 1);
    if (on && process.env.DIAG) x.ps2_jit_diag(1, 0);
    const out = [];
    const seg = [];
    let t0 = clk();
    let tty = '';
    for (let f = 0; f < n; f++) {
      x.ps2_set_pad(presses.reduce((a, [p, b]) => (f >= p && f < p + 10 ? a | b : a), 0));
      x.ps2_run_frame();
      if (process.env.TTY) {
        tty += new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_tty_ptr(), x.ps2_tty_len()));
        x.ps2_tty_clear();
      }
      if ((f + 1) % 100 === 0 || f + 1 === n) {
        const t1 = clk();
        seg.push(((t1 - t0) / 100).toFixed(1));
        t0 = t1;
      }
      if ((f + 1) % 100 === 0 || f + 1 === n) out.push(`frame ${f + 1}: state ${stateHash(x)} fb ${fbHash(x)} cycles ${x.ps2_cycles()}`);
    }
    lines[on] = out;
    if (on && process.env.DIAG) {
      x.ps2_jit_diag(0, Number(process.env.DIAG));
      console.log('exits to pcs without a region:' + new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_jit_msg_ptr(), x.ps2_jit_msg_len())));
    }
    console.log(`jit ${on ? 'on' : 'off'}${on ? ' | ' + jitSummary(x) : ''}`);
    console.log(`  ms/frame per 100 frames: ${seg.join(' ')}`);
    const v = (i) => x.ps2_vu1_jit_stat(i);
    console.log(`  vu1 jit: enabled ${v(0)} runs ${v(1)} calls ${v(2)} pairs jit ${v(3)} interp ${v(4)} compiles ${v(5)} fails ${v(6)} invalidated ${v(8)} cap exits ${v(11)} bypass ${v(12)}`);
    if (process.env.TTY) console.log(tty.split('\n').filter((l) => l.includes(process.env.TTY)).join('\n'));
  }
  let same = true;
  lines.false.forEach((l, i) => {
    const ok = l === lines.true[i];
    same &&= ok;
    console.log(`${ok ? 'same' : 'DIFF'} ${l}${ok ? '' : ' | on: ' + lines.true[i]}`);
  });
  process.exit(same ? 0 : 1);
} else {
  console.error('unknown command ' + cmd);
  process.exit(2);
}
