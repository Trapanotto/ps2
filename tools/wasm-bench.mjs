// WASM timing and JIT verification under Node.
//
//   node tools/wasm-bench.mjs <ps2_core.wasm> loops            CPU-bound guest loops + demo, JIT off/on
//   node tools/wasm-bench.mjs <ps2_core.wasm> bios <bios.bin> [frames] [reps]
//        BIOS boot, ms per 50-frame segment, JIT off/on interleaved (`reps` runs each)
//   node tools/wasm-bench.mjs <ps2_core.wasm> verify <bios.bin|demo> [frames] [press frames, comma-separated]
//        state / frame-buffer hashes every 100 frames (and at the end), JIT off and on
//
// Environment: CPU=1 measures process CPU time instead of wall time.
import { readFileSync } from 'node:fs';
import { createJitHost } from '../web/jit.js';

const [wasmPath, cmd = 'loops', ...rest] = process.argv.slice(2);
const bytes = readFileSync(wasmPath);
const module = new WebAssembly.Module(bytes);
const clk = process.env.CPU ? () => { const u = process.cpuUsage(); return (u.user + u.system) / 1000; } : () => performance.now();

async function fresh(jitOn) {
  const jit = createJitHost();
  const instance = new WebAssembly.Instance(module, { env: { ...jit.env } });
  const x = Object.create(instance.exports);
  jit.attach(instance.exports);
  x.ps2_init();
  x.ps2_jit_enable(jitOn ? 1 : 0);
  // JIT_CONFIG=key=value,...: ps2_jit_config (0 threshold, 1 batch, 2 share).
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

const LOOPS = [
  ['j/nop', [0x08080000, 0], 1],
  ['alu', [0x25080001, 0x01085021, 0x08080000, 0], 1],
  ['ram ld/sd', [0x3c090030, 0xdd280000, 0xfd280008, 0x08080001, 0], 6 / 4],
  ['alu16', [0x25080001, 0x01284826, 0x000850c0, 0x016a5821, 0x01896025, 0x016c6823, 0x01a8702a,
    0x310f00ff, 0x020b802d, 0x00098882, 0x2652ffff, 0x0248982b, 0x0128a027, 0x000ba938, 0x1500fff1, 0], 1],
];

async function loopRun(words, cpi, jitOn, frames = 100) {
  const x = await fresh(jitOn);
  const e = elf(words);
  if (x.ps2_load_elf(put(x, e), e.length) !== 0) throw new Error('load');
  for (let f = 0; f < 20; f++) x.ps2_run_frame(); // warm-up (JIT tiering, V8 tier-up)
  const c0 = x.ps2_cycles();
  const t = clk();
  for (let f = 0; f < frames; f++) x.ps2_run_frame();
  const el = clk() - t;
  return { ms: el / frames, ns: el * 1e6 / ((x.ps2_cycles() - c0) / cpi), x };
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

if (cmd === 'loops') {
  const reps = Number(rest[0] || 3);
  for (const [name, words, cpi] of LOOPS) {
    const off = [], on = [];
    let last;
    for (let r = 0; r < reps; r++) {
      off.push((await loopRun(words, cpi, false)).ns);
      last = await loopRun(words, cpi, true);
      on.push(last.ns);
    }
    console.log(`${name.padEnd(10)} ns/instr  off ${fmt(off)}  on ${fmt(on)}  speed-up ${(stats(off).min / stats(on).min).toFixed(2)}x | ${jitSummary(last.x)}`);
  }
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
  const presses = pressArg ? pressArg.split(',').map(Number) : [];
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
    if (on && process.env.DIAG) x.ps2_jit_diag(1, 0);
    const out = [];
    for (let f = 0; f < n; f++) {
      x.ps2_set_pad(presses.some((p) => f >= p && f < p + 10) ? 1 << 14 : 0);
      x.ps2_run_frame();
      if ((f + 1) % 100 === 0 || f + 1 === n) out.push(`frame ${f + 1}: state ${stateHash(x)} fb ${fbHash(x)} cycles ${x.ps2_cycles()}`);
    }
    lines[on] = out;
    if (on && process.env.DIAG) {
      x.ps2_jit_diag(0, Number(process.env.DIAG));
      console.log('exits to pcs without a region:' + new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_jit_msg_ptr(), x.ps2_jit_msg_len())));
    }
    console.log(`jit ${on ? 'on' : 'off'}${on ? ' | ' + jitSummary(x) : ''}`);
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
