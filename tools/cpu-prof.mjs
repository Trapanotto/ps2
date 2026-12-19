// Sampling CPU profile of a frame window (V8 profiler, in process), self time by function:
//   node tools/cpu-prof.mjs <ps2_core.wasm> <bios.bin> <from> <to> [press frames] [top]
// Same machine setup as tools/cpu-only.mjs (GPU recorder mode, JIT on unless JIT=0, DISC,
// FASTBOOT). JIT-generated functions show up as "wasm-function[...]" of anonymous modules.
import { readFileSync, openSync, readSync, fstatSync, writeFileSync } from 'node:fs';
import { Session } from 'node:inspector/promises';
import { createJitHost } from '../web/jit.js';

const [wasmPath, biosPath, fromArg, toArg, pressArg, topArg] = process.argv.slice(2);
const from = Number(fromArg), to = Number(toArg), top = Number(topArg || 40);
const presses = pressArg ? pressArg.split(',').filter(Boolean).map(Number) : [];
const module = new WebAssembly.Module(readFileSync(wasmPath));
const bios = readFileSync(biosPath);
const disc = process.env.DISC ? { fd: openSync(process.env.DISC, 'r'), block: 2048 } : null;
const put = (x, b) => { const p = x.ps2_alloc(b.length); new Uint8Array(x.memory.buffer, p, b.length).set(b); return p; };
const jit = createJitHost();
let x = null;
const discRead = (lba, count, ptr) => {
  const len = count * disc.block;
  return Math.floor(readSync(disc.fd, new Uint8Array(x.memory.buffer, ptr, len), 0, len, (lba >>> 0) * disc.block) / disc.block);
};
x = new WebAssembly.Instance(module, { env: { ...jit.env, prof_now: () => performance.now(), disc_read: (l, c, p) => (disc ? discRead(l, c, p) : -1) } }).exports;
jit.attach(x);
x.ps2_init();
if (disc) {
  const size = fstatSync(disc.fd).size;
  const head = new Uint8Array(Math.min(65536, size));
  readSync(disc.fd, head, 0, head.length, 0);
  disc.block = x.ps2_disc_probe(put(x, head), head.length, size % 0x100000000, Math.floor(size / 0x100000000));
  const name = new TextEncoder().encode(process.env.DISC.split(/[\\/]/).pop());
  x.ps2_disc_insert(put(x, name), name.length);
}
if (process.env.FASTBOOT) x.ps2_fast_boot(1);
x.ps2_jit_enable(process.env.JIT === '0' ? 0 : 1);
x.ps2_load_bios(put(x, bios), bios.length);
x.ps2_gpu_enable(1);
const session = new Session();
session.connect();
await session.post('Profiler.enable');
await session.post('Profiler.setSamplingInterval', { interval: 100 });
let t0 = 0;
for (let f = 0; f < to; f++) {
  if (f === from) {
    await session.post('Profiler.start');
    if (process.env.DIAG) x.ps2_jit_diag(1, 0);
    t0 = performance.now();
  }
  x.ps2_set_pad(presses.some((q) => f >= q && f < q + 10) ? 1 << 14 : 0);
  x.ps2_run_frame();
  x.ps2_gpu_pkg();
  x.ps2_gpu_consumed();
}
const ms = (performance.now() - t0) / (to - from);
if (process.env.DIAG) {
  x.ps2_jit_diag(0, Number(process.env.DIAG));
  console.log(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_jit_msg_ptr(), x.ps2_jit_msg_len())));
}
const { profile } = await session.post('Profiler.stop');
if (process.env.OUT) writeFileSync(process.env.OUT, JSON.stringify(profile));
const self = new Map();
const byId = new Map(profile.nodes.map((n) => [n.id, n]));
const counts = new Map();
for (const s of profile.samples) counts.set(s, (counts.get(s) || 0) + 1);
let total = 0;
for (const [id, c] of counts) {
  const n = byId.get(id);
  const cf = n.callFrame;
  const jitted = cf.url === '' && /^wasm-function/.test(cf.functionName) ? 'JIT ' : '';
  const key = cf.functionName ? `${jitted}${cf.functionName}` : `(${cf.url}:${cf.lineNumber})`;
  self.set(key, (self.get(key) || 0) + c);
  total += c;
}
console.log(`frames ${from}-${to}: ${ms.toFixed(2)} ms/frame, ${total} samples`);
// Generated code is aggregated: anonymous modules' functions all have short names.
const rows = [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, top);
for (const [k, c] of rows) console.log(`${(100 * c / total).toFixed(1).padStart(5)}%  ${(ms * c / total).toFixed(2).padStart(7)} ms/frame  ${k}`);
