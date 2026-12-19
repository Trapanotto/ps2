// CPU-side cost with the WebGPU renderer active (command recording only, no rasterising):
//   node tools/cpu-only.mjs <ps2_core.wasm> <bios.bin> [frames] [reps]
// Prints ms per frame for each 50-frame segment (minimum over reps), JIT off and on.
// Environment: DISC=<image> inserts a disc image (read on demand, like web/worker.js),
// FASTBOOT=1 skips the BIOS intro.
import { readFileSync, openSync, readSync, fstatSync } from 'node:fs';
import { createJitHost } from '../web/jit.js';

const [wasmPath, biosPath, framesArg, repsArg] = process.argv.slice(2);
const module = new WebAssembly.Module(readFileSync(wasmPath));
const bios = readFileSync(biosPath);
const frames = Number(framesArg || 800), reps = Number(repsArg || 3);
const best = { 0: [], 1: [] }, worst = { 0: 1e9, 1: 1e9 };
const disc = process.env.DISC ? { fd: openSync(process.env.DISC, 'r'), block: 2048 } : null;
function put(x, bytes) {
  const p = x.ps2_alloc(bytes.length);
  new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
  return p;
}
function insertDisc(x) {
  const size = fstatSync(disc.fd).size;
  const head = new Uint8Array(Math.min(65536, size));
  readSync(disc.fd, head, 0, head.length, 0);
  disc.block = x.ps2_disc_probe(put(x, head), head.length, size % 0x100000000, Math.floor(size / 0x100000000));
  if (!disc.block) throw new Error('disc image not recognised');
  const name = new TextEncoder().encode(process.env.DISC.split(/[\\/]/).pop());
  x.ps2_disc_insert(put(x, name), name.length);
}

for (let r = 0; r < reps; r++) {
  for (const on of [0, 1]) {
    const jit = createJitHost();
    let x = null;
    const discRead = (lba, count, ptr) => {
      const len = count * disc.block;
      const n = readSync(disc.fd, new Uint8Array(x.memory.buffer, ptr, len), 0, len, (lba >>> 0) * disc.block);
      return Math.floor(n / disc.block);
    };
    x = new WebAssembly.Instance(module, { env: { ...jit.env, disc_read: (l, c, p) => (disc ? discRead(l, c, p) : -1) } }).exports;
    jit.attach(x);
    x.ps2_init();
    if (disc) insertDisc(x);
    if (process.env.FASTBOOT) x.ps2_fast_boot(1);
    x.ps2_jit_enable(on);
    const p = x.ps2_alloc(bios.length);
    new Uint8Array(x.memory.buffer, p, bios.length).set(bios);
    x.ps2_load_bios(p, bios.length);
    x.ps2_gpu_enable(1);
    let t = performance.now(), slow = 0;
    for (let f = 1; f <= frames; f++) {
      const t0 = performance.now();
      x.ps2_run_frame();
      x.ps2_gpu_pkg();
      x.ps2_gpu_consumed();
      if (performance.now() - t0 > 16.68) slow++;
      if (f % 50 === 0) {
        const now = performance.now(), i = f / 50 - 1;
        best[on][i] = Math.min(best[on][i] ?? 1e9, (now - t) / 50);
        t = now;
      }
    }
    worst[on] = Math.min(worst[on], slow);
  }
}
for (const on of [0, 1]) {
  const avg = best[on].reduce((a, b) => a + b, 0) / best[on].length;
  console.log(`JIT ${on ? 'on ' : 'off'}: avg ${avg.toFixed(1)} | ${best[on].map((v) => v.toFixed(1)).join(' ')} | frames over 16.7 ms: ${worst[on]}`);
}
