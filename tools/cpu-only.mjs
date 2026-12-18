// CPU-side cost with the WebGPU renderer active (command recording only, no rasterising):
//   node tools/cpu-only.mjs <ps2_core.wasm> <bios.bin> [frames] [reps]
// Prints ms per frame for each 50-frame segment (minimum over reps), JIT off and on.
import { readFileSync } from 'node:fs';
import { createJitHost } from '../web/jit.js';

const [wasmPath, biosPath, framesArg, repsArg] = process.argv.slice(2);
const module = new WebAssembly.Module(readFileSync(wasmPath));
const bios = readFileSync(biosPath);
const frames = Number(framesArg || 800), reps = Number(repsArg || 3);
const best = { 0: [], 1: [] }, worst = { 0: 1e9, 1: 1e9 };

for (let r = 0; r < reps; r++) {
  for (const on of [0, 1]) {
    const jit = createJitHost();
    const x = new WebAssembly.Instance(module, { env: { ...jit.env, disc_read: () => -1 } }).exports;
    jit.attach(x);
    x.ps2_init();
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
