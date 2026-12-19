// GS-only WASM benchmark: replays a `bios --gsdump` recording in a module built with
//   $env:RUSTFLAGS="--cfg gs_replay_wasm"; cargo build --release --target wasm32-unknown-unknown
// Usage: node examples/gsreplay.mjs <ps2_core.wasm> <dump> [frames] [reps] [segment]
// Prints ms/frame per segment of `segment` frames (default 50) and the total.
import { readFileSync } from 'node:fs';

const [wasmPath, dumpPath, framesArg, repsArg, segArg] = process.argv.slice(2);
const bytes = readFileSync(wasmPath);
const dump = readFileSync(dumpPath);
const frames = Number(framesArg || 1e9);
const reps = Number(repsArg || 1);
const seg = Number(segArg || 50);
const hex = (x, i) => (x.gsr_hash(i + 1) >>> 0).toString(16).padStart(8, '0') + (x.gsr_hash(i) >>> 0).toString(16).padStart(8, '0');
let best = null;
for (let r = 0; r < reps; r++) {
  const mod = new WebAssembly.Module(bytes);
  // Stub every host import (disc, JIT, ...): the GS replay never calls them.
  const imports = {};
  for (const i of WebAssembly.Module.imports(mod)) (imports[i.module] ??= {})[i.name] = () => 0;
  const instance = await WebAssembly.instantiate(mod, imports);
  const x = instance.exports;
  const p = x.ps2_alloc(dump.length);
  new Uint8Array(x.memory.buffer, p, dump.length).set(dump);
  x.gsr_init(p, dump.length);
  const segs = [];
  let n = 0, el = 0;
  while (n < frames) {
    const t = performance.now();
    const k = x.gsr_run(Math.min(seg, frames - n));
    const d = performance.now() - t;
    if (k === 0) break;
    segs.push(d / k);
    n += k; el += d;
  }
  console.log(`run: ${n} frames in ${(el / 1000).toFixed(3)} s (${(el / n).toFixed(2)} ms/frame) | all-frames hash ${hex(x, 0)} | vram hash ${hex(x, 4)}`);
  if (!best) best = segs; else best = best.map((v, i) => Math.min(v, segs[i]));
}
console.log(`per ${seg} frames (min over runs, ms/frame): ${best.map(v => v.toFixed(1)).join(' ')}`);
