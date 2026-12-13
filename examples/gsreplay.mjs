// GS-only WASM benchmark: replays a `bios --gsdump` recording in a module built with
//   $env:RUSTFLAGS="--cfg gs_replay_wasm"; cargo build --release --target wasm32-unknown-unknown
// Usage: node examples/gsreplay.mjs <ps2_core.wasm> <dump> [frames] [reps]
import { readFileSync } from 'node:fs';

const [wasmPath, dumpPath, framesArg, repsArg] = process.argv.slice(2);
const bytes = readFileSync(wasmPath);
const dump = readFileSync(dumpPath);
const frames = Number(framesArg || 1e9);
const reps = Number(repsArg || 1);
const hex = (x, i) => (x.gsr_hash(i + 1) >>> 0).toString(16).padStart(8, '0') + (x.gsr_hash(i) >>> 0).toString(16).padStart(8, '0');
let best = Infinity;
for (let r = 0; r < reps; r++) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const x = instance.exports;
  const p = x.ps2_alloc(dump.length);
  new Uint8Array(x.memory.buffer, p, dump.length).set(dump);
  x.gsr_init(p, dump.length);
  const t = performance.now();
  const n = x.gsr_run(frames);
  const el = performance.now() - t;
  best = Math.min(best, el);
  console.log(`run: ${n} frames in ${(el / 1000).toFixed(3)} s (${(el / n).toFixed(2)} ms/frame) | all-frames hash ${hex(x, 0)} | vram hash ${hex(x, 4)}`);
}
console.log(`best: ${(best / 1000).toFixed(3)} s`);
