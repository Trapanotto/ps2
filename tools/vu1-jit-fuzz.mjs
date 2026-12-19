// VU1 recompiler checks under Node: node tools/vu1-jit-fuzz.mjs <ps2_core.wasm> [rounds] [seed] [runs]
// 1. random micro programs, interpreter vs JIT (`ps2_vu1_jit_fuzz`), `runs` VU1 runs each;
// 2. the hand-written transform / lighting programs (`ps2_vu1_jit_selftest`);
// 3. every deliberate mistranslation (`vu::jit::emit::BREAK` bits) must be detected.
// FLOAT=accurate selects the accurate float mode (`ps2_jit_config` key 10; default fast).
import { readFileSync } from 'node:fs';
import { createJitHost } from '../web/jit.js';

const [wasmPath, roundsArg, seedArg, runsArg] = process.argv.slice(2);
const rounds = Number(roundsArg || 2000);
const seed = Number(seedArg || 1);
const runs = Number(runsArg || 6);

const jit = createJitHost();
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), { env: { ...jit.env, disc_read: () => -1 } });
const x = instance.exports;
jit.attach(x);
const accurate = process.env.FLOAT === 'accurate';
x.ps2_jit_config(10, accurate ? 1 : 0);
console.log(`float mode ${accurate ? 'accurate' : 'fast'}`);
const msg = () => new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.ps2_jit_msg_ptr(), x.ps2_jit_msg_len()));

let fails = 0;
const t = performance.now();
const chunk = 100;
for (let r = 0; r < rounds; r += chunk) {
  const n = Math.min(chunk, rounds - r);
  const f = x.ps2_vu1_jit_fuzz(seed + r, n, runs, 0);
  if (f) console.log(`FAIL (seed ${seed + r}): ${msg()}`);
  fails += f;
  if (r === 0) console.log(`first chunk: ${msg()}`);
}
console.log(`${rounds} programs x ${runs} runs: ${fails} failing (${((performance.now() - t) / 1000).toFixed(1)} s) | compiled modules ${jit.stats.modules}, compile ${jit.stats.compileMs.toFixed(0)} ms`);

const st = x.ps2_vu1_jit_selftest(12);
console.log(`hand-written programs: ${st} differing runs | ${msg()}`);
fails += st;

const knobs = [
  [1, 'MADD computed as MSUB'],
  [2, 'flag results visible after 3 cycles'],
  [4, 'VI load-use hazard ignored'],
  [8, 'IADD computed as ISUB'],
  [16, 'VF stalls inside blocks ignored'],
  [32, 'Q committed one cycle early'],
];
let undetected = 0;
for (const [bit, what] of knobs) {
  const d = x.ps2_vu1_jit_fuzz(seed, 200, runs, bit);
  console.log(`deliberately broken (${what}): ${d} of 200 programs detected | ${msg().slice(0, 200)}`);
  if (d === 0) undetected++;
}
process.exit(fails === 0 && undetected === 0 ? 0 : 1);
