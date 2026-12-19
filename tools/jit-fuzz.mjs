// Differential JIT fuzz under Node: node tools/jit-fuzz.mjs <ps2_core.wasm> [rounds] [seed] [cycles]
// Runs random EE programs through the block interpreter and the JIT (`ps2_jit_fuzz`), then
// repeats short runs with a deliberately mistranslated XOR, VMADD (computed as VMSUB) and
// eight MMI cases, each of which must be detected. Also runs the PS2 float rule table
// (`ps2_float_table`) on every execution path, JITs included, in both float modes.
// FLOAT=accurate runs the random programs in the accurate float mode (`ps2_jit_config`
// key 10; default fast).
import { readFileSync } from 'node:fs';
import { createJitHost } from '../web/jit.js';

const [wasmPath, roundsArg, seedArg, cyclesArg] = process.argv.slice(2);
const rounds = Number(roundsArg || 2000);
const seed = Number(seedArg || 1);
const cycles = Number(cyclesArg || 20000);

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
  const f = x.ps2_jit_fuzz(seed + r, n, cycles, 0);
  if (f) console.log(`FAIL (seed ${seed + r}): ${msg()}`);
  fails += f;
  if (r === 0) console.log(`first chunk: ${msg()}`);
}
console.log(`${rounds} programs: ${fails} failing (${((performance.now() - t) / 1000).toFixed(1)} s) | compiled modules ${jit.stats.modules}, compile ${jit.stats.compileMs.toFixed(0)} ms`);

// PS2 float rule table (special values) on the interpreters, the EE JIT and the VU1 JIT.
for (const mode of [0, 1]) {
  const table = x.ps2_float_table(mode);
  console.log(`float table (${mode ? 'accurate' : 'fast'}): ${msg()}`);
  fails += table;
}

const broken = x.ps2_jit_fuzz(seed, 200, cycles, 1);
console.log(`deliberately broken XOR: ${broken} of 200 programs detected | ${msg().slice(0, 300)}`);
const brokenVu = x.ps2_jit_fuzz(seed, 200, cycles, 4);
console.log(`deliberately broken VMADD: ${brokenVu} of 200 programs detected | ${msg().slice(0, 300)}`);
// Deliberately broken MMI translations (`emit::BREAK_MMI`), each must be detected.
const MMI_BREAKS = ['PADDUB without saturation', 'PADDSW / PSUBSW without saturation', 'QFSRV shift + 8 bits',
  'MADD rd zero-extended', 'PDIVW / DIV1 by zero: quotient 0', 'PMFHL.SLW unclamped', 'PHMSBH operands swapped',
  'MTSAB / MTSAH shift + 1'];
let mmiMissed = 0;
MMI_BREAKS.forEach((what, k) => {
  const n = x.ps2_jit_fuzz(seed, 200, cycles, (k + 1) << 8);
  if (!n) mmiMissed++;
  console.log(`deliberately broken MMI ${k + 1} (${what}): ${n} of 200 programs detected | ${msg().split(' | ').slice(-1)[0].slice(0, 160)}`);
});
process.exit(fails === 0 && broken > 0 && brokenVu > 0 && mmiMissed === 0 ? 0 : 1);
