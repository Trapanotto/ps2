// PS2 core worker (module worker). Owns the wasm instance and the run loop.
//
// Messages in  (main -> worker):
//   {type:'loadElf', data:ArrayBuffer}  (transferred)  init machine, load ELF, start
//   {type:'loadBios', data:ArrayBuffer} (transferred)  init machine, boot 4 MiB BIOS, start
//   {type:'pause'} / {type:'resume'}
//   {type:'reset'}                       re-init machine, re-run the last loaded image (ELF or BIOS)
//   {type:'pad', buttons}                DualShock bits, active high
// Messages out (worker -> main):
//   {type:'ready'}
//   {type:'loaded', kind:'elf'|'bios', ok, size}
//   {type:'frame', rgba:ArrayBuffer, width, height}   (transferred)
//   {type:'tty', text, source:'ee'|'iop'}
//   {type:'stats', fps, speed, pc, iopPc, bios, cycles, halted, paused, running, hasProgram, errored}
//   {type:'log', text}
//   {type:'error', message}

import { createJitHost } from './jit.js';

const CYCLES_PER_SECOND = 294912000;
const FRAME_MS = 1000 / 59.94;
const MAX_FRAMES_PER_TICK = 2;
const STATS_INTERVAL_MS = 250;
const MAX_CATCHUP_MS = 250;
const BIOS_SIZE = 4 * 1024 * 1024;

let eeDecoder = new TextDecoder('utf-8');
let iopDecoder = new TextDecoder('utf-8');
const queue = [];

let ex = null;            // wasm exports (memory, ps2_*)
let ready = false;
let initFailed = false;
let statsTimer = null;

let image = null;         // last loaded image {kind:'elf'|'bios', bytes:Uint8Array}; reused by reset
let hasProgram = false;
let paused = false;
let errored = false;
let pad = 0;

let timer = null;         // run-loop timeout id; non-null == loop running
let lastTick = 0;
let acc = 0;

let frames = 0;           // frames since last stats message
let statsT = 0;
let statsCycles = null;
let fps = 0;
let speed = 0;

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function describe(e) {
  if (e instanceof Error) return `${e.name}: ${e.message}`;
  return String(e);
}

async function loadCore() {
  const resp = await fetch('./ps2_core.wasm', { cache: 'no-store' });
  if (!resp.ok) throw new Error(`ps2_core.wasm nicht gefunden (HTTP ${resp.status})`);
  const jit = createJitHost();
  const imports = { env: { ...jit.env } };
  let instance;
  try {
    ({ instance } = await WebAssembly.instantiateStreaming(resp.clone(), imports));
  } catch {
    // Fallback: e.g. wrong Content-Type on the server.
    const bytes = await resp.arrayBuffer();
    ({ instance } = await WebAssembly.instantiate(bytes, imports));
  }
  jit.attach(instance.exports);
  return instance.exports;
}

function fail(e) {
  errored = true;
  stopLoop();
  post({ type: 'error', message: describe(e) });
}

function guard(fn) {
  try {
    fn();
  } catch (e) {
    fail(e);
  }
}

// ---- run loop -------------------------------------------------------------

function stopLoop() {
  if (timer !== null) clearTimeout(timer);
  timer = null;
}

function ensureLoop() {
  if (timer !== null || !hasProgram || paused || errored) return;
  lastTick = performance.now();
  acc = 0;
  timer = setTimeout(tick, 0);
}

function tick() {
  timer = null;
  if (!hasProgram || paused || errored) return;

  const now = performance.now();
  acc += now - lastTick;
  lastTick = now;
  if (acc > MAX_CATCHUP_MS) acc = MAX_CATCHUP_MS;

  let n = 0;
  let slow = false;
  while (acc >= FRAME_MS && n < MAX_FRAMES_PER_TICK && !slow) {
    const t0 = performance.now();
    if (!stepFrame()) return; // trap: errored is set, loop stays stopped
    acc -= FRAME_MS;
    n++;
    // A frame slower than real time (typical while a BIOS boots): yield to the
    // event loop so the stats timer and incoming messages get a turn.
    slow = performance.now() - t0 > FRAME_MS;
  }
  // Still behind after the frame budget: drop the backlog instead of spiralling.
  if (acc >= FRAME_MS) acc %= FRAME_MS;

  timer = setTimeout(tick, slow ? 0 : Math.max(1, Math.ceil(FRAME_MS - acc)));
}

function stepFrame() {
  try {
    ex.ps2_run_frame();
    frames++;
    sendFramebuffer();
    drainOutput();
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

function sendFramebuffer() {
  const w = ex.ps2_fb_width();
  const h = ex.ps2_fb_height();
  const p = ex.ps2_fb_ptr();
  if (!w || !h || !p) return;
  const len = w * h * 4;
  // Re-create the view from memory.buffer every time: memory may have grown.
  const src = new Uint8Array(ex.memory.buffer, p, len);
  const copy = new Uint8ClampedArray(len);
  copy.set(src);
  post({ type: 'frame', rgba: copy.buffer, width: w, height: h }, [copy.buffer]);
}

// Drains the EE and IOP TTY buffers. Each one has its own streaming decoder,
// so a split multi-byte UTF-8 sequence is kept for the next drain.
function drainOutput() {
  const eeLen = ex.ps2_tty_len();
  if (eeLen) {
    const bytes = new Uint8Array(ex.memory.buffer, ex.ps2_tty_ptr(), eeLen).slice();
    ex.ps2_tty_clear();
    const text = eeDecoder.decode(bytes, { stream: true });
    if (text) post({ type: 'tty', text, source: 'ee' });
  }
  const iopLen = ex.ps2_iop_tty_len();
  if (iopLen) {
    const bytes = new Uint8Array(ex.memory.buffer, ex.ps2_iop_tty_ptr(), iopLen).slice();
    ex.ps2_iop_tty_clear();
    const text = iopDecoder.decode(bytes, { stream: true });
    if (text) post({ type: 'tty', text, source: 'iop' });
  }
}

// ---- machine control ------------------------------------------------------

// Copies `bytes` into wasm memory, calls fn(ptr, len), and frees the buffer.
function withWasmBuffer(bytes, fn) {
  const n = bytes.length;
  const ptr = ex.ps2_alloc(n);
  try {
    new Uint8Array(ex.memory.buffer, ptr, n).set(bytes);
    return fn(ptr, n);
  } finally {
    ex.ps2_free(ptr, n);
  }
}

// (Re)create the machine, apply pad state, re-run the last loaded image if any.
function boot() {
  stopLoop();
  hasProgram = false;
  errored = false;
  ex.ps2_init();
  ex.ps2_set_pad(pad);
  frames = 0;
  statsCycles = null;
  eeDecoder = new TextDecoder('utf-8');
  iopDecoder = new TextDecoder('utf-8');

  if (image === null) {
    post({ type: 'log', text: 'Maschine zurückgesetzt. Kein Programm geladen.\n' });
    return;
  }

  if (image.kind === 'elf') {
    const rc = withWasmBuffer(image.bytes, (p, n) => ex.ps2_load_elf(p, n));
    drainOutput();
    hasProgram = rc === 0;
    post({ type: 'loaded', kind: 'elf', ok: hasProgram, size: image.bytes.length });
  } else {
    post({ type: 'log', text: 'BIOS wird gebootet, das kann einige Sekunden dauern ...\n' });
    withWasmBuffer(image.bytes, (p, n) => ex.ps2_load_bios(p, n));
    drainOutput();
    hasProgram = true;
    post({ type: 'loaded', kind: 'bios', ok: true, size: image.bytes.length });
  }
  ensureLoop();
}

function cmdLoad(kind, data) {
  const bytes = new Uint8Array(data);
  if (bytes.length === 0) {
    post({ type: 'log', text: `[${kind}] Leere Datei.\n` });
    post({ type: 'loaded', kind, ok: false, size: 0 });
    return;
  }
  if (kind === 'bios' && bytes.length !== BIOS_SIZE) {
    post({
      type: 'log',
      text: `[bios] Ungültige Größe: ${bytes.length} Bytes (erwartet ${BIOS_SIZE} Bytes = 4 MiB).\n`,
    });
    post({ type: 'loaded', kind, ok: false, size: bytes.length });
    return;
  }
  image = { kind, bytes };
  paused = false;
  boot();
}

function sendStats() {
  if (!ex) return;
  try {
    const now = performance.now();
    const cycles = ex.ps2_cycles();
    const dt = (now - statsT) / 1000;
    if (statsT && dt > 0) {
      const running = timer !== null;
      speed = running && statsCycles !== null
        ? Math.max(0, ((cycles - statsCycles) / CYCLES_PER_SECOND / dt) * 100)
        : 0;
      fps = frames / dt;
    }
    statsT = now;
    statsCycles = cycles;
    frames = 0;
    post({
      type: 'stats',
      fps,
      speed,
      pc: ex.ps2_pc() >>> 0,
      iopPc: ex.ps2_iop_pc() >>> 0,
      bios: image !== null && image.kind === 'bios',
      cycles,
      halted: ex.ps2_halted() !== 0,
      paused,
      running: timer !== null,
      hasProgram,
      errored,
    });
  } catch (e) {
    // Traps are reported by the run loop; stats failures are not fatal here.
    if (!errored) fail(e);
  }
}

// ---- message handling -----------------------------------------------------

function handle(msg) {
  if (!ex) {
    post({ type: 'error', message: 'Emulatorkern ist nicht bereit.' });
    return;
  }
  switch (msg.type) {
    case 'loadElf':
      guard(() => cmdLoad('elf', msg.data));
      break;
    case 'loadBios':
      guard(() => cmdLoad('bios', msg.data));
      break;
    case 'pause':
      paused = true;
      stopLoop();
      sendStats();
      break;
    case 'resume':
      paused = false;
      errored = false;
      if (!hasProgram) post({ type: 'log', text: 'Kein Programm geladen.\n' });
      ensureLoop();
      sendStats();
      break;
    case 'reset':
      guard(boot);
      break;
    case 'pad':
      pad = (msg.buttons >>> 0) & 0xffff;
      guard(() => ex.ps2_set_pad(pad));
      break;
    default:
      post({ type: 'log', text: `[worker] Unbekannter Befehl: ${msg.type}\n` });
  }
}

self.onmessage = (ev) => {
  if (!ready && !initFailed) {
    queue.push(ev.data);
    return;
  }
  handle(ev.data);
};

(async function init() {
  try {
    ex = await loadCore();
    ex.ps2_init();
  } catch (e) {
    initFailed = true;
    post({ type: 'error', message: `Emulatorkern konnte nicht geladen werden: ${describe(e)}` });
    return;
  }
  ready = true;
  post({ type: 'ready' });
  statsTimer = setInterval(sendStats, STATS_INTERVAL_MS);
  for (const msg of queue.splice(0)) handle(msg);
})();
