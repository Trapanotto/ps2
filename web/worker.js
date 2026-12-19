// PS2 core worker (module worker). Owns the wasm instance and the run loop.
//
// Messages in  (main -> worker):
//   {type:'loadElf', data:ArrayBuffer}  (transferred)  init machine, load ELF, start
//   {type:'loadBios', data:ArrayBuffer} (transferred)  init machine, boot 4 MiB BIOS, start
//   {type:'pause'} / {type:'resume'}
//   {type:'reset'}                       re-init machine, re-run the last loaded image (ELF or BIOS)
//   {type:'pad', buttons}                DualShock bits, active high
//   {type:'init', canvas, renderer}      OffscreenCanvas for WebGPU output (transferred) and the
//                                        wanted renderer: 'auto' | 'webgpu' | 'software'
//   {type:'setRenderer', mode}           switch renderer at run time (same values)
//   {type:'insertDisc', file:File}       put a disc image (.iso / raw .bin) into the drive; the File
//                                        stays here and is read on demand (never copied whole)
//   {type:'ejectDisc'}                   open the tray and take the disc out
//   {type:'fastBoot', on}                skip BIOS menu and logo at the next BIOS start
//   {type:'audioPort', port}             MessagePort to the AudioWorklet (transferred); sample
//                                        blocks {type:'pcm', data:ArrayBuffer} go there directly
//   {type:'audioEnable', on}             collect and send audio (48 kHz stereo Int16)
// Messages out (worker -> main):
//   {type:'ready'}
//   {type:'loaded', kind:'elf'|'bios', ok, size}
//   {type:'frame', rgba:ArrayBuffer, width, height}   (transferred)
//   {type:'tty', text, source:'ee'|'iop'}
//   {type:'stats', fps, speed, pc, iopPc, bios, cycles, halted, paused, running, hasProgram, errored}
//   {type:'log', text}
//   {type:'error', message}
//   {type:'renderer', active:'webgpu'|'software', wanted, info, reason}
//   {type:'disc', ok, name, info, discType, message}   disc state after insert/eject (name null: no disc)

import { createJitHost } from './jit.js';
import { createGpuRenderer } from './gpu.js';
import { createMemcardHost } from './memcard.js';

const CYCLES_PER_SECOND = 294912000;
const STATS_INTERVAL_MS = 250;
const BIOS_SIZE = 4 * 1024 * 1024;
const DISC_PROBE_BYTES = 64 * 1024;
const DISC_CHUNK_BLOCKS = 32;       // cache granularity: 32 blocks (64 KiB for ISO images)
const DISC_CACHE_CHUNKS = 64;       // up to 4 MiB of cached image data

let eeDecoder = new TextDecoder('utf-8');
let iopDecoder = new TextDecoder('utf-8');
const queue = [];

let ex = null;            // wasm exports (memory, ps2_*)
const memcards = createMemcardHost({ getEx: () => ex, post }); // memory cards (web/memcard.js)
let ready = false;
let initFailed = false;
let statsTimer = null;

let image = null;         // last loaded image {kind:'elf'|'bios', bytes:Uint8Array}; reused by reset
let hasProgram = false;
let paused = false;
let errored = false;
let pad = 0;
let disc = null;          // inserted image {file:File, block, name, cache:Map}; survives reset
let fastBoot = false;
let discReader = null;    // FileReaderSync (workers only)

let timer = null;         // non-null == run loop active (see loopGen)

// ---- renderer ----
let gpuCanvas = null;     // OffscreenCanvas from the main thread (WebGPU output)
let wanted = 'auto';      // 'auto' | 'webgpu' | 'software'
let gpu = null;           // WebGPU renderer (web/gpu.js) once created
let gpuActive = false;    // the core records GPU commands
let gpuFailed = '';       // why WebGPU is unavailable (empty: not tried or fine)
let switching = false;    // renderer switch in progress (run loop paused)
let gpuInit = null;       // pending createGpuRenderer promise
let inFrame = null;       // promise of the frame being run (renderer switches wait for it)
let rendererQueue = Promise.resolve(); // serialises renderer switches
let gpuDebug = '';        // test hook from ?gpudebug=: 'nogpu' (WebGPU unavailable), 'lose' (device loss after 300 frames)
let gpuFrames = 0;
const GPU_INIT_TIMEOUT_MS = 10000;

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
  const imports = { env: { ...jit.env, disc_read: discRead } };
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

// ---- disc image access ------------------------------------------------------
//
// The core calls env.disc_read(lba, count, ptr) synchronously from inside a frame. The image
// stays a File (on the user's disk); blocks are read with FileReaderSync from File slices, in
// 64 KiB chunks with a small LRU cache. Nothing is uploaded anywhere.

function discChunk(index) {
  const c = disc.cache.get(index);
  if (c) {
    disc.cache.delete(index); // move to the most recently used end
    disc.cache.set(index, c);
    return c;
  }
  const bytesPerChunk = DISC_CHUNK_BLOCKS * disc.block;
  const start = index * bytesPerChunk;
  const end = Math.min(start + bytesPerChunk, disc.file.size);
  if (!discReader) discReader = new FileReaderSync();
  const data = new Uint8Array(discReader.readAsArrayBuffer(disc.file.slice(start, end)));
  disc.cache.set(index, data);
  if (disc.cache.size > DISC_CACHE_CHUNKS) disc.cache.delete(disc.cache.keys().next().value);
  return data;
}

function discRead(lba, count, ptr) {
  if (!disc || !ex) return -1;
  lba >>>= 0;
  count >>>= 0;
  try {
    const bs = disc.block;
    let done = 0;
    while (done < count) {
      const block = lba + done;
      const index = Math.floor(block / DISC_CHUNK_BLOCKS);
      const chunk = discChunk(index);
      const first = block - index * DISC_CHUNK_BLOCKS;
      const n = Math.min(count - done, DISC_CHUNK_BLOCKS - first);
      const src = chunk.subarray(first * bs, (first + n) * bs);
      if (src.length !== n * bs) return done; // past the end of the file
      // View created after the read: wasm memory may have grown meanwhile.
      new Uint8Array(ex.memory.buffer, ptr + done * bs, n * bs).set(src);
      done += n;
    }
    return done;
  } catch (e) {
    post({ type: 'log', text: `[disc] Lesefehler bei LBA ${lba}: ${describe(e)}\n` });
    return -1;
  }
}

function discMessage() {
  const n = ex.ps2_disc_msg_len();
  return n ? new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.ps2_disc_msg_ptr(), n).slice()) : '';
}

// Gives the core the current disc (after ps2_init or a new image). Returns the type code.
function attachDisc() {
  if (!disc) return 0;
  const head = new Uint8Array(discReader.readAsArrayBuffer(disc.file.slice(0, DISC_PROBE_BYTES)));
  const size = disc.file.size;
  const block = withWasmBuffer(head, (p, n) => ex.ps2_disc_probe(p, n, size % 0x100000000, Math.floor(size / 0x100000000)));
  if (!block) throw new Error(discMessage() || 'Abbild nicht erkannt');
  if (block !== disc.block) {
    disc.block = block;
    disc.cache.clear();
  }
  const name = new TextEncoder().encode(disc.name);
  return withWasmBuffer(name, (p, n) => ex.ps2_disc_insert(p, n));
}

function postDisc(ok, message = '') {
  post({ type: 'disc', ok, name: disc ? disc.name : null, info: disc ? discMessage() : '', discType: disc ? ex.ps2_disc_info() : 0, message });
}

function cmdInsertDisc(file) {
  if (!discReader) discReader = new FileReaderSync();
  const prev = disc;
  disc = { file, block: 2048, name: file.name || 'disc.iso', cache: new Map() };
  let t;
  try {
    t = attachDisc();
  } catch (e) {
    disc = prev;
    post({ type: 'log', text: `[disc] ${file.name}: ${e.message}\n` });
    postDisc(false, e.message);
    return;
  }
  const info = discMessage();
  post({ type: 'log', text: `[disc] eingelegt: ${info}${hasProgram && image && image.kind === 'bios' ? ' (Laufwerk geschlossen)' : ''}\n` });
  if (t === 0xff || t === 0x10 || t === 0xfd || t === 0xfe) {
    post({ type: 'log', text: '[disc] Hinweis: keine PS2-Disc erkannt (PS1-, Audio- oder Video-Disc). Das BIOS startet sie nicht als Spiel.\n' });
  }
  postDisc(true);
}

function cmdEjectDisc() {
  const had = ex.ps2_disc_eject() !== 0 || disc !== null;
  disc = null;
  if (had) post({ type: 'log', text: '[disc] ausgeworfen (Laufwerk offen)\n' });
  postDisc(true);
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

// Pacing. Two clocks drive the emulation, one frame per wake-up:
//  - audio master: while the AudioWorklet reports its buffer fill (and sound is on), a frame is
//    produced whenever the estimated buffered audio falls below AUDIO_TARGET_FRAMES. The audio
//    hardware clock then sets the long-run speed (exactly 100 % when the machine is fast enough).
//  - wall clock: otherwise emulated time (taken from the cycle counter, so PAL/NTSC and any
//    frame length are exact) is matched to performance.now() with a deadline that advances by the
//    emulated duration of each frame (no rounding drift, no timer granularity in the average).
// Waiting uses setTimeout only for the coarse part and MessageChannel yields for the rest
// (worker timers are clamped and coarse); every frame yields to the event loop.
const AUDIO_TARGET_FRAMES = 0.070 * 48000;   // buffered audio the loop aims at when frames are steady (70 ms)
const AUDIO_TARGET_MAX_FRAMES = 0.200 * 48000; // ... and at most this when frames stall (adaptive jitter cushion)
const AUDIO_REPORT_STALE_MS = 150;           // no fill report for this long: fall back to the wall clock
const MAX_BEHIND_MS = 100;                   // wall clock: longer backlog is dropped, not caught up
const SPIN_BELOW_MS = 2.5;                   // waits shorter than this yield via MessageChannel only

let loopGen = 0;          // invalidates pending wake-ups
let nextDue = 0;          // wall clock: when the next frame is due (performance.now ms)
let paceMode = 'zeit';    // 'audio' | 'zeit' (reported in stats)
let audioFill = null;     // last worklet report {fill, playing, t, sent}
let stallPeak = 0;         // recent worst frame time (ms), decays; sizes the audio cushion
let sentFrames = 0;       // sample frames handed to the worklet so far
const pace = { frameMs: 0, frameMax: 0, lateMs: 0, lateMax: 0, n: 0, dropped: 0, gapMax: 0, lastStart: 0, runMax: 0, gpuMax: 0, audioMax: 0 };
const yieldChannel = new MessageChannel();
let yieldCb = null;
yieldChannel.port1.onmessage = () => { const f = yieldCb; yieldCb = null; if (f) f(); };

function wake(ms, fn) {
  const gen = loopGen;
  const run = () => { if (gen === loopGen) fn(); };
  if (ms >= SPIN_BELOW_MS) {
    setTimeout(run, ms - 1.5);
  } else {
    yieldCb = run;
    yieldChannel.port2.postMessage(0);
  }
}

function stopLoop() {
  loopGen++;
  timer = null;
  resetAudioBuffer();
}

function ensureLoop() {
  if (timer !== null || !hasProgram || paused || errored) return;
  timer = true;
  nextDue = performance.now();
  audioFill = null;
  pace.lastStart = 0;
  wake(0, tick);
}

// Estimated buffered audio (sample frames) right now, or null when the worklet is not reporting.
function estimateFill(now) {
  if (!audioOn || !audioPort || !audioFill || now - audioFill.t > AUDIO_REPORT_STALE_MS) return null;
  const consumed = audioFill.playing ? (now - audioFill.t) * 48 : 0;
  return audioFill.fill + (sentFrames - audioFill.sent) - consumed;
}

function tick() {
  if (!hasProgram || paused || errored) { timer = null; return; }
  if (inFrame || switching || (gpuActive && gpu && gpu.busy())) {
    // A frame is awaiting the GPU readback, the GPU is busy, or a renderer switch is running.
    wake(1, tick);
    return;
  }
  const now = performance.now();
  const fill = estimateFill(now);
  const mode = fill === null ? 'zeit' : 'audio';
  if (mode !== paceMode) {
    paceMode = mode;
    if (audioPort) audioPort.postMessage({ type: 'paced', on: mode === 'audio' });
    nextDue = now;          // no burst or stall when the master clock changes
  }
  let late;
  if (mode === 'audio') {
    // After repeated underruns the worklet wants a bigger cushion before it restarts; the target
    // must stay above that or the buffer would never reach it.
    const cushion = Math.min(AUDIO_TARGET_MAX_FRAMES, (stallPeak * 1.1 + 10) * 48);
    const target = Math.max(AUDIO_TARGET_FRAMES, cushion, audioFill.start + 960);
    if (fill >= target) {
      wake(Math.min(4, (fill - target) / 48), tick);
      return;
    }
    late = 0;
    nextDue = now;
  } else {
    const wait = nextDue - now;
    if (wait > 0) { wake(wait, tick); return; }
    late = -wait;
    if (late > MAX_BEHIND_MS) { pace.dropped += late; nextDue = now; late = 0; }
  }
  runOne(now, late);
}

async function runOne(t0, late) {
  const c0 = ex.ps2_cycles();
  inFrame = stepFrame();
  const ok = await inFrame;
  inFrame = null;
  if (!ok) { timer = null; return; } // trap: errored is set, loop stays stopped
  const dt = performance.now() - t0;
  if (pace.lastStart && t0 - pace.lastStart > pace.gapMax) pace.gapMax = t0 - pace.lastStart;
  pace.lastStart = t0;
  if (dt > stallPeak) stallPeak = dt;
  pace.frameMs += dt; pace.lateMs += late; pace.n++;
  if (dt > pace.frameMax) pace.frameMax = dt;
  if (late > pace.lateMax) pace.lateMax = late;
  // Emulated time of this frame from the core's own cycle counter.
  const emuMs = ((ex.ps2_cycles() - c0) / CYCLES_PER_SECOND) * 1000;
  nextDue += emuMs > 0 && emuMs < 100 ? emuMs : 1000 / 59.94;
  if (!hasProgram || paused || errored) { timer = null; return; }
  tick();
}

async function stepFrame() {
  try {
    const ta = performance.now();
    ex.ps2_run_frame();
    const tb = performance.now();
    if (tb - ta > pace.runMax) pace.runMax = tb - ta;
    if (gpuActive) {
      await submitGpu();
      const tc = performance.now() - tb;
      if (tc > pace.gpuMax) pace.gpuMax = tc;
      if (gpuDebug === 'lose' && ++gpuFrames === 300) {
        gpu.destroy();
        onGpuLost('simuliert (?gpudebug=lose)');
      }
    }
    else sendFramebuffer();
    frames++;
    drainOutput();
    pumpAudio();
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

// Submits the recorded GPU commands. If the core stopped mid-frame for a VRAM readback
// (local->host transfer), waits for the pages, hands them over and continues the frame.
async function submitGpu() {
  for (;;) {
    if (!gpuActive) return;
    const pkg = ex.ps2_gpu_pkg();
    if (!pkg) return;
    const hdr = new Uint32Array(ex.memory.buffer, pkg, 24).slice();
    const flags = gpu.submit(ex.memory, pkg, { vramPtr: ex.ps2_gpu_vram_ptr(), clutPtr: ex.ps2_gpu_clut_ptr() });
    ex.ps2_gpu_consumed();
    if (!(flags & 2)) return;
    await gpu.readPages(ex.memory, ex.ps2_gpu_vram_ptr(), hdr[13], hdr[14]);
    ex.ps2_gpu_readback_done();
    ex.ps2_run_frame();
  }
}

// ---- renderer selection ---------------------------------------------------

function postRenderer(reason = '') {
  const info = gpu ? [gpu.adapterInfo.vendor, gpu.adapterInfo.architecture].filter(Boolean).join(' ') : '';
  post({ type: 'renderer', active: gpuActive ? 'webgpu' : 'software', wanted, info, reason: reason || gpuFailed });
}

async function ensureGpu() {
  if (gpu && !gpu.isLost()) return gpu;
  if (!gpuCanvas) throw new Error('kein Canvas für WebGPU');
  if (gpuDebug === 'nogpu') throw new Error('simuliert (?gpudebug=nogpu)');
  if (!gpuInit) {
    let timer;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('Zeitüberschreitung beim Anlegen des Geräts')), GPU_INIT_TIMEOUT_MS);
    });
    gpuInit = Promise.race([createGpuRenderer({ canvas: gpuCanvas, onLost: onGpuLost }), timeout])
      .finally(() => { clearTimeout(timer); gpuInit = null; });
  }
  gpu = await gpuInit;
  return gpu;
}

function onGpuLost(message) {
  gpuFailed = `WebGPU-Gerät verloren (${message})`;
  post({ type: 'log', text: `[renderer] ${gpuFailed}, wechsle auf Software. Nur auf der GPU gezeichnete Bildinhalte gehen dabei verloren.\n` });
  gpu = null;
  if (gpuActive && ex) {
    gpuActive = false;
    try { ex.ps2_gpu_enable(0); } catch (e) { fail(e); }
  }
  postRenderer();
}

// Switch to the renderer `mode` wants ('auto' prefers WebGPU). Falls back to software.
// Calls are serialised; emulation keeps running in software while the GPU device is created.
function applyRenderer(mode) {
  wanted = mode;
  rendererQueue = rendererQueue.then(() => switchRenderer(mode)).catch(fail);
  return rendererQueue;
}

async function switchRenderer(mode) {
  if (mode !== wanted) return; // superseded by a later request
  const useGpu = mode !== 'software';
  if (useGpu && !gpuActive) {
    if (!gpu) postRenderer('WebGPU wird gestartet, bis dahin Software');
    try {
      await ensureGpu();
    } catch (e) {
      gpuFailed = `WebGPU nicht verfügbar: ${describe(e)}`;
      post({ type: 'log', text: `[renderer] ${gpuFailed}. Software-Renderer aktiv.\n` });
      postRenderer();
      return;
    }
    if (wanted === 'software') return;
    gpuFailed = '';
    // Software mode runs frames synchronously, so no frame is half done here. The next
    // package uploads the current VRAM and CLUT.
    ex.ps2_gpu_enable(1);
    gpuActive = true;
  } else if (!useGpu && gpuActive) {
    switching = true;
    try {
      if (inFrame) await inFrame;
      // Bring GPU VRAM and the current CLUT back into the core, then render in software.
      const pkg = ex.ps2_gpu_pkg();
      const hdr = new Uint32Array(ex.memory.buffer, pkg, 24).slice();
      gpu.submit(ex.memory, pkg, { vramPtr: ex.ps2_gpu_vram_ptr(), clutPtr: ex.ps2_gpu_clut_ptr() });
      ex.ps2_gpu_consumed();
      const vram = await gpu.readVram();
      const clut = await gpu.readClut(hdr[15]);
      new Uint32Array(ex.memory.buffer, ex.ps2_gpu_vram_ptr(), vram.length).set(vram);
      const c16 = new Uint16Array(ex.memory.buffer, ex.ps2_gpu_clut_ptr(), 512);
      for (let i = 0; i < 512; i++) c16[i] = clut[i];
      ex.ps2_gpu_enable(0);
      gpuActive = false;
    } finally {
      switching = false;
    }
  }
  postRenderer();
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

// ---- audio ------------------------------------------------------------------
//
// After every frame the samples the SPU2 produced (~800 frames at 48 kHz) go to the
// AudioWorklet as one transferred Int16 block. The core only buffers while enabled.

let audioPort = null;
let audioOn = false;

function resetAudioBuffer() {
  audioFill = null;
  if (audioPort) audioPort.postMessage({ type: 'reset' });
}

function applyAudio() {
  if (ex && ex.ps2_audio_enable) ex.ps2_audio_enable(audioOn && audioPort ? 1 : 0);
}

function pumpAudio() {
  if (!audioOn || !audioPort || !ex.ps2_audio_take) return;
  for (;;) {
    const n = ex.ps2_audio_take(4096);
    if (!n) return;
    const pcm = new Int16Array(ex.memory.buffer, ex.ps2_audio_ptr(), n * 2).slice();
    audioPort.postMessage({ type: 'pcm', data: pcm.buffer }, [pcm.buffer]);
    sentFrames += n;
    if (n < 4096) return;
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

// Optional analog sticks (lx, ly, rx, ry; 0..255, 128 = centre); ignored if the core lacks the export.
let analog = null;
function applyAnalog() {
  if (analog && typeof ex.ps2_set_pad_analog === 'function') {
    guard(() => ex.ps2_set_pad_analog(analog.lx & 255, analog.ly & 255, analog.rx & 255, analog.ry & 255));
  }
}

// (Re)create the machine, apply pad state, re-run the last loaded image if any.
function boot() {
  stopLoop();
  hasProgram = false;
  errored = false;
  memcards.beforeBoot();
  ex.ps2_init();
  if (gpuActive) ex.ps2_gpu_enable(1);
  ex.ps2_set_pad(pad);
  applyAnalog();
  ex.ps2_fast_boot(fastBoot ? 1 : 0);
  // The disc stays in the drive across resets (it is there at power-on).
  if (disc) {
    try {
      attachDisc();
    } catch (e) {
      post({ type: 'log', text: `[disc] ${disc.name} nicht mehr lesbar: ${e.message}\n` });
      disc = null;
      postDisc(false, e.message);
    }
  }
  frames = 0;
  statsCycles = null;
  eeDecoder = new TextDecoder('utf-8');
  iopDecoder = new TextDecoder('utf-8');

  if (image === null) {
    post({ type: 'log', text: 'Maschine zurückgesetzt. Kein Programm geladen.\n' });
    memcards.afterBoot();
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
    // boot_bios recreates the machine (and its GS).
    if (gpuActive) ex.ps2_gpu_enable(1);
    drainOutput();
    hasProgram = true;
    post({ type: 'loaded', kind: 'bios', ok: true, size: image.bytes.length });
  }
  applyAudio(); // ps2_init / ps2_load_bios recreate the machine
  memcards.afterBoot();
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

// Pacing metrics since the last stats message (frame production time, lateness, mode).
function paceStats() {
  const n = pace.n || 1;
  stallPeak *= 0.985; // half-life ~ 11 s of stats ticks (250 ms)
  const r = { mode: paceMode, frameMs: pace.frameMs / n, frameMax: pace.frameMax, lateMs: pace.lateMs / n, lateMax: pace.lateMax, gapMax: pace.gapMax, runMax: pace.runMax, gpuMax: pace.gpuMax, droppedMs: pace.dropped, sentFrames };
  pace.frameMs = pace.lateMs = pace.frameMax = pace.lateMax = pace.gapMax = pace.runMax = pace.gpuMax = 0;
  pace.n = 0;
  return r;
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
      pace: paceStats(),
      renderer: gpuActive ? 'webgpu' : 'software',
      gpuMs: gpuActive && gpu ? gpu.stats.gpuMsAvg : null,
      submitMs: gpuActive && gpu ? gpu.stats.cpuMsAvg : null,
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
    case 'init':
      if (msg.canvas) gpuCanvas = msg.canvas;
      gpuDebug = msg.gpuDebug || '';
      wanted = ['webgpu', 'software'].includes(msg.renderer) ? msg.renderer : 'auto';
      applyRenderer(wanted);
      break;
    case 'peek': {
      // Debugging: a copy of guest RAM (window.ps2Debug.peek in main.js).
      const ram = ex.ps2_ram_ptr ? new Uint8Array(ex.memory.buffer, ex.ps2_ram_ptr() + msg.addr, msg.len).slice() : null;
      post({ type: 'peek', id: msg.id, bytes: ram });
      break;
    }
    case 'setRenderer':
      applyRenderer(['webgpu', 'software'].includes(msg.mode) ? msg.mode : 'auto');
      break;
    case 'insertDisc':
      guard(() => cmdInsertDisc(msg.file));
      break;
    case 'ejectDisc':
      guard(cmdEjectDisc);
      break;
    case 'fastBoot':
      fastBoot = !!msg.on;
      guard(() => ex.ps2_fast_boot(fastBoot ? 1 : 0));
      break;
    case 'audioPort':
      audioPort = msg.port;
      // Fill reports from the worklet drive the audio-master pacing (see tick()).
      audioPort.onmessage = (ev) => {
        const m = ev.data;
        if (m && m.type === 'fill') audioFill = { fill: m.fill, playing: m.playing, start: m.start || 0, t: performance.now(), sent: sentFrames };
      };
      guard(applyAudio);
      break;
    case 'audioEnable':
      audioOn = !!msg.on;
      if (!audioOn) audioFill = null;
      guard(applyAudio);
      break;
    case 'pad':
      pad = (msg.buttons >>> 0) & 0xffff;
      guard(() => ex.ps2_set_pad(pad));
      if (msg.analog) {
        analog = msg.analog;
        applyAnalog();
      }
      break;
    default:
      if (!memcards.handle(msg)) post({ type: 'log', text: `[worker] Unbekannter Befehl: ${msg.type}\n` });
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
  statsTimer = setInterval(() => {
    sendStats();
    memcards.tick();
  }, STATS_INTERVAL_MS);
  for (const msg of queue.splice(0)) handle(msg);
})();
