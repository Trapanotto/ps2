// UI logic on the main thread. The emulator core runs in worker.js.

import { setupAudio } from './audio.js';
import { initMemcardUI } from './memcard.js';

const LOG_MAX_LINES = 2000;

const ELF_EXT = /\.elf$/i;
const BIOS_EXT = /\.(bin|rom)$/i;
const DISC_EXT = /\.(iso|bin)$/i;
const UNSUPPORTED_DISC_EXT = /\.(cue|chd|cso|zso|mdf|mds|nrg|img|ccd|gz|7z|zip|rar)$/i;
const BIOS_SIZE = 4 * 1024 * 1024;

const $ = (id) => document.getElementById(id);
const canvas = $('screen');
const ctx = canvas.getContext('2d');
const fileInput = $('file');
const biosInput = $('biosFile');
const discInput = $('discFile');
const ejectBtn = $('ejectBtn');
const fastBootBox = $('fastBoot');
const discNameEl = $('discName');
const discInfoEl = $('discInfo');
const demoBtn = $('demo');
const pauseBtn = $('pause');
const resetBtn = $('reset');
const logEl = $('tty');
const overlay = $('dropOverlay');
const gpuCanvas = $('screenGpu');
const rendererSel = $('renderer');
const el = {
  state: $('stState'),
  fps: $('stFps'),
  speed: $('stSpeed'),
  pc: $('stPc'),
  iopPc: $('stIopPc'),
  cycles: $('stCycles'),
  renderer: $('stRenderer'),
  gpu: $('stGpu'),
  gpuWrap: $('stGpuWrap'),
};

let logLines = 0;
let iopAtLineStart = true;
let lastName = '';
let paused = false;
let buttons = 0;

const worker = new Worker('./worker.js', { type: 'module' });
worker.onmessage = (ev) => onWorkerMessage(ev.data);
const memcardUI = initMemcardUI(worker); // memory card panel (web/memcard.js)
worker.onerror = (ev) => appendLog(`[fehler] Worker: ${ev.message || 'unbekannter Fehler'}\n`);

// Renderer: ?renderer=software|webgpu forces one, default (auto) prefers WebGPU. The WebGPU
// canvas is drawn by the worker; software frames arrive as RGBA and go to the 2D canvas.
const urlRenderer = new URLSearchParams(location.search).get('renderer');
const initialRenderer = ['software', 'webgpu'].includes(urlRenderer) ? urlRenderer : 'auto';
const gpuDebug = new URLSearchParams(location.search).get('gpudebug') || '';
rendererSel.value = initialRenderer;
{
  let offscreen = null;
  try {
    if (gpuCanvas.transferControlToOffscreen) offscreen = gpuCanvas.transferControlToOffscreen();
  } catch {
    offscreen = null;
  }
  worker.postMessage({ type: 'init', canvas: offscreen, renderer: initialRenderer, gpuDebug }, offscreen ? [offscreen] : []);
}
// Sound (web/audio.js): starts with the first click or key press.
window.ps2Audio = setupAudio({ worker, muteBtn: $('muteBtn'), volume: $('volume'), statusEl: $('stAudio') });

rendererSel.addEventListener('change', () => {
  worker.postMessage({ type: 'setRenderer', mode: rendererSel.value });
});

// Debugging from the console: await ps2Debug.peek(addr, len) returns guest RAM bytes.
const peekWaiters = new Map();
let peekId = 0;
window.ps2Debug = {
  peek(addr, len) {
    const id = ++peekId;
    return new Promise((resolve) => {
      peekWaiters.set(id, resolve);
      worker.postMessage({ type: 'peek', id, addr, len });
    });
  },
};

function showRenderer(msg) {
  const gpuOn = msg.active === 'webgpu';
  gpuCanvas.classList.toggle('hidden', !gpuOn);
  canvas.classList.toggle('hidden', gpuOn);
  el.renderer.textContent = gpuOn ? `WebGPU${msg.info ? ` (${msg.info})` : ''}` : 'Software';
  el.renderer.title = msg.reason || '';
  el.gpuWrap.classList.toggle('hidden', !gpuOn);
  appendLog(`[renderer] aktiv: ${el.renderer.textContent}${msg.reason ? ` – ${msg.reason}` : ''}\n`);
}

// ---- log ------------------------------------------------------------------

function countNewlines(text) {
  let n = 0;
  for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) === 10) n++;
  return n;
}

// Each chunk becomes one <span>; the log is capped at LOG_MAX_LINES lines by
// dropping the oldest spans.
function appendLog(text, cls = '') {
  if (!text) return;
  const span = document.createElement('span');
  if (cls) span.className = cls;
  span.textContent = text;
  span._lines = countNewlines(text);
  logEl.append(span);
  logLines += span._lines;
  while (logLines > LOG_MAX_LINES && logEl.firstChild) {
    const old = logEl.firstChild;
    logLines -= old._lines || 0;
    old.remove();
  }
  logEl.scrollTop = logEl.scrollHeight;
}

// Adds "[IOP] " at the start of every line. Tracks whether the chunk starts
// mid-line, because the IOP output arrives in arbitrary chunks.
function prefixIopLines(text) {
  const parts = text.split('\n');
  let out = '';
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    if (i > 0) {
      out += '\n';
      iopAtLineStart = true;
    }
    if (part === '' && i === parts.length - 1) break; // nothing after the last newline yet
    if (iopAtLineStart) {
      out += '[IOP] ';
      iopAtLineStart = false;
    }
    out += part;
  }
  return out;
}

// ---- worker messages --------------------------------------------------------

function onWorkerMessage(msg) {
  switch (msg.type) {
    case 'ready':
      appendLog('[system] Emulatorkern bereit.\n');
      break;
    case 'frame':
      drawFrame(msg);
      break;
    case 'tty':
      if (msg.source === 'iop') appendLog(prefixIopLines(msg.text), 'iop');
      else appendLog(msg.text, 'ee');
      break;
    case 'stats':
      updateStats(msg);
      break;
    case 'loaded':
      if (msg.kind === 'bios') {
        if (msg.ok) appendLog(`[lader] BIOS ${lastName || ''} gebootet.\n`);
        else appendLog('[lader] BIOS konnte nicht gebootet werden.\n');
      } else if (msg.ok) {
        appendLog(`[lader] ${lastName || 'Programm'} geladen (${msg.size} Bytes).\n`);
      } else {
        appendLog('[lader] ELF konnte nicht geladen werden.\n');
      }
      break;
    case 'log':
      appendLog(msg.text);
      break;
    case 'renderer':
      showRenderer(msg);
      break;
    case 'disc':
      showDisc(msg);
      break;
    case 'peek':
      peekWaiters.get(msg.id)?.(msg.bytes);
      peekWaiters.delete(msg.id);
      break;
    case 'error':
      appendLog(`\n[fehler] ${msg.message}\n`);
      break;
    default:
      if (!memcardUI.onMessage(msg)) appendLog(`[worker] unbekannte Nachricht: ${msg.type}\n`);
  }
}

function drawFrame({ rgba, width, height }) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

function stateText(s) {
  if (s.errored) return 'Fehler';
  if (!s.hasProgram) return 'kein Programm';
  if (s.paused) return 'pausiert';
  if (s.halted) return 'angehalten';
  return 'läuft';
}

const hex32 = (v) => `0x${(v >>> 0).toString(16).padStart(8, '0')}`;

function updateStats(s) {
  paused = s.paused;
  pauseBtn.textContent = paused ? 'Weiter' : 'Pause';
  el.state.textContent = stateText(s);
  el.fps.textContent = s.fps.toFixed(1);
  el.speed.textContent = `${s.speed.toFixed(1)} %`;
  if (s.pace) {
    // Pacing details (clock, time per frame, lateness) as tooltip; ps2Pace for debugging.
    window.ps2Pace = s.pace;
    (window.ps2PaceLog || (window.ps2PaceLog = [])).push(s.pace);
    if (window.ps2PaceLog.length > 4000) window.ps2PaceLog.shift();
    el.speed.title = `Takt: ${s.pace.mode === 'audio' ? 'Audio' : 'Uhr'}, Frame ${s.pace.frameMs.toFixed(1)} ms (max ${s.pace.frameMax.toFixed(1)}), Verspätung ${s.pace.lateMs.toFixed(1)} ms`;
  }
  el.pc.textContent = hex32(s.pc);
  // The IOP only runs meaningfully under a BIOS boot.
  el.iopPc.textContent = s.bios && s.hasProgram && !s.errored ? hex32(s.iopPc) : '–';
  el.cycles.textContent = Math.round(s.cycles).toLocaleString('de-DE');
  if (s.renderer === 'webgpu') {
    const g = s.gpuMs === null || s.gpuMs === undefined ? '–' : `${s.gpuMs.toFixed(1)} ms`;
    const c = s.submitMs === null || s.submitMs === undefined ? '' : `, Übergabe ${s.submitMs.toFixed(1)} ms`;
    el.gpu.textContent = g + c;
  }
}

// ---- disc -------------------------------------------------------------------

const DISC_TYPES = { 0x12: 'PS2-CD', 0x14: 'PS2-DVD', 0x10: 'PS1-CD', 0xfd: 'Audio-CD', 0xfe: 'DVD-Video', 0xff: 'unbekannt' };

function showDisc(msg) {
  if (!msg.ok && msg.message) appendLog(`[disc] Abbild nicht verwendbar: ${msg.message}\n`);
  const has = msg.name !== null && msg.name !== undefined;
  discNameEl.textContent = has ? msg.name : 'keine';
  // info: "name (PS2-DVD, 2295104 Sektoren, ...) Start: cdrom0:\..." – the name is shown already.
  let info = has ? msg.info || '' : '';
  if (has && info.startsWith(msg.name)) info = info.slice(msg.name.length).trim();
  discInfoEl.textContent = info || (has ? `(${DISC_TYPES[msg.discType] || 'unbekannt'})` : '');
  ejectBtn.disabled = !has;
}

function insertDisc(file) {
  if (UNSUPPORTED_DISC_EXT.test(file.name)) {
    appendLog(`[disc] ${file.name}: dieses Format wird nicht unterstützt. Unterstützt sind .iso (2048-Byte-Sektoren) und rohe .bin-Abbilder mit einer Datenspur (2352 Bytes); Mehrspur-.cue, CHD und CSO bitte vorher in ein .iso umwandeln.\n`);
    return;
  }
  appendLog(`[disc] lege ${file.name} ein (${(file.size / 1048576).toFixed(1)} MiB, wird lokal gelesen) ...\n`);
  // The File object itself goes to the worker (no copy of the contents).
  worker.postMessage({ type: 'insertDisc', file });
}

discInput.addEventListener('change', () => {
  const file = discInput.files[0];
  if (file) insertDisc(file);
  discInput.value = '';
});
$('discBtn').addEventListener('click', () => discInput.click());
ejectBtn.addEventListener('click', () => worker.postMessage({ type: 'ejectDisc' }));
fastBootBox.checked = false;
fastBootBox.addEventListener('change', () => {
  worker.postMessage({ type: 'fastBoot', on: fastBootBox.checked });
  appendLog(`[disc] Schnellstart ${fastBootBox.checked ? 'an' : 'aus'} (wirkt beim nächsten BIOS-Start oder Reset).\n`);
});

// ---- loading ----------------------------------------------------------------

function sendImage(type, buf, name, label) {
  lastName = name;
  appendLog(`[lader] lade ${label} ${name} (${buf.byteLength} Bytes) ...\n`);
  worker.postMessage({ type, data: buf }, [buf]);
}

// kind: 'elf' | 'bios'
async function loadFile(file, kind) {
  try {
    if (kind === 'elf') {
      if (!ELF_EXT.test(file.name)) {
        appendLog(`[hinweis] ${file.name} hat keine .elf-Endung, wird trotzdem versucht.\n`);
      }
      sendImage('loadElf', await file.arrayBuffer(), file.name, 'ELF');
    } else {
      sendImage('loadBios', await file.arrayBuffer(), file.name, 'BIOS');
    }
  } catch (e) {
    appendLog(`[fehler] ${file.name} konnte nicht gelesen werden: ${e.message}\n`);
  }
}

async function loadDemo() {
  try {
    const resp = await fetch('./demo.elf', { cache: 'no-store' });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    sendImage('loadElf', await resp.arrayBuffer(), 'demo.elf', 'ELF');
  } catch (e) {
    appendLog(`[fehler] demo.elf nicht ladbar: ${e.message}\n`);
  }
}

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) loadFile(file, 'elf');
  fileInput.value = ''; // allow loading the same file again
});

biosInput.addEventListener('change', () => {
  const file = biosInput.files[0];
  if (file) loadFile(file, 'bios');
  biosInput.value = '';
});

$('loadBtn').addEventListener('click', () => fileInput.click());
$('biosBtn').addEventListener('click', () => biosInput.click());
demoBtn.addEventListener('click', loadDemo);

pauseBtn.addEventListener('click', () => {
  worker.postMessage({ type: paused ? 'resume' : 'pause' });
});

resetBtn.addEventListener('click', () => {
  worker.postMessage({ type: 'reset' });
});

// Drag & drop of a file anywhere on the page. .elf loads as ELF, .iso as disc, .bin/.rom of
// exactly 4 MiB as BIOS, any other .bin as disc image, anything else is tried as ELF.
let dragDepth = 0;
const hasFiles = (e) => !!e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files');

window.addEventListener('dragenter', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth++;
  overlay.classList.add('show');
});
window.addEventListener('dragleave', (e) => {
  if (!hasFiles(e)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) overlay.classList.remove('show');
});
window.addEventListener('dragover', (e) => {
  if (hasFiles(e)) e.preventDefault();
});
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  overlay.classList.remove('show');
  const file = e.dataTransfer.files[0];
  if (!file) return;
  if (ELF_EXT.test(file.name)) loadFile(file, 'elf');
  else if (BIOS_EXT.test(file.name) && (file.size === BIOS_SIZE || /\.rom$/i.test(file.name))) loadFile(file, 'bios');
  else if (DISC_EXT.test(file.name) || UNSUPPORTED_DISC_EXT.test(file.name)) insertDisc(file);
  else loadFile(file, 'elf');
});

// ---- keyboard -------------------------------------------------------------

// DualShock button mask: bit0 Select, 1 L3, 2 R3, 3 Start, 4 Up, 5 Right, 6 Down, 7 Left,
// 8 L2, 9 R2, 10 L1, 11 R1, 12 Triangle, 13 Circle, 14 Cross, 15 Square.
// keys = default KeyboardEvent.code values (layout independent); pad = standard-mapping gamepad button.
const ACTIONS = [
  { id: 'up', label: 'D-Pad hoch', bit: 4, keys: ['ArrowUp'], pad: 12 },
  { id: 'down', label: 'D-Pad runter', bit: 6, keys: ['ArrowDown'], pad: 13 },
  { id: 'left', label: 'D-Pad links', bit: 7, keys: ['ArrowLeft'], pad: 14 },
  { id: 'right', label: 'D-Pad rechts', bit: 5, keys: ['ArrowRight'], pad: 15 },
  { id: 'cross', label: 'Kreuz', bit: 14, keys: ['KeyX'], pad: 0 },
  { id: 'circle', label: 'Kreis', bit: 13, keys: ['KeyC'], pad: 1 },
  { id: 'square', label: 'Viereck', bit: 15, keys: ['KeyS'], pad: 2 },
  { id: 'triangle', label: 'Dreieck', bit: 12, keys: ['KeyD'], pad: 3 },
  { id: 'l1', label: 'L1', bit: 10, keys: ['KeyQ'], pad: 4 },
  { id: 'r1', label: 'R1', bit: 11, keys: ['KeyW'], pad: 5 },
  { id: 'l2', label: 'L2', bit: 8, keys: [], pad: 6 },
  { id: 'r2', label: 'R2', bit: 9, keys: [], pad: 7 },
  { id: 'l3', label: 'L3', bit: 1, keys: [], pad: 10 },
  { id: 'r3', label: 'R3', bit: 2, keys: [], pad: 11 },
  { id: 'start', label: 'Start', bit: 3, keys: ['Enter', 'NumpadEnter'], pad: 9 },
  { id: 'select', label: 'Select', bit: 0, keys: ['ShiftLeft', 'ShiftRight'], pad: 8 },
];
const BINDINGS_KEY = 'ps2.keybindings.v1';
const STICK_DEADZONE = 0.3;      // radial deadzone for sticks
const STICK_DPAD_THRESHOLD = 0.4; // deadzone-rescaled left stick -> D-Pad (until the core takes analog values)
const TRIGGER_THRESHOLD = 0.4;   // analog triggers on pads that report them as values

let bindings = loadBindings();
let codeToBit = new Map();
const pressedKeys = new Set();
let kbMask = 0;
let padMask = 0;
let analogNow = { lx: 128, ly: 128, rx: 128, ry: 128 };
let sentAnalog = '';
let listening = null; // { action, btn } while waiting for a key press

function defaultBindings() {
  const b = {};
  for (const a of ACTIONS) b[a.id] = [...a.keys];
  return b;
}

function loadBindings() {
  const b = defaultBindings();
  try {
    const saved = JSON.parse(localStorage.getItem(BINDINGS_KEY) || 'null');
    if (saved && typeof saved === 'object') {
      for (const a of ACTIONS) {
        if (Array.isArray(saved[a.id]) && saved[a.id].every((c) => typeof c === 'string')) b[a.id] = saved[a.id];
      }
    }
  } catch { /* storage unavailable or corrupt: defaults */ }
  return b;
}

function saveBindings() {
  try {
    localStorage.setItem(BINDINGS_KEY, JSON.stringify(bindings));
  } catch { /* ignore */ }
}

function rebuildKeyMap() {
  codeToBit = new Map();
  for (const a of ACTIONS) for (const c of bindings[a.id]) codeToBit.set(c, a.bit);
}

function keyLabel(code) {
  const names = {
    ArrowUp: 'Pfeil ↑', ArrowDown: 'Pfeil ↓', ArrowLeft: 'Pfeil ←', ArrowRight: 'Pfeil →',
    Enter: 'Enter', NumpadEnter: 'Num-Enter', Space: 'Leertaste', Escape: 'Esc',
    ShiftLeft: 'Shift links', ShiftRight: 'Shift rechts', ControlLeft: 'Strg links', ControlRight: 'Strg rechts',
    AltLeft: 'Alt links', AltRight: 'Alt rechts', Backspace: 'Rücktaste', Tab: 'Tab',
  };
  if (names[code]) return names[code];
  return code.replace(/^Key/, '').replace(/^Digit/, '').replace(/^Numpad/, 'Num-');
}

function computeKbMask() {
  let m = 0;
  for (const c of pressedKeys) {
    const bit = codeToBit.get(c);
    if (bit !== undefined) m |= 1 << bit;
  }
  return m;
}

// Sends the merged (keyboard OR gamepad) state to the worker when it changed.
function pushPad() {
  const next = (kbMask | padMask) & 0xffff;
  const a = analogNow;
  const aKey = `${a.lx},${a.ly},${a.rx},${a.ry}`;
  if (next === buttons && aKey === sentAnalog) return;
  buttons = next;
  sentAnalog = aKey;
  // 'analog' is optional: the worker only forwards it if the core exports ps2_set_pad_analog.
  worker.postMessage({ type: 'pad', buttons, analog: { ...a } });
}

function setButtons(next) { // kept for the blur handlers: releases everything
  if (next === 0) {
    pressedKeys.clear();
    kbMask = 0;
    padMask = 0;
    analogNow = { lx: 128, ly: 128, rx: 128, ry: 128 };
  }
  pushPad();
}

// ---- key binding UI ---------------------------------------------------------

const legendEl = $('legend');
const bindGrid = $('bindGrid');
const bindHint = $('bindHint');
const bindBtns = new Map();

function keysText(id) {
  const k = bindings[id];
  return k.length ? k.map(keyLabel).join(' / ') : 'nicht belegt';
}

function renderBindings() {
  rebuildKeyMap();
  for (const a of ACTIONS) {
    const btn = bindBtns.get(a.id);
    if (btn && listening?.action !== a) {
      btn.textContent = keysText(a.id);
      btn.setAttribute('aria-label', `${a.label}: ${keysText(a.id)}. Zum Ändern aktivieren, dann Taste drücken.`);
    }
  }
  // Table of current keys in the legend.
  legendEl.textContent = '';
  for (const a of ACTIONS) {
    if (!bindings[a.id].length) continue;
    const row = document.createElement('div');
    const dt = document.createElement('dt');
    for (const [i, c] of bindings[a.id].entries()) {
      if (i) dt.append(' / ');
      const kbd = document.createElement('kbd');
      kbd.textContent = keyLabel(c);
      dt.append(kbd);
    }
    const dd = document.createElement('dd');
    dd.textContent = a.label;
    row.append(dt, dd);
    legendEl.append(row);
  }
}

function stopListening() {
  const l = listening;
  listening = null;
  bindHint.textContent = '';
  if (l) {
    l.btn.classList.remove('listening');
    renderBindings();
  }
}

function startListening(action, btn) {
  if (listening) stopListening();
  pressedKeys.clear();
  kbMask = 0;
  pushPad();
  listening = { action, btn };
  btn.classList.add('listening');
  btn.textContent = 'Taste drücken …';
  bindHint.textContent = `${action.label}: Taste drücken, Esc bricht ab.`;
}

for (const a of ACTIONS) {
  const row = document.createElement('div');
  row.className = 'bindrow';
  const span = document.createElement('span');
  span.textContent = a.label;
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.addEventListener('click', () => startListening(a, btn));
  btn.addEventListener('blur', () => { if (listening?.btn === btn) stopListening(); });
  bindBtns.set(a.id, btn);
  row.append(span, btn);
  bindGrid.append(row);
}
$('bindReset').addEventListener('click', () => {
  stopListening();
  bindings = defaultBindings();
  saveBindings();
  renderBindings();
  bindHint.textContent = 'Standardbelegung wiederhergestellt.';
});
renderBindings();

// ---- keyboard -------------------------------------------------------------

// Keys must not be swallowed while the user types into / operates form controls.
function isEditable(t) {
  return !!t && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName));
}

window.addEventListener('keydown', (e) => {
  if (listening) { // capture the next key as the new binding
    e.preventDefault();
    e.stopPropagation();
    if (e.repeat) return;
    if (e.code === 'Escape') { stopListening(); return; }
    const { action } = listening;
    for (const a of ACTIONS) {
      if (a !== action) bindings[a.id] = bindings[a.id].filter((c) => c !== e.code);
    }
    bindings[action.id] = [e.code];
    saveBindings();
    stopListening();
    bindHint.textContent = `${action.label} = ${keyLabel(e.code)}`;
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey || isEditable(e.target)) return;
  if (!codeToBit.has(e.code)) return;
  // A focused button keeps its Enter/Space activation.
  if (e.target?.tagName === 'BUTTON' && (e.code === 'Enter' || e.code === 'NumpadEnter' || e.code === 'Space')) return;
  e.preventDefault(); // no page scrolling, no browser shortcuts for bound keys
  pressedKeys.add(e.code);
  kbMask = computeKbMask();
  pushPad();
}, true);

window.addEventListener('keyup', (e) => {
  if (listening) { e.preventDefault(); return; }
  if (!pressedKeys.delete(e.code)) return;
  kbMask = computeKbMask();
  pushPad();
});

// Never leave buttons stuck when focus leaves the window.
window.addEventListener('blur', () => setButtons(0));
document.addEventListener('visibilitychange', () => {
  if (document.hidden) setButtons(0);
});

// ---- gamepad ----------------------------------------------------------------

const padNameEl = $('padName');
let padLabel = '';

function applyDeadzone(x, y) {
  const m = Math.hypot(x, y);
  if (m < STICK_DEADZONE) return [0, 0];
  const s = (Math.min(m, 1) - STICK_DEADZONE) / (1 - STICK_DEADZONE) / m; // rescale so output starts at 0
  return [x * s, y * s];
}
const toByte = (v) => Math.max(0, Math.min(255, Math.round(128 + v * 127.5)));

// Reads one standard-mapping pad: returns { mask, analog, active }.
function readPad(gp) {
  let mask = 0;
  const b = gp.buttons;
  const down = (i) => !!b[i] && (b[i].pressed || b[i].value > TRIGGER_THRESHOLD);
  for (const a of ACTIONS) if (down(a.pad)) mask |= 1 << a.bit;
  const ax = (i) => gp.axes[i] || 0;
  const [lx, ly] = applyDeadzone(ax(0), ax(1));
  const [rx, ry] = applyDeadzone(ax(2), ax(3));
  // Sticks drive the D-Pad until the core supports analog input.
  if (ly < -STICK_DPAD_THRESHOLD) mask |= 1 << 4;
  if (ly > STICK_DPAD_THRESHOLD) mask |= 1 << 6;
  if (lx < -STICK_DPAD_THRESHOLD) mask |= 1 << 7;
  if (lx > STICK_DPAD_THRESHOLD) mask |= 1 << 5;
  const analog = { lx: toByte(lx), ly: toByte(ly), rx: toByte(rx), ry: toByte(ry) };
  const active = mask !== 0 || analog.lx !== 128 || analog.ly !== 128 || analog.rx !== 128 || analog.ry !== 128;
  return { mask, analog, active };
}

function setPadLabel(text) {
  if (text === padLabel) return;
  padLabel = text;
  padNameEl.textContent = text;
}

// Called once per animation frame. Uses the first connected pad that currently has input
// (falls back to the first connected one for the displayed name).
function pollGamepads() {
  const pads = (navigator.getGamepads ? Array.from(navigator.getGamepads()) : []).filter((g) => g && g.connected);
  let mask = 0;
  let analog = { lx: 128, ly: 128, rx: 128, ry: 128 };
  let shown = null;
  for (const gp of pads) {
    if (gp.mapping && gp.mapping !== 'standard') { shown = shown || gp; continue; }
    const r = readPad(gp);
    shown = shown || gp;
    if (r.active) { mask = r.mask; analog = r.analog; shown = gp; break; }
  }
  if (!pads.length) setPadLabel('kein Controller erkannt (Taste am Controller drücken, falls angeschlossen)');
  else if (shown.mapping && shown.mapping !== 'standard') setPadLabel(`${shown.id} (Layout nicht „standard“, nicht unterstützt)`);
  else setPadLabel(shown.id);
  padMask = mask;
  analogNow = analog;
  pushPad();
}

window.addEventListener('gamepadconnected', (e) => {
  appendLog(`[eingabe] Controller verbunden: ${e.gamepad.id}\n`);
});
window.addEventListener('gamepaddisconnected', (e) => {
  appendLog(`[eingabe] Controller getrennt: ${e.gamepad.id}\n`);
  pollGamepads();
});

function frameLoop() {
  if (!document.hidden && !listening) pollGamepads();
  requestAnimationFrame(frameLoop);
}
if (navigator.getGamepads) requestAnimationFrame(frameLoop);
else setPadLabel('Gamepad-API nicht verfügbar');

Object.assign(window.ps2Debug, { pollGamepads, padMask: () => buttons });

appendLog('Bereit. ELF laden, BIOS laden, Disc laden, Demo starten oder Datei auf die Seite ziehen.\n');
