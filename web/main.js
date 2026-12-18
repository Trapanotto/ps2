// UI logic on the main thread. The emulator core runs in worker.js.

const LOG_MAX_LINES = 2000;

// DualShock bit per physical key (KeyboardEvent.code, layout independent).
const KEY_BITS = {
  ArrowUp: 4,     // D-Pad Up
  ArrowRight: 5,  // D-Pad Right
  ArrowDown: 6,   // D-Pad Down
  ArrowLeft: 7,   // D-Pad Left
  KeyX: 14,       // Cross
  KeyC: 13,       // Circle
  KeyS: 15,       // Square
  KeyD: 12,       // Triangle
  KeyQ: 10,       // L1
  KeyW: 11,       // R1
  Enter: 3,       // Start
  NumpadEnter: 3, // Start
  ShiftLeft: 0,   // Select
  ShiftRight: 0,  // Select
};
const ARROW_KEYS = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']);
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
      appendLog(`[worker] unbekannte Nachricht: ${msg.type}\n`);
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

function setButtons(next) {
  if (next === buttons) return;
  buttons = next;
  worker.postMessage({ type: 'pad', buttons });
}

window.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const bit = KEY_BITS[e.code];
  if (bit === undefined) return;
  if (ARROW_KEYS.has(e.code)) e.preventDefault(); // no page scrolling
  setButtons(buttons | (1 << bit));
});

window.addEventListener('keyup', (e) => {
  const bit = KEY_BITS[e.code];
  if (bit === undefined) return;
  setButtons(buttons & ~(1 << bit));
});

// Never leave buttons stuck when focus leaves the window.
window.addEventListener('blur', () => setButtons(0));
document.addEventListener('visibilitychange', () => {
  if (document.hidden) setButtons(0);
});

appendLog('Bereit. ELF laden, BIOS laden, Disc laden, Demo starten oder Datei auf die Seite ziehen.\n');
