// Sound output on the main thread: AudioContext + AudioWorklet (web/audio-worklet.js).
//
// The emulator worker sends its sample blocks straight to the worklet over a MessageChannel
// (transferable buffers, no SharedArrayBuffer needed). The AudioContext is created on the
// first user gesture (browsers block audio before that). Mute and volume are kept in
// localStorage.

const KEY_VOLUME = 'ps2.audio.volume';
const KEY_MUTED = 'ps2.audio.muted';

export function setupAudio({ worker, muteBtn, volume, statusEl }) {
  let ctx = null;
  let node = null;
  let gain = null;
  let starting = null;
  let failed = '';
  let stats = null;
  const history = []; // recent worklet reports (debugging: ps2Audio.history())
  let muted = localStorage.getItem(KEY_MUTED) === '1';
  const saved = Number(localStorage.getItem(KEY_VOLUME));
  volume.value = String(Number.isFinite(saved) && localStorage.getItem(KEY_VOLUME) !== null ? saved : 80);

  function level() {
    const v = Number(volume.value) / 100;
    return muted ? 0 : v * v; // perceptual curve
  }

  function show() {
    muteBtn.textContent = muted ? 'Ton an' : 'Ton aus';
    muteBtn.setAttribute('aria-pressed', String(muted));
    if (failed) statusEl.textContent = `nicht verfügbar (${failed})`;
    else if (!ctx) statusEl.textContent = 'startet beim ersten Klick';
    else if (muted) statusEl.textContent = 'stumm';
    else if (ctx.state !== 'running') statusEl.textContent = 'angehalten (Klick zum Fortsetzen)';
    else if (!stats || !stats.received) statusEl.textContent = 'bereit, noch keine Daten';
    else statusEl.textContent = `Puffer ${stats.fillMs.toFixed(0)} ms, Aussetzer ${stats.underruns}`;
  }

  // The core only collects samples while somebody listens.
  function apply() {
    if (gain && ctx) gain.gain.setTargetAtTime(level(), ctx.currentTime, 0.015);
    worker.postMessage({ type: 'audioEnable', on: !!node && !muted && ctx.state === 'running' });
    show();
  }

  async function start() {
    if (failed) return;
    if (ctx) {
      if (ctx.state === 'suspended') await ctx.resume().catch(() => {});
      apply();
      return;
    }
    if (starting) return starting;
    starting = (async () => {
      try {
        try {
          ctx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' });
        } catch {
          ctx = new AudioContext({ latencyHint: 'interactive' }); // the worklet resamples
        }
        ctx.onstatechange = apply;
        await ctx.audioWorklet.addModule(new URL('./audio-worklet.js', import.meta.url));
        node = new AudioWorkletNode(ctx, 'ps2-audio', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
        gain = ctx.createGain();
        gain.gain.value = level();
        node.connect(gain).connect(ctx.destination);
        const ch = new MessageChannel();
        node.port.postMessage({ type: 'port', port: ch.port1 }, [ch.port1]);
        worker.postMessage({ type: 'audioPort', port: ch.port2 }, [ch.port2]);
        node.port.onmessage = (e) => {
          if (e.data.type === 'stats') {
            stats = e.data;
            history.push(stats);
            if (history.length > 2400) history.shift();
            show();
          }
        };
        if (ctx.state === 'suspended') await ctx.resume().catch(() => {});
      } catch (e) {
        failed = e && e.message ? e.message : String(e);
        node = null;
      }
      apply();
    })();
    return starting;
  }

  const gesture = () => { start(); };
  window.addEventListener('pointerdown', gesture, true);
  window.addEventListener('keydown', gesture, true);

  muteBtn.addEventListener('click', () => {
    muted = !muted;
    localStorage.setItem(KEY_MUTED, muted ? '1' : '0');
    apply();
  });
  volume.addEventListener('input', () => {
    localStorage.setItem(KEY_VOLUME, volume.value);
    if (muted && Number(volume.value) > 0) {
      muted = false;
      localStorage.setItem(KEY_MUTED, '0');
    }
    apply();
  });
  show();
  return { stats: () => stats, history: () => history, context: () => ctx };
}
