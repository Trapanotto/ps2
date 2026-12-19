// AudioWorklet: plays the emulator's 48 kHz stereo output.
//
// Sample blocks (interleaved Int16, transferred ArrayBuffers) arrive on a MessagePort that
// the main thread connects straight to the emulator worker. A small jitter buffer absorbs
// the bursty delivery (one block per emulated frame). Drift between emulation speed and the
// audio clock is corrected by resampling with a gently adapted ratio (at most +-0.5 %, far
// below an audible pitch change). If the emulator is too slow the buffer runs dry: the
// output fades out briefly and stays silent until the buffer is filled again (no pitch
// shifting); if it runs ahead, the oldest samples are dropped.

const RING = 1 << 17;            // frames (2.7 s at 48 kHz)
const SRC_RATE = 48000;
const TARGET_MS = 70;            // fill the adaptation aims at (the worker's audio-master pacing uses the same)
const START_MS = 45;             // fill needed to (re)start after an underrun
const MAX_START_MS = 180;        // restart threshold after repeated underruns (emulator too slow)
const MAX_MS = 250;              // above this the backlog is cut back to the target
const MAX_ADJUST = 0.005;        // +-0.5 % rate adaptation (only while the worker does not pace by audio)
const REPORT_QUANTA = 4;         // fill report to the worker every 4 render quanta (~10 ms)
const FADE = 240;                // frames for fade in / out (5 ms)

class Ps2Audio extends AudioWorkletProcessor {
  constructor() {
    super();
    this.l = new Float32Array(RING);
    this.r = new Float32Array(RING);
    this.w = 0;                   // write index (frames, monotonic)
    this.pos = 0;                 // read position (frames, fractional, monotonic)
    this.playing = false;
    this.gain = 0;                // fade envelope 0..1
    this.lastL = 0;
    this.lastR = 0;
    this.avgFill = 0;
    this.ratio = 1;
    this.underruns = 0;
    this.dropped = 0;
    this.received = 0;
    this.blocks = 0;
    this.statsAt = 0;
    this.quanta = 0;
    this.minFill = Infinity;       // lowest fill since the last stats report
    this.quiet = 0;                // seconds of undisturbed playback since the last underrun
    this.paced = false;            // the worker produces frames by our fill reports
    this.step = SRC_RATE / sampleRate; // source frames per output frame
    this.target = (TARGET_MS / 1000) * SRC_RATE;
    this.startFill = (START_MS / 1000) * SRC_RATE;
    this.maxFill = (MAX_MS / 1000) * SRC_RATE;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'port') {
        this.src = m.port;
        this.src.onmessage = (ev) => this.onPcm(ev.data);
      } else if (m.type === 'paced') {
        this.paced = !!m.on;
      } else if (m.type === 'reset') {
        // Machine paused / reset: drop the buffer silently (not an underrun).
        this.pos = this.w;
        this.playing = false;
        this.startFill = (START_MS / 1000) * SRC_RATE;
        this.quiet = 0;
      }
    };
  }

  fill() {
    return this.w - this.pos;
  }

  onPcm(m) {
    if (m.type !== 'pcm') return;
    const s = new Int16Array(m.data);
    const n = s.length >> 1;
    for (let i = 0; i < n; i++) {
      const k = (this.w + i) & (RING - 1);
      this.l[k] = s[2 * i] / 32768;
      this.r[k] = s[2 * i + 1] / 32768;
    }
    this.w += n;
    this.received += n;
    this.blocks++;
    const now = currentTime;
    if (this.lastBlock) this.maxGap = Math.max(this.maxGap || 0, now - this.lastBlock);
    this.lastBlock = now;
    if (this.fill() > this.maxFill) {
      // Running ahead (e.g. after a stall of the audio thread): drop the oldest frames.
      const cut = Math.floor(this.fill() - this.target);
      this.pos += cut;
      this.dropped += cut;
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const L = out[0];
    const R = out[1] || out[0];
    const frames = L.length;
    let fill = this.fill();
    if (this.playing && fill < this.minFill) this.minFill = fill;
    if (!this.playing && fill >= this.startFill) {
      this.playing = true;
      this.avgFill = fill;
    }
    if (this.src && ++this.quanta >= REPORT_QUANTA) {
      this.quanta = 0;
      this.src.postMessage({ type: 'fill', fill, playing: this.playing, start: this.startFill });
    }
    // While the worker paces by the reported fill the buffer needs no rate correction.
    const paced = this.paced;
    if (this.playing && !paced) {
      this.avgFill += (fill - this.avgFill) * 0.01;
      const err = (this.avgFill - this.target) / this.target;
      this.ratio = 1 + Math.max(-MAX_ADJUST, Math.min(MAX_ADJUST, err * 0.01));
    }
    if (paced) this.ratio = 1;
    const step = this.step * this.ratio;
    for (let i = 0; i < frames; i++) {
      let l = 0, r = 0;
      if (this.playing && this.fill() >= 2) {
        const p = Math.floor(this.pos);
        const f = this.pos - p;
        const a = p & (RING - 1), b = (p + 1) & (RING - 1);
        l = this.l[a] + (this.l[b] - this.l[a]) * f;
        r = this.r[a] + (this.r[b] - this.r[a]) * f;
        this.pos += step;
        if (this.gain < 1) this.gain = Math.min(1, this.gain + 1 / FADE);
        this.lastL = l;
        this.lastR = r;
      } else {
        if (this.playing) {
          // Buffer ran dry: fade out from the last value, wait for a refill.
          this.playing = false;
          this.underruns++;
          // Graceful degradation when the emulator is too slow: wait for a bigger cushion
          // before restarting so the gaps get longer but rarer instead of a constant crackle.
          this.startFill = Math.min((MAX_START_MS / 1000) * SRC_RATE, this.startFill * 1.6);
          this.quiet = 0;
        }
        this.gain = Math.max(0, this.gain - 1 / FADE);
        l = this.lastL;
        r = this.lastR;
      }
      L[i] = l * this.gain;
      R[i] = r * this.gain;
    }
    if (this.playing && this.startFill > (START_MS / 1000) * SRC_RATE) {
      // Slowly relax the restart threshold again after a stretch without underruns.
      this.quiet += frames / sampleRate;
      if (this.quiet > 10) {
        this.quiet = 0;
        this.startFill = Math.max((START_MS / 1000) * SRC_RATE, this.startFill / 1.6);
      }
    }
    if (currentTime - this.statsAt > 0.25) {
      this.statsAt = currentTime;
      this.port.postMessage({
        type: 'stats',
        fillMs: (this.fill() / SRC_RATE) * 1000,
        minFillMs: Number.isFinite(this.minFill) ? (this.minFill / SRC_RATE) * 1000 : null,
        underruns: this.underruns,
        dropped: this.dropped,
        received: this.received,
        blocks: this.blocks,
        maxGapMs: (this.maxGap || 0) * 1000, // longest pause between two blocks since the last report
        ratio: this.ratio,
        startMs: (this.startFill / SRC_RATE) * 1000,
        playing: this.playing,
      });
      this.maxGap = 0;
      this.minFill = Infinity;
    }
    return true;
  }
}

registerProcessor('ps2-audio', Ps2Audio);
