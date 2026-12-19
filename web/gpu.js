// WebGPU renderer for the GS: executes the command packages recorded by src/gs/gpu.rs.
//
// Package header (24 u32 at ex.ps2_gpu_pkg() / gsr2_pkg()):
//   0/1 ops ptr/len (u32 words, 64 per op), 2/3 prims, 4/5 states, 6/7 tiles, 8/9 index,
//   10/11 upload ptr/len (bytes), 12 flags (1 sync, 2 readback, 4 display), 13/14 readback
//   page range, 15 CLUT slot at the package start (a sync uploads the CLUT there),
//   16 / 17 VRAM / CLUT to upload for a sync (0: the caller's current ones, src below).
// Ops (first word): 1 draw batch, 2 upload chunk, 3 local->local copy, 4 CLUT load, 5 display,
// 6 readback snapshot (local->host transfer start).

import { RASTER_WGSL, XFER_WGSL, DISPLAY_WGSL } from './gpu_shaders.js';

const OP_WORDS = 64;
const OP_BYTES = OP_WORDS * 4;
const VRAM_BYTES = 4 * 1024 * 1024;
const CLUT_SLOTS = 1024;
const PKG_SYNC = 1;
const PKG_READBACK = 2;
const PKG_DISPLAY = 4;

// Creates the renderer. `canvas` (OffscreenCanvas or HTMLCanvasElement) may be null (tests:
// display ops then render into an offscreen texture, see readDisplay). Throws if WebGPU is not
// usable. `onLost(message)` is called once if the device is lost.
export async function createGpuRenderer({ canvas = null, onLost = null } = {}) {
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU wird von diesem Browser nicht unterstützt');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('kein WebGPU-Adapter verfügbar');
  const features = [];
  if (adapter.features.has('timestamp-query')) features.push('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: features });
  let lost = false;
  device.lost.then((info) => {
    lost = true;
    if (onLost && info.reason !== 'destroyed') onLost(info.message || info.reason || 'unbekannt');
  });
  const errors = [];
  device.onuncapturederror = (e) => {
    if (errors.length < 20) errors.push(e.error.message);
    console.error('WebGPU:', e.error.message);
  };

  const S = GPUBufferUsage;
  const mk = (size, usage, label) => device.createBuffer({ size, usage, label });
  const vram = mk(VRAM_BYTES, S.STORAGE | S.COPY_SRC | S.COPY_DST, 'vram');
  const clut = mk(CLUT_SLOTS * 512 * 4, S.STORAGE | S.COPY_SRC | S.COPY_DST, 'clut');
  const scratch = mk(VRAM_BYTES, S.STORAGE, 'scratch');
  // Display weaving: the last two field pictures (2 x 640 x 256 RGBA), see DISPLAY_WGSL.
  const fields = mk(2 * 640 * 256 * 4, S.STORAGE, 'fields');
  // Local->host transfers: VRAM pages as of the transfer start (filled by op 6, read by readPages).
  const rbBuf = mk(VRAM_BYTES, S.COPY_DST | S.COPY_SRC, 'readback');
  // Growable per-package buffers.
  const dyn = {
    params: { usage: S.UNIFORM | S.COPY_DST, buf: null, size: 0 },
    prims: { usage: S.STORAGE | S.COPY_DST, buf: null, size: 0 },
    states: { usage: S.STORAGE | S.COPY_DST, buf: null, size: 0 },
    tiles: { usage: S.STORAGE | S.COPY_DST, buf: null, size: 0 },
    index: { usage: S.STORAGE | S.COPY_DST, buf: null, size: 0 },
    upload: { usage: S.STORAGE | S.COPY_DST, buf: null, size: 0 },
  };
  let bindGroup = null;
  function ensure(name, bytes) {
    const d = dyn[name];
    if (d.buf && d.size >= bytes) return;
    let size = Math.max(4096, d.size);
    while (size < bytes) size *= 2;
    if (d.buf) d.buf.destroy();
    d.buf = mk(size, d.usage, name);
    d.size = size;
    bindGroup = null;
  }
  for (const k of Object.keys(dyn)) ensure(k, 4096);

  const C = GPUShaderStage.COMPUTE;
  const ro = { type: 'read-only-storage' };
  const rw = { type: 'storage' };
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: OP_BYTES } },
      { binding: 1, visibility: C, buffer: rw },
      { binding: 2, visibility: C, buffer: ro },
      { binding: 3, visibility: C, buffer: ro },
      { binding: 4, visibility: C, buffer: ro },
      { binding: 5, visibility: C, buffer: ro },
      { binding: 6, visibility: C, buffer: rw },
      { binding: 7, visibility: C, buffer: ro },
      { binding: 8, visibility: C, buffer: rw },
    ],
  });
  const plLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const rasterMod = device.createShaderModule({ code: RASTER_WGSL, label: 'raster' });
  const xferMod = device.createShaderModule({ code: XFER_WGSL, label: 'xfer' });
  const dispMod = device.createShaderModule({ code: DISPLAY_WGSL, label: 'display' });
  for (const [name, m] of [['raster', rasterMod], ['xfer', xferMod], ['display', dispMod]]) {
    const info = await m.getCompilationInfo();
    const errs = info.messages.filter((x) => x.type === 'error');
    if (errs.length) throw new Error(`Shader ${name}: ${errs.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('; ')}`);
  }
  const cp = (module, entryPoint) => device.createComputePipelineAsync({ layout: plLayout, compute: { module, entryPoint } });
  const [pRaster, pClut, pUpload, pSnap, pCopy] = await Promise.all([
    cp(rasterMod, 'raster'),
    cp(rasterMod, 'clut_load'),
    cp(xferMod, 'upload'),
    cp(xferMod, 'copy_snap'),
    cp(xferMod, 'copy'),
  ]);

  // Display.
  const F = GPUShaderStage.FRAGMENT;
  const dLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: F, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: OP_BYTES } },
      { binding: 1, visibility: F, buffer: ro },
      { binding: 2, visibility: F, buffer: { type: 'storage' } },
    ],
  });
  let ctx = null;
  let format = 'rgba8unorm';
  if (canvas) {
    ctx = canvas.getContext('webgpu');
    if (!ctx) throw new Error('WebGPU-Canvas-Kontext nicht verfügbar');
    format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format, alphaMode: 'opaque' });
  }
  const makeDisplayPipeline = (fmt) =>
    device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [dLayout] }),
      vertex: { module: dispMod, entryPoint: 'vs' },
      fragment: { module: dispMod, entryPoint: 'fs', targets: [{ format: fmt }] },
      primitive: { topology: 'triangle-list' },
    });
  const pDisplay = await makeDisplayPipeline(format);
  const pDisplayRgba = format === 'rgba8unorm' ? pDisplay : await makeDisplayPipeline('rgba8unorm');
  let dBindGroup = null;
  let offTex = null; // test target (no canvas)

  // Timestamps (GPU time per package): a begin/end pair per pass, summed. (One pair around
  // the whole package also counts the gaps between passes, which overstated the cost.)
  const hasTs = features.includes('timestamp-query');
  const MAX_TS_PASSES = 64;
  let qs = null, qResolve = null, qRead = null, qBusy = false;
  if (hasTs) {
    qs = device.createQuerySet({ type: 'timestamp', count: MAX_TS_PASSES * 2 });
    qResolve = mk(MAX_TS_PASSES * 16, S.QUERY_RESOLVE | S.COPY_SRC, 'tsResolve');
    qRead = mk(MAX_TS_PASSES * 16, S.MAP_READ | S.COPY_DST, 'tsRead');
  }

  const stats = { gpuMs: null, gpuMsAvg: null, submits: 0, dispatches: 0, batches: 0, lastCpuMs: 0, cpuMsAvg: null, width: 0, height: 0 };
  let inflight = 0;

  function bg() {
    if (!bindGroup) {
      const e = (binding, buffer, size) => ({ binding, resource: size ? { buffer, size } : { buffer } });
      bindGroup = device.createBindGroup({
        layout,
        entries: [
          e(0, dyn.params.buf, OP_BYTES), e(1, vram), e(2, dyn.prims.buf), e(3, dyn.states.buf), e(4, dyn.tiles.buf),
          e(5, dyn.index.buf), e(6, clut), e(7, dyn.upload.buf), e(8, scratch),
        ],
      });
      dBindGroup = device.createBindGroup({ layout: dLayout, entries: [e(0, dyn.params.buf, OP_BYTES), e(1, vram), e(2, fields)] });
    }
    return bindGroup;
  }

  // Copies `bytes` bytes at wasm address `ptr` into buffer `name` (padded to 4 bytes).
  function put(mem, name, ptr, bytes) {
    if (!bytes) return;
    const padded = (bytes + 3) & ~3;
    ensure(name, padded);
    device.queue.writeBuffer(dyn[name].buf, 0, mem.buffer, ptr, padded);
  }

  // Executes one package. `mem` is the wasm memory, `pkg` the header address, `src` gives the
  // CPU-side VRAM / CLUT for a sync: {vramPtr, clutPtr}. Returns the package flags.
  function submit(mem, pkg, src) {
    const t0 = performance.now();
    const h = new Uint32Array(mem.buffer, pkg, 24).slice();
    const flags = h[12];
    if (flags & PKG_SYNC) {
      device.queue.writeBuffer(vram, 0, mem.buffer, h[16] || src.vramPtr, VRAM_BYTES);
      const c16 = new Uint16Array(mem.buffer, h[17] || src.clutPtr, 512);
      const c32 = new Uint32Array(512);
      for (let i = 0; i < 512; i++) c32[i] = c16[i];
      device.queue.writeBuffer(clut, h[15] * 2048, c32);
    }
    const nOps = h[1] / OP_WORDS;
    if (nOps === 0) {
      stats.lastCpuMs = performance.now() - t0;
      return flags;
    }
    put(mem, 'params', h[0], h[1] * 4);
    put(mem, 'prims', h[2], h[3] * 4);
    put(mem, 'states', h[4], h[5] * 4);
    put(mem, 'tiles', h[6], h[7] * 4);
    put(mem, 'index', h[8], h[9] * 4);
    put(mem, 'upload', h[10], h[11]);
    const group = bg();
    const ops = new Uint32Array(mem.buffer, h[0], h[1]);
    let lastDisplay = -1;
    for (let i = 0; i < nOps; i++) if (ops[i * OP_WORDS] === 5) lastDisplay = i;

    const enc = device.createCommandEncoder();
    let pass = null;
    let dispatches = 0;
    const timed = hasTs && !qBusy;
    let passNo = 0;
    const tsw = () => {
      const k = passNo++;
      if (!timed || k >= MAX_TS_PASSES) return undefined;
      return { querySet: qs, beginningOfPassWriteIndex: k * 2, endOfPassWriteIndex: k * 2 + 1 };
    };
    const beginCompute = () => {
      pass = enc.beginComputePass({ timestampWrites: tsw() });
      pass.setBindGroup(0, group, [0]);
    };
    for (let i = 0; i < nOps; i++) {
      const o = i * OP_WORDS;
      const op = ops[o];
      if (op === 6) {
        // Local->host transfer: keep the pages as they are at this point of the stream.
        if (pass) { pass.end(); pass = null; }
        enc.copyBufferToBuffer(vram, ops[o + 1], rbBuf, ops[o + 1], ops[o + 2]);
        continue;
      }
      if (op === 5) {
        if (i !== lastDisplay) continue;
        if (pass) { pass.end(); pass = null; }
        const w = ops[o + 1], hh = ops[o + 2];
        let view;
        if (ctx) {
          if (canvas.width !== w || canvas.height !== hh) { canvas.width = w; canvas.height = hh; }
          view = ctx.getCurrentTexture().createView();
        } else {
          if (!offTex || offTex.width !== w || offTex.height !== hh) {
            if (offTex) offTex.destroy();
            offTex = device.createTexture({ size: [w, hh], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
          }
          view = offTex.createView();
        }
        stats.width = w;
        stats.height = hh;
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
          timestampWrites: tsw(),
        });
        rp.setPipeline(ctx ? pDisplay : pDisplayRgba);
        rp.setBindGroup(0, dBindGroup, [i * OP_BYTES]);
        rp.draw(3);
        rp.end();
        continue;
      }
      if (!pass) beginCompute();
      pass.setBindGroup(0, group, [i * OP_BYTES]);
      switch (op) {
        case 1:
          pass.setPipeline(pRaster);
          pass.dispatchWorkgroups(ops[o + 2]);
          stats.batches++;
          break;
        case 2:
          pass.setPipeline(pUpload);
          pass.dispatchWorkgroups(Math.ceil(ops[o + 8] / 256));
          break;
        case 3:
          if (ops[o + 13]) {
            pass.setPipeline(pSnap);
            pass.dispatchWorkgroups(Math.ceil((ops[o + 15] - ops[o + 14]) / 256));
            dispatches++;
          }
          pass.setPipeline(pCopy);
          pass.dispatchWorkgroups(Math.ceil((ops[o + 11] * ops[o + 12]) / 256));
          break;
        case 4:
          pass.setPipeline(pClut);
          pass.dispatchWorkgroups(2);
          break;
        default:
          throw new Error(`unbekannter GPU-Befehl ${op}`);
      }
      dispatches++;
    }
    if (pass) pass.end();
    const nq = Math.min(passNo, MAX_TS_PASSES) * 2;
    if (timed && nq) {
      enc.resolveQuerySet(qs, 0, nq, qResolve, 0);
      enc.copyBufferToBuffer(qResolve, 0, qRead, 0, nq * 8);
    }
    device.queue.submit([enc.finish()]);
    stats.submits++;
    stats.dispatches += dispatches;
    inflight++;
    device.queue.onSubmittedWorkDone().then(() => { inflight--; });
    if (timed && nq) {
      qBusy = true;
      qRead.mapAsync(GPUMapMode.READ, 0, nq * 8).then(() => {
        const t = new BigInt64Array(qRead.getMappedRange(0, nq * 8));
        let ms = 0;
        for (let k = 0; k < nq; k += 2) ms += Number(t[k + 1] - t[k]) / 1e6;
        qRead.unmap();
        qBusy = false;
        if (ms >= 0 && ms < 1000) {
          stats.gpuMs = ms;
          stats.gpuMsAvg = stats.gpuMsAvg === null ? ms : stats.gpuMsAvg * 0.9 + ms * 0.1;
        }
      }, () => { qBusy = false; });
    }
    stats.lastCpuMs = performance.now() - t0;
    stats.cpuMsAvg = stats.cpuMsAvg === null ? stats.lastCpuMs : stats.cpuMsAvg * 0.9 + stats.lastCpuMs * 0.1;
    return flags;
  }

  // Test/profiling: executes a package with every op in its own pass and timestamps around it.
  // Resolves to [{op, ms, n}] (n: workgroups). Display ops are skipped.
  let pq = null, pqRes = null, pqRead = null;
  async function profile(mem, pkg, src, reps = 1) {
    if (!hasTs) return null;
    const h = new Uint32Array(mem.buffer, pkg, 24).slice();
    if (h[12] & PKG_SYNC) submit(mem, pkg, src); // sync + run normally (rare)
    const nOps = h[1] / OP_WORDS;
    if (!pq || pq.count < nOps * 2) {
      if (pq) { pq.destroy(); pqRes.destroy(); pqRead.destroy(); }
      const n = Math.max(64, nOps * 2);
      pq = device.createQuerySet({ type: 'timestamp', count: n });
      pqRes = mk(n * 8, S.QUERY_RESOLVE | S.COPY_SRC, 'pqRes');
      pqRead = mk(n * 8, S.MAP_READ | S.COPY_DST, 'pqRead');
    }
    put(mem, 'params', h[0], h[1] * 4);
    put(mem, 'prims', h[2], h[3] * 4);
    put(mem, 'states', h[4], h[5] * 4);
    put(mem, 'tiles', h[6], h[7] * 4);
    put(mem, 'index', h[8], h[9] * 4);
    put(mem, 'upload', h[10], h[11]);
    const group = bg();
    const ops = new Uint32Array(mem.buffer, h[0], h[1]).slice();
    const enc = device.createCommandEncoder();
    const out = [];
    for (let i = 0; i < nOps; i++) {
      const o = i * OP_WORDS;
      const op = ops[o];
      if (op === 5) continue;
      if (op === 6) { enc.copyBufferToBuffer(vram, ops[o + 1], rbBuf, ops[o + 1], ops[o + 2]); continue; }
      const pass = enc.beginComputePass({ timestampWrites: { querySet: pq, beginningOfPassWriteIndex: out.length * 2, endOfPassWriteIndex: out.length * 2 + 1 } });
      pass.setBindGroup(0, group, [i * OP_BYTES]);
      let n = 0;
      if (op === 1) { pass.setPipeline(pRaster); n = ops[o + 2]; }
      else if (op === 2) { pass.setPipeline(pUpload); n = Math.ceil(ops[o + 8] / 256); }
      else if (op === 3) {
        if (ops[o + 13]) { pass.setPipeline(pSnap); pass.dispatchWorkgroups(Math.ceil((ops[o + 15] - ops[o + 14]) / 256)); }
        pass.setPipeline(pCopy); n = Math.ceil((ops[o + 11] * ops[o + 12]) / 256);
      } else if (op === 4) { pass.setPipeline(pClut); n = 2; }
      for (let r = 0; r < reps; r++) if (n) pass.dispatchWorkgroups(n);
      pass.end();
      out.push({ op, n, ms: 0 });
    }
    if (!out.length) return out;
    enc.resolveQuerySet(pq, 0, out.length * 2, pqRes, 0);
    enc.copyBufferToBuffer(pqRes, 0, pqRead, 0, out.length * 16);
    device.queue.submit([enc.finish()]);
    await pqRead.mapAsync(GPUMapMode.READ, 0, out.length * 16);
    const t = new BigInt64Array(pqRead.getMappedRange(0, out.length * 16));
    out.forEach((e, k) => { e.ms = Number(t[k * 2 + 1] - t[k * 2]) / 1e6 / reps; });
    pqRead.unmap();
    return out;
  }

  async function readBuffer(buf, offset, size) {
    const rb = mk(size, S.MAP_READ | S.COPY_DST, 'readback');
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, offset, rb, 0, size);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Uint8Array(rb.getMappedRange()).slice();
    rb.unmap();
    rb.destroy();
    return out;
  }

  return {
    device,
    adapterInfo: adapter.info || {},
    stats,
    errors,
    hasTimestamps: hasTs,
    isLost: () => lost,
    busy: () => inflight >= 2,
    idle: () => device.queue.onSubmittedWorkDone(),
    submit,
    profile,
    // Copies pages p0..=p1 (8 KB each) of GPU VRAM to wasm memory at `vramPtr`.
    async readPages(mem, vramPtr, p0, p1) {
      const off = p0 * 8192;
      const size = (p1 - p0 + 1) * 8192;
      // From the snapshot the package took when the transfer started (op 6).
      const data = await readBuffer(rbBuf, off, size);
      new Uint8Array(mem.buffer, vramPtr + off, size).set(data);
    },
    async readVram() {
      return new Uint32Array((await readBuffer(vram, 0, VRAM_BYTES)).buffer);
    },
    async readClut(slot) {
      return new Uint32Array((await readBuffer(clut, slot * 2048, 2048)).buffer);
    },
    // RGBA8 of the last display op (test mode without canvas).
    async readDisplay() {
      if (!offTex) return null;
      const w = offTex.width, h = offTex.height;
      const bpr = Math.ceil((w * 4) / 256) * 256;
      const rb = mk(bpr * h, S.MAP_READ | S.COPY_DST, 'dispRead');
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: offTex }, { buffer: rb, bytesPerRow: bpr }, [w, h]);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(rb.getMappedRange());
      const out = new Uint8Array(w * h * 4);
      for (let y = 0; y < h; y++) out.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
      rb.unmap();
      rb.destroy();
      return { w, h, rgba: out };
    },
    destroy() {
      device.destroy();
    },
  };
}
