//! WebGPU renderer, CPU side: command recording.
//!
//! With `Gs::gpu` set, the GS keeps all register state, GIF decoding, primitive assembly and
//! CSR behaviour, but instead of rasterising into `Gs::vram` it records compact commands that
//! the JavaScript side (web/gpu.js) executes with compute shaders on a GPU storage buffer
//! holding the 4 MB local memory in its native swizzled layout:
//!
//! - draw state records (`STATE_WORDS` words, deduplicated against the previous one),
//! - primitive records (points, sprites, triangles; lines are expanded to points here because
//!   their pixel walk is defined by f64 rounding that the GPU cannot reproduce),
//! - per batch a tile binning (16x16 pixel tiles, primitives in submission order per tile),
//! - ops (`OP_WORDS` words each, used directly as dispatch parameters): draw batch, host->local
//!   upload chunk, local->local copy, CLUT load, display.
//!
//! Ordering. Within a draw batch every tile processes its primitives in order and every pixel
//! (word) belongs to exactly one tile, so primitives that only access their own pixels need no
//! ordering beyond that. A batch is closed (flushed) before a primitive that
//! - samples a texture from a page written earlier in the batch (feedback), or
//! - writes or tests a page that an earlier primitive of the batch sampled (write after read), or
//! - accesses a page through a different buffer mapping (base, width, layout) than an earlier
//!   primitive of the batch (the same memory would belong to other tiles).
//! Non-draw ops are hoisted in front of the open batch (they run before its raster dispatch)
//! when they do not touch its pages; otherwise the batch is flushed first. Hazards are tracked
//! per 8 KB page.

use super::draw::{ceil_div, cl8, exact_fixed, ffloor, floor_div, sprite_us, SpriteSpan, Vertex};
use super::pixel::{DrawCtx, TexKind};
use super::texcache::{block_span, texel_bounds};
use super::vram::*;
use super::Gs;

pub const OP_WORDS: usize = 64;
pub const OP_DRAW: u32 = 1;
pub const OP_UPLOAD: u32 = 2;
pub const OP_COPY: u32 = 3;
pub const OP_CLUT: u32 = 4;
pub const OP_DISPLAY: u32 = 5;
/// Copy VRAM bytes [w1, w1 + w2) to the readback buffer (a local->host transfer starts here).
pub const OP_RBSNAP: u32 = 6;
const PAGE_BYTES: u32 = 8192;

pub const STATE_WORDS: usize = 16;
pub const CLUT_SLOTS: u32 = 1024;
const MAX_CLUT_PER_BATCH: u32 = 1000;
const MAX_BATCH_PRIMS: usize = 65535;
const TILE_SHIFT: u32 = 4;
const TILES_X: usize = 2048 >> TILE_SHIFT;
const PAGES: usize = 512;

pub const KIND_POINT: u32 = 0;
pub const KIND_SPRITE: u32 = 1;
pub const KIND_TRI: u32 = 2;
/// Triangle record: [kind | state << 2, xs | ys << 16, xe | ye << 16, x0, y0 (vertex 0 in 1/16
/// pixels), RGBA (flat colour), attribute mask], then per attribute in the mask (RGBA: 4, ST: 2)
/// three binary64 values (2 words each, low first): value at vertex 0, gradients per 1/16 pixel
/// in x and y (as `draw_triangle`), then one word per row ys..=ye: first | last covered pixel << 16
/// (`ROW_EMPTY`: none). The shader reproduces the software rasteriser's f64 arithmetic exactly.
pub const TRI_HEAD: usize = 7;
pub const TRI_RGBA: u32 = 1;
pub const TRI_FOG: u32 = 2;
pub const TRI_ST: u32 = 4;
pub const TRI_Q: u32 = 8;
pub const TRI_Z: u32 = 16;
pub const ROW_EMPTY: u32 = 0xFFFF;

/// Package header flags (`GpuRec::header`).
pub const PKG_SYNC: u32 = 1;
pub const PKG_READBACK: u32 = 2;
pub const PKG_DISPLAY: u32 = 4;

/// Statistics counters (`GpuRec::stats`).
pub const GST_BATCHES: usize = 0;
pub const GST_PRIMS: usize = 1;
pub const GST_TILE_REFS: usize = 2;
pub const GST_SPLIT_FEEDBACK: usize = 3;
pub const GST_SPLIT_WAR: usize = 4;
pub const GST_SPLIT_MAPPING: usize = 5;
pub const GST_SPLIT_OP: usize = 6;
pub const GST_SELF_FEEDBACK: usize = 7;
pub const GST_OPS: usize = 8;
pub const GST_UPLOAD_BYTES: usize = 9;
pub const GST_STATES: usize = 10;
pub const GST_READBACKS: usize = 11;
pub const GST_COUNT: usize = 12;

/// Swizzle layout ids shared with the shaders.
pub fn layout_id(psm: u32) -> u32 {
    match psm {
        PSMZ32 | PSMZ24 => 1,
        PSMCT16 => 2,
        PSMCT16S => 3,
        PSMZ16 => 4,
        PSMZ16S => 5,
        PSMT8 => 6,
        PSMT4 => 7,
        _ => 0,
    }
}

type Pages = [u32; PAGES / 32];

#[inline]
fn pages_of(span: Option<(u32, u32)>) -> (u32, u32) {
    match span {
        Some((s, e)) if e > s => (s / 32, ((e - 1) / 32).min(PAGES as u32 - 1)),
        Some(_) => (1, 0),
        None => (0, PAGES as u32 - 1),
    }
}

fn set_range(m: &mut Pages, (a, b): (u32, u32)) {
    for p in a..=b.min(PAGES as u32 - 1) {
        m[(p >> 5) as usize] |= 1 << (p & 31);
    }
}

fn any_in(m: &Pages, (a, b): (u32, u32)) -> bool {
    (a..=b.min(PAGES as u32 - 1)).any(|p| m[(p >> 5) as usize] & (1 << (p & 31)) != 0)
}

fn ranges_overlap(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 <= a.1 && b.0 <= b.1 && a.0 <= b.1 && b.0 <= a.1
}

#[derive(Clone, Copy)]
struct BPrim {
    off: u32,
    t0: (u16, u16),
    t1: (u16, u16),
    /// First entry in `GpuRec::bands` (tile x range per tile row t0.1..=t1.1), or `NO_BANDS`.
    band: u32,
}
const NO_BANDS: u32 = u32::MAX;

/// Pages a primitive accesses: (mapping key, page range) for frame/Z, texture range.
#[derive(Clone, Copy)]
struct Access {
    fb: (u32, (u32, u32)),
    z: Option<(u32, (u32, u32))>,
    tex: Option<(u32, u32)>,
}

/// Upload (host->local transfer) in progress.
#[derive(Clone, Copy, Default)]
struct Upload {
    active: bool,
    psm: u32,
    bp: u32,
    bw: u32,
    sx: u32,
    sy: u32,
    w: u32,
    h: u32,
    /// Pixels already emitted as ops.
    done: u32,
    /// Byte offset (in `GpuRec::upload`) of the first byte not yet emitted.
    byte: u32,
}

#[derive(Clone)]
pub struct GpuRec {
    pub ops: Vec<u32>,
    pub prims: Vec<u32>,
    pub states: Vec<u32>,
    /// Per tile of every batch: (index start, tile id | count << 14).
    pub tiles: Vec<u32>,
    pub index: Vec<u32>,
    pub upload: Vec<u8>,
    pub header: [u32; 24],
    pub stats: [u64; GST_COUNT],
    /// Current CLUT slot (the GPU keeps `CLUT_SLOTS` versions of the 512-entry CLUT buffer).
    pub clut_cur: u32,
    /// CLUT slot current when the package started (the ops recorded since refer to it first).
    clut_start: u32,
    clut_in_batch: u32,
    /// The JS side must upload VRAM and CLUT (the CLUT into the package's start slot, header
    /// word 15) before running the recorded ops (set when recording starts).
    pub need_sync: bool,
    /// VRAM and CLUT as of the sync request (header words 16 / 17; empty: the caller's current
    /// `Gs::vram` / `Gs::clut` are uploaded). The CPU-side copies keep changing while the
    /// package is recorded (uploads and CLUT loads are mirrored there), so a sync requested
    /// before recording must not see those later writes.
    sync_vram: Vec<u32>,
    sync_clut: Vec<u16>,
    /// Pages the CPU wants to read (local->host transfer): the core yields until they were
    /// copied into `Gs::vram`.
    pub readback: Option<(u32, u32)>,
    /// `run_frame` returned early for a readback; the next call continues the same frame.
    pub resume: bool,
    display: bool,
    last_state: [u32; STATE_WORDS],
    last_state_idx: Option<u32>,
    // ---- open batch ----
    bprims: Vec<BPrim>,
    bands: Vec<(u16, u16)>,
    /// Scratch: row spans and tile bands of the triangle being recorded.
    rows: Vec<u32>,
    tband: Vec<(u16, u16)>,
    written: Pages,
    read: Pages,
    mapped: Pages,
    key: Vec<u32>,
    // ---- binning scratch ----
    cnt: Vec<u32>,
    pos: Vec<u32>,
    touched: Vec<u32>,
    up: Upload,
}

impl Default for GpuRec {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuRec {
    pub fn new() -> Self {
        Self {
            ops: Vec::new(),
            prims: Vec::new(),
            states: Vec::new(),
            tiles: Vec::new(),
            index: Vec::new(),
            upload: Vec::new(),
            header: [0; 24],
            stats: [0; GST_COUNT],
            clut_cur: 0,
            clut_start: 0,
            clut_in_batch: 0,
            need_sync: true,
            sync_vram: Vec::new(),
            sync_clut: Vec::new(),
            readback: None,
            resume: false,
            display: false,
            last_state: [0; STATE_WORDS],
            last_state_idx: None,
            bprims: Vec::new(),
            bands: Vec::new(),
            rows: Vec::new(),
            tband: Vec::new(),
            written: [0; PAGES / 32],
            read: [0; PAGES / 32],
            mapped: [0; PAGES / 32],
            key: vec![0; PAGES],
            cnt: vec![0; TILES_X * TILES_X],
            pos: vec![0; TILES_X * TILES_X],
            touched: Vec::new(),
            up: Upload::default(),
        }
    }

    fn push_op(&mut self, op: &[u32]) {
        let at = self.ops.len();
        self.ops.resize(at + OP_WORDS, 0);
        self.ops[at..at + op.len()].copy_from_slice(op);
        self.stats[GST_OPS] += 1;
    }

    /// Close the open batch: bin its primitives into tiles and emit the draw op.
    pub fn flush(&mut self) {
        if self.bprims.is_empty() {
            self.clear_batch();
            return;
        }
        self.stats[GST_BATCHES] += 1;
        let tile_base = (self.tiles.len() / 2) as u32;
        let mut refs = 0u64;
        for b in &self.bprims {
            for ty in b.t0.1..=b.t1.1 {
                let row = ty as usize * TILES_X;
                let (x0, x1) = if b.band == NO_BANDS { (b.t0.0, b.t1.0) } else { self.bands[(b.band + (ty - b.t0.1) as u32) as usize] };
                for tx in x0..=x1 {
                    let t = row + tx as usize;
                    if self.cnt[t] == 0 {
                        self.touched.push(t as u32);
                    }
                    self.cnt[t] += 1;
                }
            }
        }
        let mut start = self.index.len() as u32;
        for &t in &self.touched {
            let n = self.cnt[t as usize];
            self.pos[t as usize] = start;
            self.tiles.push(start);
            self.tiles.push(t | (n << 14));
            start += n;
            refs += n as u64;
        }
        self.index.resize(start as usize, 0);
        for b in &self.bprims {
            for ty in b.t0.1..=b.t1.1 {
                let row = ty as usize * TILES_X;
                let (x0, x1) = if b.band == NO_BANDS { (b.t0.0, b.t1.0) } else { self.bands[(b.band + (ty - b.t0.1) as u32) as usize] };
                for tx in x0..=x1 {
                    let t = row + tx as usize;
                    let p = self.pos[t];
                    self.index[p as usize] = b.off;
                    self.pos[t] = p + 1;
                }
            }
        }
        for &t in &self.touched {
            self.cnt[t as usize] = 0;
        }
        let n = self.touched.len() as u32;
        self.touched.clear();
        self.stats[GST_TILE_REFS] += refs;
        self.push_op(&[OP_DRAW, tile_base, n]);
        self.clear_batch();
    }

    fn clear_batch(&mut self) {
        self.bprims.clear();
        self.bands.clear();
        self.written = [0; PAGES / 32];
        self.read = [0; PAGES / 32];
        self.mapped = [0; PAGES / 32];
        self.clut_in_batch = 0;
    }

    /// Make room for a non-draw op touching `reads` / `writes`: flush the open batch if the op
    /// cannot run before it.
    fn pre_op(&mut self, reads: Option<(u32, u32)>, writes: Option<(u32, u32)>) {
        let conflict = reads.map_or(false, |r| any_in(&self.written, r))
            || writes.map_or(false, |w| any_in(&self.written, w) || any_in(&self.read, w) || any_in(&self.mapped, w));
        if conflict && !self.bprims.is_empty() {
            self.stats[GST_SPLIT_OP] += 1;
            self.flush();
        }
    }

    /// Hazard checks for a primitive with accesses `a`; flushes the batch if needed.
    fn begin_prim(&mut self, a: &Access) {
        if self.bprims.len() >= MAX_BATCH_PRIMS {
            self.flush();
        }
        if self.bprims.is_empty() {
            return;
        }
        let mut split = None;
        if let Some(t) = a.tex {
            if any_in(&self.written, t) {
                split = Some(GST_SPLIT_FEEDBACK);
            }
        }
        let check = |(k, r): (u32, (u32, u32)), split: &mut Option<usize>| {
            if split.is_some() {
                return;
            }
            if any_in(&self.read, r) {
                *split = Some(GST_SPLIT_WAR);
                return;
            }
            for p in r.0..=r.1.min(PAGES as u32 - 1) {
                if self.mapped[(p >> 5) as usize] & (1 << (p & 31)) != 0 && self.key[p as usize] != k {
                    *split = Some(GST_SPLIT_MAPPING);
                    return;
                }
            }
        };
        check(a.fb, &mut split);
        if let Some(z) = a.z {
            check(z, &mut split);
        }
        if let Some(s) = split {
            self.stats[s] += 1;
            self.flush();
        }
    }

    fn end_prim(&mut self, a: &Access) {
        let (k, r) = a.fb;
        set_range(&mut self.written, r);
        set_range(&mut self.mapped, r);
        for p in r.0..=r.1.min(PAGES as u32 - 1) {
            self.key[p as usize] = k;
        }
        if let Some((k, r)) = a.z {
            set_range(&mut self.written, r);
            set_range(&mut self.mapped, r);
            for p in r.0..=r.1.min(PAGES as u32 - 1) {
                self.key[p as usize] = k;
            }
        }
        if let Some(t) = a.tex {
            set_range(&mut self.read, t);
            let own = ranges_overlap(t, a.fb.1) || a.z.map_or(false, |z| ranges_overlap(t, z.1));
            if own {
            }
        }
    }

    fn state_index(&mut self, s: &[u32; STATE_WORDS]) -> u32 {
        if let Some(i) = self.last_state_idx {
            if self.last_state == *s {
                return i;
            }
        }
        let i = (self.states.len() / STATE_WORDS) as u32;
        self.states.extend_from_slice(s);
        self.last_state = *s;
        self.last_state_idx = Some(i);
        self.stats[GST_STATES] += 1;
        i
    }

    /// Append a primitive record (`rec[0]` must hold the kind; the state index is merged in).
    fn push_prim(&mut self, state: u32, rec: &[u32], bbox: (i32, i32, i32, i32)) {
        self.push_prim_at(state, rec, bbox, NO_BANDS);
    }

    /// `push_prim` with the per tile row x ranges in `tband`.
    fn push_prim_banded(&mut self, state: u32, rec: &[u32], bbox: (i32, i32, i32, i32)) {
        let band = self.bands.len() as u32;
        self.bands.extend_from_slice(&self.tband);
        self.push_prim_at(state, rec, bbox, band);
    }

    fn push_prim_at(&mut self, state: u32, rec: &[u32], bbox: (i32, i32, i32, i32), band: u32) {
        let off = self.prims.len() as u32;
        self.prims.extend_from_slice(rec);
        self.prims[off as usize] |= state << 2;
        self.bprims.push(BPrim {
            off,
            t0: ((bbox.0 >> TILE_SHIFT) as u16, (bbox.1 >> TILE_SHIFT) as u16),
            t1: ((bbox.2 >> TILE_SHIFT) as u16, (bbox.3 >> TILE_SHIFT) as u16),
            band,
        });
        self.stats[GST_PRIMS] += 1;
    }

    // ---- uploads ----

    /// GS reset: abort the transfer in progress.
    pub fn reset_upload(&mut self) {
        self.sync_upload();
        self.up.active = false;
    }

    fn upload_bpp(&self) -> u32 {
        bits_per_pixel(self.up.psm)
    }

    /// Emit the pixels of the transfer in progress received so far as an upload op.
    fn sync_upload(&mut self) {
        let u = self.up;
        if !u.active {
            return;
        }
        let bpp = self.upload_bpp();
        let avail_bytes = self.upload.len() as u32 - u.byte;
        let total = u.w * u.h;
        let n = ((avail_bytes * 8) / bpp).min(total - u.done);
        if n == 0 {
            return;
        }
        let y0 = u.done / u.w;
        let y1 = (u.done + n - 1) / u.w;
        let swz = swizzle(u.psm);
        let wr = if y1 - y0 >= 1 { (u.sx + u.w - 1).min(2047) } else { (u.sx + (u.done + n - 1) % u.w).min(2047) };
        let pages = if u.sx + u.w > 2048 || u.sy + y1 > 2047 {
            (0, PAGES as u32 - 1)
        } else {
            pages_of(block_span(swz, u.bp, u.bw, wr, u.sy + y0, u.sy + y1))
        };
        self.pre_op(None, Some(pages));
        self.push_op(&[OP_UPLOAD, u.psm, u.bp, u.bw, u.sx, u.sy, u.w, u.done, n, u.byte, layout_id(u.psm), bpp]);
        self.stats[GST_UPLOAD_BYTES] += (n as u64 * bpp as u64) / 8;
        self.up.done += n;
        self.up.byte += (n * bpp) / 8;
        if self.up.done >= total {
            self.up.active = false;
        }
    }

    /// Package header for the JS side (pointers are wasm32 addresses).
    pub fn package(&mut self) -> *const u32 {
        let mut flags = 0;
        if self.need_sync {
            flags |= PKG_SYNC;
        }
        if self.readback.is_some() {
            flags |= PKG_READBACK;
        }
        if self.display {
            flags |= PKG_DISPLAY;
        }
        let (rb0, rb1) = self.readback.unwrap_or((0, 0));
        self.header = [
            self.ops.as_ptr() as u32,
            self.ops.len() as u32,
            self.prims.as_ptr() as u32,
            self.prims.len() as u32,
            self.states.as_ptr() as u32,
            self.states.len() as u32,
            self.tiles.as_ptr() as u32,
            self.tiles.len() as u32,
            self.index.as_ptr() as u32,
            self.index.len() as u32,
            self.upload.as_ptr() as u32,
            self.upload.len() as u32,
            flags,
            rb0,
            rb1,
            // A sync uploads the CLUT as of the package start: into the slot the first ops use
            // (CLUT loads recorded in this package advance `clut_cur` past it).
            self.clut_start,
            if self.need_sync { self.sync_vram.as_ptr() as u32 * !self.sync_vram.is_empty() as u32 } else { 0 },
            if self.need_sync { self.sync_clut.as_ptr() as u32 * !self.sync_clut.is_empty() as u32 } else { 0 },
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        self.header.as_ptr()
    }

    /// The JS side consumed the package: drop everything recorded so far (the open batch must
    /// have been flushed). Bytes of an upload still in progress are kept.
    pub fn consumed(&mut self) {
        debug_assert!(self.bprims.is_empty());
        self.ops.clear();
        self.prims.clear();
        self.states.clear();
        self.tiles.clear();
        self.index.clear();
        self.last_state_idx = None;
        self.display = false;
        self.need_sync = false;
        self.sync_vram = Vec::new();
        self.sync_clut = Vec::new();
        self.clut_start = self.clut_cur;
        let keep = if self.up.active { self.up.byte as usize } else { self.upload.len() };
        self.upload.drain(..keep);
        self.up.byte = 0;
    }
}


#[inline]
fn pack_rgba(c: [i32; 4]) -> u32 {
    (c[0] as u32 & 0xFF) | ((c[1] as u32 & 0xFF) << 8) | ((c[2] as u32 & 0xFF) << 16) | ((c[3] as u32 & 0xFF) << 24)
}

/// Texel range (inclusive) `wrap` produces for coordinates lo..=hi along one axis; `None` if
/// it is not a simple range (then the whole texture is assumed).
fn wrap_span(lo: i64, hi: i64, mode: u32, size: i32, min: i32, max: i32) -> Option<(i32, i32)> {
    if lo < -0x10000 || hi > 0x10000 {
        return None;
    }
    let (lo, hi) = (lo as i32, hi as i32);
    match mode {
        0 => (lo >= 0 && hi < size).then_some((lo, hi)),
        1 => Some((lo.clamp(0, size - 1), hi.clamp(0, size - 1))),
        2 => Some((lo.max(min).min(max), hi.max(min).min(max))),
        _ => None,
    }
}

impl Gs {
    /// Start recording GPU commands instead of rasterising (or stop: back to software).
    pub fn set_gpu(&mut self, on: bool) {
        if on {
            if self.gpu.is_none() {
                self.gpu = Some(Box::new(GpuRec::new()));
                self.gpu_request_sync();
            }
        } else if self.gpu.take().is_some() {
            // A local->host transfer still waiting for GPU pages takes them from `vram`.
            self.download_ready();
            // VRAM / CLUT were read back by the caller: every cached decode is stale.
            self.texcache = super::texcache::TexCache::default();
            self.pal_valid = false;
        }
    }

    /// The next package starts with an upload of the current VRAM and CLUT (copied now).
    pub fn gpu_request_sync(&mut self) {
        if let Some(g) = &mut self.gpu {
            g.need_sync = true;
            g.sync_vram.clear();
            g.sync_vram.extend_from_slice(&self.vram);
            g.sync_clut.clear();
            g.sync_clut.extend_from_slice(&self.clut);
        }
    }

    pub fn gpu_mode(&self) -> bool {
        self.gpu.is_some()
    }

    /// The CPU-side CLUT buffer (synchronised with the GPU on renderer switches).
    pub fn clut_words(&mut self) -> &mut [u16; 512] {
        &mut self.clut
    }

    pub fn vram_mut(&mut self) -> &mut [u32] {
        &mut self.vram
    }

    /// True while the core waits for a readback (`run_frame` returns early).
    pub fn wants_yield(&self) -> bool {
        self.gpu.as_ref().map_or(false, |g| g.readback.is_some())
    }

    /// Called by `run_frame` at the start: true if the previous call yielded mid-frame (the
    /// frame continues).
    pub fn take_resume(&mut self) -> bool {
        self.gpu.as_mut().map_or(false, |g| std::mem::take(&mut g.resume))
    }

    /// The requested pages were copied into `vram`.
    pub fn readback_done(&mut self) {
        if let Some(g) = &mut self.gpu {
            if g.readback.take().is_some() {
                g.resume = true;
            }
        }
        self.download_ready();
    }

    // ---------------------------------------------------------------------------------------
    // State records
    // ---------------------------------------------------------------------------------------

    fn gpu_state(&self, c: &DrawCtx) -> [u32; STATE_WORDS] {
        let attr = if self.prmodecont & 1 != 0 { self.prim } else { self.prmode };
        let cx = &self.ctx[((attr >> 9) & 1) as usize];
        let fpsm = ((cx.frame >> 24) & 0x3F) as u32;
        let zpsm = 0x30 | ((cx.zbuf >> 24) & 0xF) as u32;
        let t = &c.tex;
        let tpsm = ((t.tex0 >> 20) & 0x3F) as u32;
        let kind = match t.kind {
            TexKind::C32 | TexKind::Lin => 0,
            TexKind::C24 => 1,
            TexKind::C16 => 2,
            TexKind::I8 => 3,
            TexKind::I4 => 4,
            TexKind::I8H => 5,
            TexKind::I4HL => 6,
            TexKind::I4HH => 7,
        };
        let cpsm = ((t.tex0 >> 51) & 0xF) as u32;
        let csa = ((t.tex0 >> 56) & 0x1F) as u32;
        let ct32pal = (cpsm == PSMCT32 || cpsm == PSMCT24) as u32;
        let b = |v: bool| v as u32;
        let s3 = b(c.zte)
            | (c.ztst << 1)
            | (b(c.zwrite) << 3)
            | (b(c.ate) << 4)
            | (c.atst << 5)
            | (c.afail << 8)
            | (b(c.date) << 10)
            | (b(c.datm) << 11)
            | (b(c.abe) << 12)
            | (c.ba << 13)
            | (c.bb << 15)
            | (c.bc << 17)
            | (c.bd << 19)
            | (b(c.pabe) << 21)
            | (b(c.colclamp) << 22)
            | (b(c.dither) << 23)
            | (b(c.fge) << 24)
            | (b(c.tme) << 25)
            | (b(c.fst) << 26)
            | (b(c.iip) << 27)
            | (b(t.linear) << 28)
            | (b(t.tcc) << 29)
            | (t.tfx << 30);
        let s4 = (c.aref as u32 & 0xFF)
            | ((c.fix as u32 & 0xFF) << 8)
            | (b(c.fba != 0) << 16)
            | (c.scanmsk << 17)
            | (t.wms << 19)
            | (t.wmt << 21)
            | (kind << 23)
            | (b(t.aem) << 27)
            | (c.fmt as u32) << 28
            | (c.zfmt as u32) << 30;
        let tw = t.tws;
        let th = (t.h as u32).trailing_zeros();
        [
            c.fbp | (c.fbw << 14) | (layout_id(fpsm) << 20),
            c.fbmsk,
            c.zbp | (layout_id(zpsm) << 20),
            s3,
            s4,
            (c.fogcol[0] as u32) | ((c.fogcol[1] as u32) << 8) | ((c.fogcol[2] as u32) << 16),
            t.tbp | (t.tbw << 14) | (layout_id(tpsm) << 20) | (tw << 23) | (th << 27),
            (t.minu as u32) | ((t.maxu as u32) << 10),
            (t.minv as u32) | ((t.maxv as u32) << 10),
            t.ta0 | (t.ta1 << 8) | (ct32pal << 16) | (csa << 17),
            if c.tme { self.gpu.as_ref().unwrap().clut_cur } else { 0 },
            (c.sc[0] as u32) | ((c.sc[2] as u32) << 16),
            (c.sc[1] as u32) | ((c.sc[3] as u32) << 16),
            self.dimx as u32,
            (self.dimx >> 32) as u32,
            0,
        ]
    }

    /// Pages a primitive covering pixels `bbox` and sampling texels in the given ranges (1/16
    /// texel units, already including the bilinear taps' offsets) accesses.
    fn gpu_access(&self, c: &DrawCtx, bbox: (i32, i32, i32, i32), uv: Option<(i64, i64, i64, i64)>) -> Access {
        let attr = if self.prmodecont & 1 != 0 { self.prim } else { self.prmode };
        let cx = &self.ctx[((attr >> 9) & 1) as usize];
        let fpsm = ((cx.frame >> 24) & 0x3F) as u32;
        let zpsm = 0x30 | ((cx.zbuf >> 24) & 0xF) as u32;
        let (x1, y0, y1) = (bbox.2 as u32, bbox.1 as u32, bbox.3 as u32);
        let fbk = c.fbp | (c.fbw << 14) | (layout_id(fpsm) << 20);
        let fb = (fbk, pages_of(block_span(c.fb_swz, c.fbp, c.fbw, x1, y0, y1)));
        let zuse = c.zte && (c.ztst >= 2 || c.zwrite);
        let z = zuse.then(|| {
            let k = c.zbp | (c.fbw << 14) | (layout_id(zpsm) << 20);
            (k, pages_of(block_span(c.z_swz, c.zbp, c.fbw, x1, y0, y1)))
        });
        let tex = c.tme.then(|| {
            let t = &c.tex;
            let (bx, by) = texel_bounds(t);
            let full = (0u32, bx, 0u32, by);
            let (_xa, xb, ya, yb) = match uv {
                None => full,
                Some((u0, u1, v0, v1)) => {
                    let (xl, xh, yl, yh) = if t.linear {
                        ((u0 - 8) >> 4, ((u1 - 8) >> 4) + ((u1 - 8) & 15 != 0) as i64, (v0 - 8) >> 4, ((v1 - 8) >> 4) + ((v1 - 8) & 15 != 0) as i64)
                    } else {
                        (u0 >> 4, u1 >> 4, v0 >> 4, v1 >> 4)
                    };
                    match (
                        wrap_span(xl, xh, t.wms, t.w, t.minu, t.maxu),
                        wrap_span(yl, yh, t.wmt, t.h, t.minv, t.maxv),
                    ) {
                        (Some(x), Some(y)) => (x.0.max(0) as u32, x.1.max(0) as u32, y.0.max(0) as u32, y.1.max(0) as u32),
                        _ => full,
                    }
                }
            };

            pages_of(block_span(t.swz, t.tbp, t.tbw, xb.min(2047), ya.min(2047), yb.min(2047)))
        });
        Access { fb, z, tex }
    }

    fn gpu_rec(&mut self) -> &mut GpuRec {
        self.gpu.as_mut().unwrap()
    }

    // ---------------------------------------------------------------------------------------
    // Primitives
    // ---------------------------------------------------------------------------------------

    /// Point record for one pixel with final attribute values (`shade` semantics).
    fn gpu_point_rec(c: &DrawCtx, x: i32, y: i32, at: &[f64; 8], z: f64) -> [u32; 8] {
        let col = [cl8(at[0]), cl8(at[1]), cl8(at[2]), cl8(at[3])];
        let fog = cl8(at[4]);
        let (u, v) = if !c.tme {
            (0, 0)
        } else if c.fst {
            (ffloor(at[5]), ffloor(at[6]))
        } else {
            let iq = 1.0 / at[7];
            (ffloor(at[5] * iq * c.tw16), ffloor(at[6] * iq * c.th16))
        };
        let zi = (z as u32).min(c.zmax);
        [KIND_POINT, (x as u32) | ((y as u32) << 16), (x as u32) | ((y as u32) << 16), zi, pack_rgba(col), fog as u32, u as u32, v as u32]
    }

    fn attrs(v: &Vertex, fst: bool) -> [f64; 8] {
        [
            v.rgba[0] as f64,
            v.rgba[1] as f64,
            v.rgba[2] as f64,
            v.rgba[3] as f64,
            v.f as f64,
            if fst { v.u as f64 } else { v.s as f64 },
            if fst { v.v as f64 } else { v.t as f64 },
            v.q as f64,
        ]
    }

    /// Emit a list of point records (one primitive: shared state and hazard check).
    fn gpu_points(&mut self, c: &DrawCtx, pts: &[[u32; 8]]) {
        if pts.is_empty() {
            return;
        }
        let mut bb = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        let mut uv = (i64::MAX, i64::MIN, i64::MAX, i64::MIN);
        for p in pts {
            let (x, y) = ((p[1] & 0xFFFF) as i32, (p[1] >> 16) as i32);
            bb = (bb.0.min(x), bb.1.min(y), bb.2.max(x), bb.3.max(y));
            let (u, v) = (p[6] as i32 as i64, p[7] as i32 as i64);
            uv = (uv.0.min(u), uv.1.max(u), uv.2.min(v), uv.3.max(v));
        }
        let a = self.gpu_access(c, bb, Some(uv));
        let st = self.gpu_state(c);
        let g = self.gpu_rec();
        g.sync_upload();
        g.begin_prim(&a);
        let s = g.state_index(&st);
        for p in pts {
            let (x, y) = ((p[1] & 0xFFFF) as i32, (p[1] >> 16) as i32);
            g.push_prim(s, p, (x, y, x, y));
        }
        g.end_prim(&a);
    }

    pub(super) fn gpu_point(&mut self, v: Vertex) {
        let _p = crate::sprof::enter(crate::sprof::GS_REC);
        let c = self.setup_draw(v.q);
        let x = (v.x - c.ofx + 8) >> 4;
        let y = (v.y - c.ofy + 8) >> 4;
        if x < c.sc[0] || x > c.sc[2] || y < c.sc[1] || y > c.sc[3] || !c.row_ok(y) {
            return;
        }
        let at = Self::attrs(&v, c.fst);
        let p = Self::gpu_point_rec(&c, x, y, &at, v.z as f64);
        self.gpu_points(&c, &[p]);
    }

    pub(super) fn gpu_line(&mut self, a: Vertex, b: Vertex) {
        let _p = crate::sprof::enter(crate::sprof::GS_REC);
        let c = self.setup_draw(b.q);
        let ax = (a.x - c.ofx + 8) >> 4;
        let ay = (a.y - c.ofy + 8) >> 4;
        let bx = (b.x - c.ofx + 8) >> 4;
        let by = (b.y - c.ofy + 8) >> 4;
        let dx = bx - ax;
        let dy = by - ay;
        let n = dx.abs().max(dy.abs());
        if n == 0 {
            return;
        }
        let mut a0 = Self::attrs(&a, c.fst);
        let a1 = Self::attrs(&b, c.fst);
        if !c.iip {
            a0[..4].copy_from_slice(&a1[..4]);
        }
        let inv = 1.0 / n as f64;
        let (za, zb) = (a.z as f64, b.z as f64);
        let mut at = [0f64; 8];
        let mut pts = Vec::with_capacity(n as usize);
        for i in 0..n {
            let t = i as f64 * inv;
            let x = ax + (dx as f64 * t).round() as i32;
            let y = ay + (dy as f64 * t).round() as i32;
            if x < c.sc[0] || x > c.sc[2] || y < c.sc[1] || y > c.sc[3] || !c.row_ok(y) {
                continue;
            }
            for k in 0..8 {
                at[k] = a0[k] + (a1[k] - a0[k]) * t;
            }
            pts.push(Self::gpu_point_rec(&c, x, y, &at, za + (zb - za) * t));
        }
        self.gpu_points(&c, &pts);
    }

    pub(super) fn gpu_sprite(&mut self, a: Vertex, b: Vertex) {
        let _p = crate::sprof::enter(crate::sprof::GS_REC);
        let c = self.setup_draw(b.q);
        let mut x0 = (a.x - c.ofx) as i64;
        let mut x1 = (b.x - c.ofx) as i64;
        let mut y0 = (a.y - c.ofy) as i64;
        let mut y1 = (b.y - c.ofy) as i64;
        let (mut u0, mut u1, mut v0, mut v1) = if c.fst {
            (a.u as f64, b.u as f64, a.v as f64, b.v as f64)
        } else {
            let iq = 1.0 / b.q as f64;
            (a.s as f64 * iq * c.tw16, b.s as f64 * iq * c.tw16, a.t as f64 * iq * c.th16, b.t as f64 * iq * c.th16)
        };
        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut u0, &mut u1);
        }
        if y0 > y1 {
            std::mem::swap(&mut y0, &mut y1);
            std::mem::swap(&mut v0, &mut v1);
        }
        if x0 == x1 || y0 == y1 {
            return;
        }
        let px0 = ceil_div(x0, 16).max(c.sc[0] as i64);
        let px1 = (ceil_div(x1, 16) - 1).min(c.sc[2] as i64);
        let py0 = ceil_div(y0, 16).max(c.sc[1] as i64);
        let py1 = (ceil_div(y1, 16) - 1).min(c.sc[3] as i64);
        if px0 > px1 || py0 > py1 {
            return;
        }
        let dudx = (u1 - u0) / (x1 - x0) as f64;
        let dvdy = (v1 - v0) / (y1 - y0) as f64;
        let us = u0 + dudx * (px0 * 16 - x0) as f64;
        let du = dudx * 16.0;
        let col = [b.rgba[0] as i32, b.rgba[1] as i32, b.rgba[2] as i32, b.rgba[3] as i32];
        let z = b.z.min(c.zmax);
        let bbox = (px0 as i32, py0 as i32, px1 as i32, py1 as i32);
        let n = (px1 - px0 + 1) as usize;
        let m = (py1 - py0 + 1) as usize;
        let mut rec = Vec::with_capacity(6 + if c.tme { n + m } else { 0 });
        rec.extend_from_slice(&[
            KIND_SPRITE,
            (px0 as u32) | ((py0 as u32) << 16),
            (px1 as u32) | ((py1 as u32) << 16),
            z,
            pack_rgba(col),
            b.f as u32,
        ]);
        let mut uv = None;
        if c.tme {
            let mut s = SpriteSpan {
                px0: px0 as i32,
                px1: px1 as i32,
                py0: py0 as i32,
                py1: py1 as i32,
                y0,
                v0,
                dvdy,
                us,
                du,
                col,
                z,
                fixed: false,
                ufix: (0, 0),
            };
            if let Some(fx) = exact_fixed(us, du, px1 - px0 + 1) {
                s.fixed = true;
                s.ufix = fx;
            }
            let ui = sprite_us(&s, n);
            let (mut ul, mut uh) = (i32::MAX, i32::MIN);
            for &u in &ui {
                ul = ul.min(u);
                uh = uh.max(u);
                rec.push(u as u32);
            }
            let (mut vl, mut vh) = (i32::MAX, i32::MIN);
            for py in py0..=py1 {
                let v = ffloor(v0 + dvdy * (py * 16 - y0) as f64);
                vl = vl.min(v);
                vh = vh.max(v);
                rec.push(v as u32);
            }
            uv = Some((ul as i64, uh as i64, vl as i64, vh as i64));
        }
        let a = self.gpu_access(&c, bbox, uv);
        let st = self.gpu_state(&c);
        let g = self.gpu_rec();
        g.sync_upload();
        g.begin_prim(&a);
        let s = g.state_index(&st);
        g.push_prim(s, &rec, bbox);
        g.end_prim(&a);
    }

    pub(super) fn gpu_triangle(&mut self, vs: [Vertex; 3]) {
        let _p = crate::sprof::enter(crate::sprof::GS_REC);
        let c = self.setup_draw(vs[2].q);
        let mut p = [(0i64, 0i64); 3];
        for i in 0..3 {
            p[i] = ((vs[i].x - c.ofx) as i64, (vs[i].y - c.ofy) as i64);
        }
        let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
        if area == 0 {
            return;
        }
        let mut vv = vs;
        if area < 0 {
            p.swap(1, 2);
            vv.swap(1, 2);
        }
        let miny = p[0].1.min(p[1].1).min(p[2].1);
        let maxy = p[0].1.max(p[1].1).max(p[2].1);
        let ys = ceil_div(miny, 16).max(c.sc[1] as i64);
        let ye = floor_div(maxy, 16).min(c.sc[3] as i64);
        if ys > ye {
            return;
        }
        // Row spans exactly as in `draw_triangle` (edges a->b, top-left fill rule, scissor).
        let mut edges = [(0i64, 0i64, 0i64, 0i64, 0i64); 3];
        for (i, &(ia, ib)) in [(0usize, 1usize), (1, 2), (2, 0)].iter().enumerate() {
            let dx = p[ib].0 - p[ia].0;
            let dy = p[ib].1 - p[ia].1;
            let top_left = dy < 0 || (dy == 0 && dx > 0);
            edges[i] = (p[ia].0, p[ia].1, dx, dy, if top_left { 0 } else { 1 });
        }
        let g = self.gpu.as_mut().unwrap();
        g.rows.clear();
        let (mut r0, mut r1) = (i64::MAX, i64::MIN);
        let (mut xs, mut xe) = (i64::MAX, i64::MIN);
        for py in ys..=ye {
            let py16 = py * 16;
            let mut lo = c.sc[0] as i64;
            let mut hi = c.sc[2] as i64;
            for &(xa, ya, dx, dy, bias) in &edges {
                let cc = dx * (py16 - ya) + dy * xa - bias;
                if dy == 0 {
                    if cc < 0 {
                        hi = lo - 1;
                        break;
                    }
                } else if dy > 0 {
                    hi = hi.min(floor_div(cc, 16 * dy));
                } else {
                    lo = lo.max(ceil_div(-cc, -16 * dy));
                }
            }
            if lo > hi || !c.row_ok(py as i32) {
                g.rows.push(ROW_EMPTY);
                continue;
            }
            r0 = r0.min(py);
            r1 = py;
            xs = xs.min(lo);
            xe = xe.max(hi);
            g.rows.push(lo as u32 | (hi as u32) << 16);
        }
        if r0 > r1 {
            return;
        }
        let mut at = [[0f64; 8]; 3];
        let mut zz = [0f64; 3];
        for i in 0..3 {
            at[i] = Self::attrs(&vv[i], c.fst);
            zz[i] = vv[i].z as f64;
            if !c.iip {
                for k in 0..4 {
                    at[i][k] = vs[2].rgba[k] as f64;
                }
            }
        }
        let e1x = (p[1].0 - p[0].0) as f64;
        let e1y = (p[1].1 - p[0].1) as f64;
        let e2x = (p[2].0 - p[0].0) as f64;
        let e2y = (p[2].1 - p[0].1) as f64;
        let inv = 1.0 / area.abs() as f64;
        // Plane (value at vertex 0, gradients per 1/16 pixel) as in `draw_triangle`.
        let plane = |vals: [f64; 3]| -> [f64; 3] {
            let d1 = vals[1] - vals[0];
            let d2 = vals[2] - vals[0];
            [vals[0], (d1 * e2y - d2 * e1y) * inv, (d2 * e1x - d1 * e2x) * inv]
        };
        let zuse = c.zte && (c.ztst >= 2 || c.zwrite);
        let mut mask = 0u32;
        let mut ks: [usize; 9] = [0; 9];
        let mut n = 0;
        let mut add = |k: &[usize], bit: u32, mask: &mut u32| {
            *mask |= bit;
            for &x in k {
                ks[n] = x;
                n += 1;
            }
        };
        if c.iip {
            add(&[0, 1, 2, 3], TRI_RGBA, &mut mask);
        }
        if c.fge {
            add(&[4], TRI_FOG, &mut mask);
        }
        if c.tme {
            add(&[5, 6], TRI_ST, &mut mask);
            if !c.fst {
                add(&[7], TRI_Q, &mut mask);
            }
        }
        if zuse {
            add(&[8], TRI_Z, &mut mask);
        }
        let mut rec = Vec::with_capacity(TRI_HEAD + n * 6 + (r1 - r0 + 1) as usize);
        rec.extend_from_slice(&[
            KIND_TRI,
            (xs as u32) | ((r0 as u32) << 16),
            (xe as u32) | ((r1 as u32) << 16),
            p[0].0 as i32 as u32,
            p[0].1 as i32 as u32,
            pack_rgba([cl8(at[0][0]), cl8(at[0][1]), cl8(at[0][2]), cl8(at[0][3])]),
            mask,
        ]);
        for &k in &ks[..n] {
            let pl = if k == 8 { plane(zz) } else { plane([at[0][k], at[1][k], at[2][k]]) };
            for v in pl {
                let b = v.to_bits();
                rec.push(b as u32);
                rec.push((b >> 32) as u32);
            }
        }
        rec.extend_from_slice(&g.rows[(r0 - ys) as usize..=(r1 - ys) as usize]);
        // Texel range for the hazard checks.
        let mut uvr = None;
        if c.tme {
            if c.fst {
                let ul = at.iter().map(|a| a[5]).fold(f64::MAX, f64::min).floor() as i64 - 1;
                let uh = at.iter().map(|a| a[5]).fold(f64::MIN, f64::max).floor() as i64 + 1;
                let vl = at.iter().map(|a| a[6]).fold(f64::MAX, f64::min).floor() as i64 - 1;
                let vh = at.iter().map(|a| a[6]).fold(f64::MIN, f64::max).floor() as i64 + 1;
                uvr = Some((ul, uh, vl, vh));
            } else if at.iter().all(|a| a[7] > 0.0 && a[7].is_finite()) {
                // Perspective: s/q stays within the vertices' range when every q > 0.
                let us: Vec<f64> = at.iter().map(|a| a[5] / a[7] * c.tw16).collect();
                let vs2: Vec<f64> = at.iter().map(|a| a[6] / a[7] * c.th16).collect();
                let f = |v: &[f64], mx: bool| {
                    let r = if mx { v.iter().cloned().fold(f64::MIN, f64::max) } else { v.iter().cloned().fold(f64::MAX, f64::min) };
                    r.floor() as i64 + if mx { 16 } else { -16 }
                };
                uvr = Some((f(&us, false), f(&us, true), f(&vs2, false), f(&vs2, true)));
            }
        }
        let bbox = (xs as i32, r0 as i32, xe as i32, r1 as i32);
        // Tile bands: x range of the covered pixels per 16-row band.
        let g = self.gpu.as_mut().unwrap();
        let rows = &rec[TRI_HEAD + n * 6..];
        g.tband.clear();
        let mut ty = r0 >> TILE_SHIFT;
        while ty <= r1 >> TILE_SHIFT {
            let (y0, y1) = ((ty << TILE_SHIFT).max(r0), ((ty << TILE_SHIFT) + 15).min(r1));
            let (mut l, mut h) = (u32::MAX, 0u32);
            for y in y0..=y1 {
                let w = rows[(y - r0) as usize];
                if w != ROW_EMPTY {
                    l = l.min(w & 0xFFFF);
                    h = h.max(w >> 16);
                }
            }
            g.tband.push(if l > h { (1, 0) } else { ((l >> TILE_SHIFT) as u16, (h >> TILE_SHIFT) as u16) });
            ty += 1;
        }
        let a = self.gpu_access(&c, bbox, uvr);
        let st = self.gpu_state(&c);
        let g = self.gpu_rec();
        g.sync_upload();
        g.begin_prim(&a);
        let s = g.state_index(&st);
        g.push_prim_banded(s, &rec, bbox);
        g.end_prim(&a);
    }

    // ---------------------------------------------------------------------------------------
    // Transfers, CLUT, display
    // ---------------------------------------------------------------------------------------

    /// Host->local transfer started (TRXDIR = 0) with the parameters in `self.trx`.
    pub(super) fn gpu_trx_begin(&mut self) {
        let t = self.trx;
        let g = self.gpu_rec();
        g.sync_upload();
        // Bytes of an unfinished previous transfer are dropped.
        let len = g.upload.len() as u32;
        g.up = Upload { active: t.active, psm: t.psm, bp: t.bp, bw: t.bw, sx: t.sx, sy: t.sy, w: t.w, h: t.h, done: 0, byte: len };
    }

    /// Host->local transfer data (whole 64-bit words, never past the end of the transfer).
    pub(super) fn gpu_trx_data(&mut self, data: &[u8]) {
        let _p = crate::sprof::enter(crate::sprof::GS_REC);
        let g = self.gpu.as_mut().unwrap();
        if !g.up.active {
            return;
        }
        g.upload.extend_from_slice(data);
        let bpp = bits_per_pixel(g.up.psm);
        let total = g.up.w * g.up.h;
        let received = g.up.done + ((g.upload.len() as u32 - g.up.byte) * 8) / bpp;
        if received >= total {
            g.sync_upload();
        }
    }

    /// Reference for `gpu_trx_data`: one 64-bit word.
    #[cfg(test)]
    pub(super) fn gpu_trx_write_ref(&mut self, d: u64) {
        let g = self.gpu.as_mut().unwrap();
        if !g.up.active {
            self.trx.active = false;
            return;
        }
        g.upload.extend_from_slice(&d.to_le_bytes());
        let bpp = bits_per_pixel(g.up.psm);
        let total = g.up.w * g.up.h;
        let received = g.up.done + ((g.upload.len() as u32 - g.up.byte) * 8) / bpp;
        if received >= total {
            g.sync_upload();
            self.trx.active = false;
        }
    }

    /// Local->local transfer (TRXDIR = 2).
    pub(super) fn gpu_copy(&mut self) {
        let bb = self.bitbltbuf;
        let pos = self.trxpos;
        let w = (self.trxreg & 0xFFF) as u32;
        let h = ((self.trxreg >> 32) & 0xFFF) as u32;
        if w == 0 || h == 0 {
            return;
        }
        let sbp = (bb & 0x3FFF) as u32;
        let sbw = ((bb >> 16) & 0x3F) as u32;
        let spsm = ((bb >> 24) & 0x3F) as u32;
        let dbp = ((bb >> 32) & 0x3FFF) as u32;
        let dbw = ((bb >> 48) & 0x3F) as u32;
        let dpsm = ((bb >> 56) & 0x3F) as u32;
        let ssx = (pos & 0x7FF) as u32;
        let ssy = ((pos >> 16) & 0x7FF) as u32;
        let dsx = ((pos >> 32) & 0x7FF) as u32;
        let dsy = ((pos >> 48) & 0x7FF) as u32;
        let rng = |psm: u32, bp: u32, bw: u32, x: u32, y: u32| {
            if x + w > 2048 || y + h > 2048 {
                (0, PAGES as u32 - 1)
            } else {
                pages_of(block_span(swizzle(psm), bp, bw, x + w - 1, y, y + h - 1))
            }
        };
        let rs = rng(spsm, sbp, sbw, ssx, ssy);
        let rd = rng(dpsm, dbp, dbw, dsx, dsy);
        let g = self.gpu_rec();
        g.sync_upload();
        g.pre_op(Some(rs), Some(rd));
        let snap = ranges_overlap(rs, rd) as u32;
        g.push_op(&[
            OP_COPY,
            spsm,
            sbp,
            sbw,
            ssx,
            ssy,
            dpsm,
            dbp,
            dbw,
            dsx,
            dsy,
            w,
            h,
            snap,
            rs.0 * 2048,
            (rs.1 + 1) * 2048,
            layout_id(spsm),
            layout_id(dpsm),
        ]);
    }

    /// Local->host transfer (TRXDIR = 1): the pages must be read back before the CPU continues.
    pub(super) fn gpu_readback_request(&mut self) {
        let bb = self.bitbltbuf;
        let pos = self.trxpos;
        let w = (self.trxreg & 0xFFF) as u32;
        let h = ((self.trxreg >> 32) & 0xFFF) as u32;
        let sbp = (bb & 0x3FFF) as u32;
        let sbw = ((bb >> 16) & 0x3F) as u32;
        let spsm = ((bb >> 24) & 0x3F) as u32;
        let ssx = (pos & 0x7FF) as u32;
        let ssy = ((pos >> 16) & 0x7FF) as u32;
        if w == 0 || h == 0 {
            return;
        }
        let r = if ssx + w > 2048 || ssy + h > 2048 {
            (0, PAGES as u32 - 1)
        } else {
            pages_of(block_span(swizzle(spsm), sbp, sbw, ssx + w - 1, ssy, ssy + h - 1))
        };
        let g = self.gpu_rec();
        g.sync_upload();
        g.flush();
        // Copy the pages aside at this point of the command stream: commands recorded later
        // in the same package must not show up in the data.
        g.push_op(&[OP_RBSNAP, r.0 * PAGE_BYTES, (r.1 - r.0 + 1) * PAGE_BYTES]);
        g.readback = Some(r);
        g.stats[GST_READBACKS] += 1;
    }

    /// CLUT load decided by `clut_load`: record it as a GPU op.
    pub(super) fn gpu_clut_load(&mut self, tex0: u64) {
        let psm = ((tex0 >> 20) & 0x3F) as u32;
        let cbp = ((tex0 >> 37) & 0x3FFF) as u32;
        let cpsm = ((tex0 >> 51) & 0xF) as u32;
        let csm = ((tex0 >> 55) & 1) as u32;
        let csa = ((tex0 >> 56) & 0x1F) as u32;
        let eight = matches!(psm, PSMT8 | PSMT8H) as u32;
        let cbw = (self.texclut & 0x3F) as u32;
        let cou = ((self.texclut >> 6) & 0x3F) as u32;
        let cov = ((self.texclut >> 12) & 0x3FF) as u32;
        let ct32 = cpsm == PSMCT32 || cpsm == PSMCT24;
        let n = if eight != 0 { 256 } else { 16 };
        let (fmt, reads) = if csm == 0 {
            let fmt = if ct32 { PSMCT32 } else if cpsm == PSMCT16S { PSMCT16S } else { PSMCT16 };
            let (xm, ym) = if eight != 0 { (15, 15) } else { (7, 1) };
            (fmt, pages_of(block_span(swizzle(fmt), cbp, 1, xm, 0, ym)))
        } else {
            let x1 = cou * 16 + n - 1;
            let r = if x1 > 2047 { (0, PAGES as u32 - 1) } else { pages_of(block_span(swizzle(PSMCT16), cbp, cbw, x1, cov, cov)) };
            (PSMCT16, r)
        };
        let g = self.gpu_rec();
        g.sync_upload();
        if g.clut_in_batch >= MAX_CLUT_PER_BATCH {
            g.flush();
        }
        g.pre_op(Some(reads), None);
        let src = g.clut_cur;
        let dst = (src + 1) % CLUT_SLOTS;
        g.clut_cur = dst;
        g.clut_in_batch += 1;
        g.push_op(&[OP_CLUT, src, dst, ct32 as u32, csm, csa, cbp, eight, cbw, cou, cov, fmt, layout_id(fmt)]);
    }

    /// End of frame: close the batch and record the display op (same geometry and weaving as
    /// `compose_display`). Returns the picture size.
    /// Params: [op, w, h, pmode, smode2, dispfb1 lo, hi, dispfb2 lo, hi, bgcolor, flags (bit 0
    /// weave, bit 1 field parity, bit 2 previous field valid), circuit 1 / 2 line offset].
    pub(super) fn gpu_display(&mut self) -> (u32, u32) {
        let pmode = self.preg[0];
        let (w, h, flags, off) = match self.disp_geom() {
            None => {
                self.weave_key = None;
                (640, 448, 0, [0, 0])
            }
            Some(geo) => {
                let (p, valid) = self.weave_step(&geo);
                let flags = if geo.weave { 1 | (p << 1) | ((valid as u32) << 2) } else { 0 };
                (geo.w, geo.h, flags, geo.off)
            }
        };
        let d1 = self.preg[7];
        let d2 = self.preg[9];
        let smode2 = self.preg[2] as u32;
        let bg = self.preg[14] as u32 & 0xFF_FFFF;
        let g = self.gpu_rec();
        g.sync_upload();
        g.flush();
        g.push_op(&[
            OP_DISPLAY,
            w,
            h,
            pmode as u32,
            smode2,
            d1 as u32,
            (d1 >> 32) as u32,
            d2 as u32,
            (d2 >> 32) as u32,
            bg,
            flags,
            off[0],
            off[1],
        ]);
        g.display = true;
        (w, h)
    }

    /// Close everything recorded so far (before the JS side consumes the package).
    pub fn gpu_flush(&mut self) {
        if let Some(g) = &mut self.gpu {
            g.sync_upload();
            g.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::system::System;

    /// Runs `frames` frames, recording GPU packages (and discarding them, as the JS side does
    /// after submitting) when `gpu` is set. Returns the guest state hash per frame.
    fn run(sys: &mut System, frames: u32, gpu: bool) -> Vec<u64> {
        sys.bus.gs.set_gpu(gpu);
        let mut out = Vec::new();
        for _ in 0..frames {
            sys.run_frame();
            assert!(!sys.bus.gs.wants_yield(), "no readback expected");
            if gpu {
                sys.bus.gs.gpu_flush();
                let g = sys.bus.gs.gpu.as_mut().unwrap();
                g.package();
                g.consumed();
            }
            out.push(sys.state_hash());
        }
        out
    }

    /// A+D packet writing `regs` (address, value).
    fn ad(regs: &[(u8, u64)]) -> Vec<u8> {
        let mut d = Vec::new();
        let tag = regs.len() as u64 | 1 << 15 | 1 << 60;
        d.extend_from_slice(&tag.to_le_bytes());
        d.extend_from_slice(&0xEu64.to_le_bytes());
        for &(r, v) in regs {
            d.extend_from_slice(&v.to_le_bytes());
            d.extend_from_slice(&(r as u64).to_le_bytes());
        }
        d
    }

    /// The package names the CLUT slot that was current when it started: a sync uploads the
    /// CPU-side CLUT there, before the CLUT loads recorded in the package.
    #[test]
    fn sync_clut_slot_is_package_start() {
        use super::super::Gs;
        let mut gs = Gs::new();
        gs.set_gpu(true);
        let tex0 = 0x13u64 << 20 | 1 << 61; // PSMT8, CSM1 CT32 CLUT at 0, CLD = 1
        let g = |gs: &mut Gs| gs.gpu.as_mut().unwrap().package();
        gs.gif_transfer(&ad(&[(0x06, tex0)]));
        gs.gpu_flush();
        g(&mut gs);
        let rec = gs.gpu.as_ref().unwrap();
        assert!(rec.need_sync);
        assert_eq!(rec.clut_cur, 1);
        assert_eq!(rec.header[15], 0);
        gs.gpu.as_mut().unwrap().consumed();
        // Next package: starts at slot 1, a resync must target it.
        gs.gif_transfer(&ad(&[(0x06, tex0), (0x06, tex0)]));
        gs.gpu.as_mut().unwrap().need_sync = true;
        gs.gpu_flush();
        g(&mut gs);
        let rec = gs.gpu.as_ref().unwrap();
        assert_eq!((rec.clut_cur, rec.header[15]), (3, 1));
    }

    /// Triangle records: row spans equal the software rasteriser's coverage.
    #[test]
    fn triangle_rows_match_software() {
        use super::super::Gs;
        // Thin, steep and scissored triangles; flat and Gouraud.
        let tris: [[(u32, u32); 3]; 4] = [
            [(0x100, 0x100), (0x1F37, 0x2A1), (0x523, 0x1C40)],
            [(0x1000, 0x100), (0x1011, 0x1F00), (0x1005, 0x35)],
            [(0x10, 0x10), (0x7FF0, 0x18), (0x30, 0x7FF0)],
            [(0x388, 0x388), (0x3C8, 0x388), (0x388, 0x3C8)],
        ];
        for (n, t) in tris.iter().enumerate() {
            let mut regs = vec![
                (0x4Cu8, 0x0A_0000u64),                       // FRAME_1: FBP 0, FBW 640, CT32
                (0x40, (0x1FFu64 << 16) | (0x1FF << 48) | 3),  // SCISSOR_1 3..511
                (0x18, 0),                                     // XYOFFSET_1
                (0x00, 3 | 1 << 3),                            // PRIM: triangle, Gouraud
            ];
            for (i, &(x, y)) in t.iter().enumerate() {
                regs.push((0x01, 0x80 | (i as u64 * 60) << 8 | 0x80 << 24)); // RGBAQ
                regs.push((0x05, x as u64 | (y as u64) << 16));              // XYZ2
            }
            let pkt = ad(&regs);
            let mut sw = Gs::new();
            sw.gif_transfer(&pkt);
            let mut gs = Gs::new();
            gs.set_gpu(true);
            gs.gif_transfer(&pkt);
            gs.gpu_flush();
            let g = gs.gpu.as_ref().unwrap();
            // Coverage of the software result (the frame was black, every colour has R = 0x80).
            let covered = |x: u32, y: u32| crate::gs::vram::read_pixel(&sw.vram, 0, 0, 10, x, y) != 0;
            assert!(!g.prims.is_empty(), "triangle {n} recorded");
            let (ys, ye) = (g.prims[1] >> 16, g.prims[2] >> 16);
            let mask = g.prims[6];
            let na = [4 * (mask & 1), (mask >> 1) & 1, 2 * ((mask >> 2) & 1), (mask >> 3) & 1, (mask >> 4) & 1].iter().sum::<u32>();
            let rows = &g.prims[super::TRI_HEAD + na as usize * 6..];
            for y in 0..512u32 {
                for x in 0..640u32 {
                    let inside = y >= ys && y <= ye && {
                        let w = rows[(y - ys) as usize];
                        w != super::ROW_EMPTY && x >= (w & 0xFFFF) && x <= w >> 16
                    };

                    assert_eq!(inside, covered(x, y), "triangle {n}: pixel {x},{y}");
                }
            }
        }
    }

    /// The guest must not be able to tell which renderer is active.
    #[test]
    fn state_independent_of_renderer_demo() {
        let elf = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/web/demo.elf")).expect("web/demo.elf");
        let mut a = System::new();
        a.load_elf(&elf).unwrap();
        let mut b = System::new();
        b.load_elf(&elf).unwrap();
        assert_eq!(run(&mut a, 60, false), run(&mut b, 60, true));
    }

    /// Same for the BIOS (skipped without a local BIOS image; slow).
    #[test]
    #[ignore]
    fn state_independent_of_renderer_bios() {
        let Ok(data) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/scph77004-eu.bin")) else {
            return;
        };
        let mut a = System::new();
        a.boot_bios(&data);
        let mut b = System::new();
        b.boot_bios(&data);
        assert_eq!(run(&mut a, 800, false), run(&mut b, 800, true));
    }

    /// Independent reference for local->host data: pixels in row order, little-endian, at the
    /// transfer's bit depth.
    fn reference(vram: &[u32], src: [u32; 7]) -> Vec<u8> {
        use crate::gs::vram::{bits_per_pixel, read_pixel};
        let [psm, bp, bw, x0, y0, w, h] = src;
        let bpp = bits_per_pixel(psm);
        let mut out = Vec::new();
        let mut nib: Option<u8> = None;
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let v = read_pixel(vram, psm, bp, bw, x, y);
                match bpp {
                    32 => out.extend_from_slice(&v.to_le_bytes()),
                    24 => out.extend_from_slice(&v.to_le_bytes()[..3]),
                    16 => out.extend_from_slice(&(v as u16).to_le_bytes()),
                    8 => out.push(v as u8),
                    _ => match nib.take() {
                        None => nib = Some(v as u8 & 15),
                        Some(lo) => out.push(lo | ((v as u8 & 15) << 4)),
                    },
                }
            }
        }
        if let Some(lo) = nib {
            out.push(lo);
        }
        out.resize(out.len().div_ceil(16) * 16, 0);
        out
    }

    fn tty_line(sys: &System) -> Option<String> {
        let t = String::from_utf8_lossy(&sys.bus.tty).to_string();
        t.contains('\n').then_some(t)
    }

    /// GS local->host transfers through VIF1 DMA (before / after the GIF packet) and EE FIFO
    /// reads, partial reads, several transfers per frame, transfers that start while drawing is
    /// pending: the data equals the VRAM contents at TRXDIR time, and with the GPU recorder
    /// (pages served from the software VRAM, as the browser serves them from the GPU) the guest
    /// sees exactly the same bytes, output and state.
    #[test]
    fn readback_program_software_and_gpu() {
        use crate::gs::readtest::{build, RESULTS, RESULT_STRIDE};
        let (elf, steps) = build();
        let mut a = System::new();
        a.load_elf(&elf).unwrap();
        let mut frames = 0;
        while tty_line(&a).is_none() {
            a.run_frame();
            frames += 1;
            assert!(frames < 30, "program did not finish");
        }
        let out = |sys: &System, i: usize, n: usize| {
            let at = (RESULTS + i as u32 * RESULT_STRIDE) as usize;
            sys.bus.ram[at..at + n].to_vec()
        };
        for (i, st) in steps.iter().enumerate() {
            let want = reference(&a.bus.gs.vram, st.src);
            let n = st.read_qwc as usize * 16;
            assert!(n <= want.len());
            assert_eq!(out(&a, i, n), want[..n], "step {i} {:?}", st);
            // Nothing beyond the requested quadwords was written.
            assert!(out(&a, i, n + 16)[n..].iter().all(|&b| b == 0), "step {i} overrun");
        }
        // Spot checks against what was drawn: step 1 starts with texel (0,0) of the uploaded
        // pattern (decal, 2x: twice), step 3 with the red sprite.
        let s1 = out(&a, 0, 8);
        assert_eq!(s1[0..4], s1[4..8]);
        assert_ne!(u32::from_le_bytes(s1[0..4].try_into().unwrap()), 0x8040_3020);
        assert_eq!(out(&a, 2, 4), [0x80, 0x10, 0x10, 0x80]);

        // GPU recorder: yields at every TRXDIR = 1; serve the pages from A's final VRAM (the
        // regions read are not drawn to afterwards).
        let mut b = System::new();
        b.load_elf(&elf).unwrap();
        b.bus.gs.set_gpu(true);
        let mut yields = 0;
        for _ in 0..frames {
            loop {
                b.run_frame();
                b.bus.gs.gpu_flush();
                let rb = b.bus.gs.gpu.as_ref().unwrap().readback;
                b.bus.gs.gpu.as_mut().unwrap().package();
                b.bus.gs.gpu.as_mut().unwrap().consumed();
                let Some((p0, p1)) = rb else { break };
                yields += 1;
                let (w0, w1) = (p0 as usize * 2048, (p1 as usize + 1) * 2048);
                b.bus.gs.vram[w0..w1].copy_from_slice(&a.bus.gs.vram[w0..w1]);
                b.bus.gs.readback_done();
            }
        }
        assert_eq!(yields, steps.len());
        assert_eq!(tty_line(&b), tty_line(&a));
        for (i, st) in steps.iter().enumerate() {
            let n = st.read_qwc as usize * 16 + 16;
            assert_eq!(out(&b, i, n), out(&a, i, n), "GPU step {i}");
        }
        assert_eq!(b.state_hash(), a.state_hash());
    }
}
