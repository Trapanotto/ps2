//! Graphics Synthesizer: privileged registers, GIF packet decoding, 4 MB swizzled local memory
//! and a software rasterizer.
//!
//! Submodules:
//! - `vram`: page/block/column swizzle tables and raw pixel access per storage format.
//! - `gif`: GIFtag state machine (PACKED / REGLIST / IMAGE).
//! - `regs`: general register writes, CLUT loading.
//! - `transfer`: host->local and local->local transfers.
//! - `draw`: vertex queue, primitive setup and rasterization.
//! - `pixel`: per-pixel pipeline (texturing, fog, tests, blending, framebuffer writes).
//! - `display`: PCRTC merge circuit.
//! - `stream`: front / back split (GS work on another thread), stream format and links.

mod display;
mod draw;
mod gif;
pub mod gpu;
pub mod readtest;
mod pixel;
pub mod prof;
mod texcache;
mod regs;
pub mod replay;
mod snapshot;
mod span;
pub mod stream;
mod transfer;
mod tri;
pub mod vram;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod xfertest;

use draw::Vertex;
use gif::GifPath;
use transfer::Trx;

/// CSR event bits.
const CSR_SIGNAL: u32 = 1 << 0;
const CSR_FINISH: u32 = 1 << 1;
const CSR_HSINT: u32 = 1 << 2;
const CSR_VSINT: u32 = 1 << 3;

/// Per-context drawing registers (raw 64-bit values, decoded at draw setup).
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Context {
    pub xyoffset: u64,
    pub tex0: u64,
    pub clamp: u64,
    pub tex1: u64,
    pub miptbp1: u64,
    pub miptbp2: u64,
    pub scissor: u64,
    pub alpha: u64,
    pub test: u64,
    pub fba: u64,
    pub frame: u64,
    pub zbuf: u64,
}

/// Recording stream tags: GIF data (path u8, len u32, bytes), privileged write (addr u32,
/// value u64), displayed frame.
pub const REC_GIF: u8 = 1;
pub const REC_PRIV: u8 = 2;
pub const REC_FRAME: u8 = 3;
/// Complete GS state (see the snapshot module): u32 length, payload.
pub const REC_SNAP: u8 = 4;

/// Debug counter indices for `Gs::stats`.
pub const STAT_PATH1_QW: usize = 0;
pub const STAT_PATH2_QW: usize = 1;
pub const STAT_PATH3_QW: usize = 2;
pub const STAT_VU0_RUNS: usize = 3;
pub const STAT_VU1_RUNS: usize = 4;
pub const STAT_XGKICKS: usize = 5;
pub const STAT_PRIMS: usize = 6;
pub const STAT_IMAGE_XFERS: usize = 7;
pub const STAT_PRIV_WRITES: usize = 8;
pub const STAT_COUNT: usize = 9;

#[derive(Clone)]
pub struct Gs {
    // ---- privileged registers ----
    /// PMODE..BGCOLOR, indexed by (offset >> 4).
    preg: [u64; 16],
    /// CSR event flags (bits 0..4).
    csr: u32,
    field: bool,
    /// Display weaving (see the display module): last two field pictures (by parity) and
    /// the geometry / parity of the last one.
    weave_buf: [Vec<u8>; 2],
    weave_key: Option<((u32, u32, bool), u32)>,
    imr: u32,
    busdir: u64,
    siglblid: u64,
    irq_pending: bool,

    // ---- local memory ----
    pub(crate) vram: Vec<u32>,

    // ---- GIF / transfers ----
    gif: GifPath,
    /// Per-PATH GIF packet state (index 1..3); `gif` is the state of path `gif_path`.
    gif_saved: [GifPath; 4],
    gif_path: usize,
    trx: Trx,
    /// Local->host transfer (TRXDIR = 1): data waiting to be read through the VIF1 FIFO.
    dl: transfer::Download,

    // ---- general registers ----
    prim: u64,
    rgba: [u8; 4],
    q: f32,
    s: f32,
    t: f32,
    u: u32,
    v: u32,
    fog: u8,
    prmodecont: u64,
    prmode: u64,
    texclut: u64,
    scanmsk: u64,
    texa: u64,
    fogcol: u64,
    dimx: u64,
    dthe: u64,
    colclamp: u64,
    pabe: u64,
    bitbltbuf: u64,
    trxpos: u64,
    trxreg: u64,
    trxdir: u64,
    ctx: [Context; 2],

    // ---- vertex queue ----
    vq: [Vertex; 3],
    vcount: usize,

    // ---- CLUT ----
    /// Internal CLUT buffer (1 KB). CT32 entries: low halves in 0..256, high halves in 256..512.
    clut: [u16; 512],
    cbp0: u32,
    cbp1: u32,
    /// Resolved RGBA32 palette for the current texture (cache).
    pal: [u32; 256],
    pal_valid: bool,
    pal_key: u32,

    /// Debug counters, see `STAT_*` (incremented by the GS and by its feeders).
    pub stats: [u64; STAT_COUNT],
    /// Optional timing / pixel statistics (see the prof module).
    pub prof: prof::Prof,
    /// Optional command recording for offline replay (see REC_* and examples/gsreplay.rs).
    pub rec: Option<Vec<u8>>,
    /// Diagnostics / tests: always use the generic per-pixel pipeline.
    pub generic_only: bool,
    /// Tests: use the per-word reference GIF / image transfer code.
    #[cfg(test)]
    pub(crate) use_ref: bool,
    /// Diagnostics / tests: draw triangles with the per-pixel reference loop, but consult the
    /// texture cache like the row pipeline (	ri) does, so both leave identical state.
    pub tri_reference: bool,
    /// Last decoded drawing state (see setup_draw).
    draw_cache: Option<(draw::DrawKey, pixel::DrawCtx)>,
    /// Row buffers of the triangle pipeline.
    tri_bufs: tri::Bufs,
    /// Decoded textures and VRAM write tracking.
    texcache: texcache::TexCache,
    /// WebGPU renderer: record commands instead of rasterising (see the gpu module).
    pub gpu: Option<Box<gpu::GpuRec>>,
    /// Split GS: this instance is only the front end; drawing happens in a back end fed
    /// through a byte stream (see the stream module).
    remote: stream::RemoteSlot,
}

impl Default for Gs {
    fn default() -> Self {
        Self::new()
    }
}

impl Gs {
    pub fn new() -> Self {
        Self {
            preg: [0; 16],
            csr: 0,
            field: false,
            weave_buf: [Vec::new(), Vec::new()],
            weave_key: None,
            imr: 0x7F00,
            stats: [0; STAT_COUNT],
            prof: prof::Prof::default(),
            rec: None,
            generic_only: false,
            #[cfg(test)]
            use_ref: false,
            tri_reference: false,
            draw_cache: None,
            tri_bufs: tri::Bufs::default(),
            texcache: texcache::TexCache::default(),
            gpu: None,
            remote: stream::RemoteSlot::default(),
            busdir: 0,
            siglblid: 0,
            irq_pending: false,
            vram: vec![0; vram::VRAM_WORDS],
            gif: GifPath::default(),
            gif_saved: [GifPath::default(); 4],
            gif_path: 3,
            trx: Trx::default(),
            dl: transfer::Download::default(),
            prim: 0,
            rgba: [0x80, 0x80, 0x80, 0x80],
            q: 1.0,
            s: 0.0,
            t: 0.0,
            u: 0,
            v: 0,
            fog: 0,
            prmodecont: 1,
            prmode: 0,
            texclut: 0,
            scanmsk: 0,
            texa: 0,
            fogcol: 0,
            dimx: 0,
            dthe: 0,
            colclamp: 0,
            pabe: 0,
            bitbltbuf: 0,
            trxpos: 0,
            trxreg: 0,
            trxdir: 3,
            ctx: [Context::default(); 2],
            vq: [Vertex::default(); 3],
            vcount: 0,
            clut: [0; 512],
            cbp0: 0,
            cbp1: 0,
            pal: [0; 256],
            pal_valid: false,
            pal_key: 0,
        }
    }

    // ---------------------------------------------------------------------------------------
    // Privileged registers
    // ---------------------------------------------------------------------------------------

    fn csr_value(&self) -> u32 {
        let f = self.field as u32;
        // FIFO (bits 14-15): 01 empty, 00 holding local->host data.
        let fifo = if self.dl.left() > 0 { 0 } else { 1 << 14 };
        (self.csr & 0x1F) | (f << 12) | (f << 13) | fifo | (0x1B << 16) | (0x55 << 24)
    }

    fn write_csr(&mut self, v: u32) {
        self.csr &= !(v & 0x1F);
        if v & (1 << 9) != 0 {
            // RESET: clear events and abort any packet / transfer in progress.
            self.csr = 0;
            self.gif = GifPath::default();
            self.gif_saved = [GifPath::default(); 4];
            self.trx = Trx::default();
            self.dl = transfer::Download::default();
            self.vcount = 0;
            if let Some(g) = &mut self.gpu {
                g.reset_upload();
            }
        }
    }

    fn write_imr(&mut self, v: u32) {
        let before = self.csr & !(self.imr >> 8) & 0x1F;
        self.imr = v & 0x7F00;
        let after = self.csr & !(self.imr >> 8) & 0x1F;
        if after & !before != 0 {
            self.irq_pending = true;
        }
    }

    /// Set a CSR event bit; an unmasked 0->1 transition requests an interrupt.
    pub(crate) fn raise(&mut self, bit: u32) {
        let old = self.csr;
        self.csr |= bit;
        if old & bit == 0 && (self.imr >> 8) & bit == 0 {
            self.irq_pending = true;
        }
    }

    fn raw_priv(&self, off: u32) -> u64 {
        match off {
            0x1000 => self.csr_value() as u64,
            0x1010 => self.imr as u64,
            0x1040 => self.busdir,
            0x1080 => self.siglblid,
            o if o < 0x100 && o & 0xF == 0 => self.preg[(o >> 4) as usize],
            _ => 0,
        }
    }

    /// 64-bit read of a privileged register (physical 0x12000000..0x12001FFF, 8-byte aligned).
    pub fn read_priv(&mut self, addr: u32) -> u64 {
        self.raw_priv(addr & 0x1FF8)
    }

    /// 64-bit write of a privileged register.
    pub fn write_priv(&mut self, addr: u32, val: u64) {
        if let Some(r) = &mut self.rec {
            r.push(REC_PRIV);
            r.extend_from_slice(&addr.to_le_bytes());
            r.extend_from_slice(&val.to_le_bytes());
        }
        self.stats[STAT_PRIV_WRITES] += 1;
        if let Some(r) = &mut self.remote.0 {
            r.priv_write(addr, val);
        }
        match addr & 0x1FF8 {
            0x1000 => self.write_csr(val as u32),
            0x1010 => self.write_imr(val as u32),
            0x1040 => {
                self.busdir = val;
                // A VIF1 DMA may have been waiting for the direction to turn.
                if self.dl.pending() {
                    self.dl.event = true;
                }
            }
            0x1080 => self.siglblid = val,
            o if o < 0x100 && o & 0xF == 0 => self.preg[(o >> 4) as usize] = val,
            _ => {}
        }
    }

    /// The 4 MB local memory (diagnostics).
    pub fn vram_words(&self) -> &[u32] {
        &self.vram
    }

    /// Privileged register PMODE..BGCOLOR by index (offset >> 4), for diagnostics.
    pub fn priv_reg(&self, idx: usize) -> u64 {
        self.preg[idx & 15]
    }

    /// 32-bit write to either half of a privileged register (`addr & 4` selects the half).
    pub fn write_priv32(&mut self, addr: u32, val: u32) {
        let off = addr & 0x1FFC;
        let base = off & !7;
        let hi = off & 4 != 0;
        match base {
            0x1000 | 0x1010 => {
                if !hi {
                    self.write_priv(base, val as u64);
                }
            }
            _ => {
                let cur = self.raw_priv(base);
                let new = if hi {
                    (cur & 0xFFFF_FFFF) | ((val as u64) << 32)
                } else {
                    (cur & !0xFFFF_FFFF) | val as u64
                };
                self.write_priv(base, new);
            }
        }
    }

    // ---------------------------------------------------------------------------------------
    // GIF input
    // ---------------------------------------------------------------------------------------

    /// Feed GIF data (any PATH). `data.len()` is a multiple of 16; a packet may span calls,
    /// so GIFtag state must persist between calls.
    pub fn gif_transfer(&mut self, data: &[u8]) {
        self.gif_transfer_path(3, data);
    }

    /// Feed GIF data arriving through PATH `path` (1 = VU1 XGKICK, 2 = VIF1 DIRECT, 3 = GIF DMA /
    /// FIFO). Each path keeps its own packet state, so packets split across calls on different
    /// paths do not corrupt each other (the real GIF arbitrates at packet boundaries).
    pub fn gif_transfer_path(&mut self, path: usize, data: &[u8]) {
        let _p = crate::sprof::enter(crate::sprof::GIF);
        let path = path.clamp(1, 3);
        if path == 1 {
            // Every XGKICK starts a new PATH1 transfer at a GIFtag. A previous kick whose data
            // ran out before an EOP tag (the sender gives up after one pass over VU1 memory)
            // must not leave PATH1 inside a packet, or the next kick's tag would be read as
            // data (seen with the BIOS: a kick at boot without EOP made a much later kick
            // write vertex data to SCANMSK / PABE through A+D, striping the Browser screens).
            if self.gif_path == 1 {
                self.gif = GifPath::default();
            } else {
                self.gif_saved[1] = GifPath::default();
            }
        }
        if let Some(r) = &mut self.rec {
            r.push(REC_GIF);
            r.push(path as u8);
            r.extend_from_slice(&(data.len() as u32).to_le_bytes());
            r.extend_from_slice(data);
        }
        if self.remote.0.is_some() {
            return self.front_gif(path, data);
        }
        if path != self.gif_path {
            self.gif_saved[self.gif_path] = self.gif;
            self.gif = self.gif_saved[path];
            self.gif_path = path;
        }
        let t = self.prof.start();
        #[cfg(test)]
        if self.use_ref {
            for qw in data.chunks_exact(16) {
                let lo = u64::from_le_bytes(qw[0..8].try_into().unwrap());
                let hi = u64::from_le_bytes(qw[8..16].try_into().unwrap());
                self.gif_qword(lo, hi);
            }
            self.prof.stop(prof::P_GIF, t);
            return;
        }
        self.gif_run(&data[..data.len() & !15]);
        self.prof.stop(prof::P_GIF, t);
    }

    // ---------------------------------------------------------------------------------------
    // Timing / interrupts
    // ---------------------------------------------------------------------------------------

    /// End of scanline `scanline` (0-based within the field, after increment).
    pub fn on_hblank(&mut self, _scanline: u32) {
        self.raise(CSR_HSINT);
    }

    /// Vertical blank start (`true`) / end (`false`).
    pub fn on_vblank(&mut self, start: bool) {
        if start {
            if let Some(r) = &mut self.remote.0 {
                r.vblank();
            }
            self.field = !self.field;
            self.raise(CSR_VSINT);
        }
    }

    /// Returns true once when an unmasked GS interrupt (CSR & !IMR) became pending.
    pub fn take_irq(&mut self) -> bool {
        std::mem::take(&mut self.irq_pending)
    }

    /// Compose the displayed picture (PMODE/DISPFB/DISPLAY merge circuit) into `out` as RGBA8
    /// and return (width, height). `out` is resized to width*height*4.
    pub fn render_display(&mut self, out: &mut Vec<u8>) -> (u32, u32) {
        if let Some(r) = &mut self.rec {
            r.push(REC_FRAME);
        }
        if self.remote.0.is_some() {
            return self.front_show(out);
        }
        if self.gpu.is_some() {
            return self.gpu_display();
        }
        let t = self.prof.start();
        let r = self.compose_display(out);
        self.prof.stop(prof::P_DISPLAY, t);
        r
    }
}

// ---- save states (`crate::savestate`) ----
crate::savestate::snap_struct!(Gs {
    preg, csr, field, imr, busdir, siglblid, irq_pending, vram, gif, gif_saved, gif_path, trx, dl, prim,
    rgba, q, s, t, u, v, fog, prmodecont, prmode, texclut, scanmsk, texa, fogcol, dimx, dthe, colclamp,
    pabe, bitbltbuf, trxpos, trxreg, trxdir, ctx, vq, vcount, clut, cbp0, cbp1, pal, pal_valid, pal_key,
    weave_buf, weave_key
} skip { stats, prof, rec, generic_only, texcache, gpu, tri_reference, draw_cache, tri_bufs, remote } skip_test { use_ref });
crate::savestate::snap_struct!(Context { xyoffset, tex0, clamp, tex1, miptbp1, miptbp2, scissor, alpha, test, fba, frame, zbuf });
crate::savestate::snap_struct!(GifPath { nloop, flg, nreg, regs, reg_idx, q });
crate::savestate::snap_struct!(Vertex { x, y, z, f, rgba, q, s, t, u, v });
impl crate::savestate::Snap for Trx {
    fn save(&self, w: &mut crate::savestate::Writer) {
        let Trx { active, swz: _, bp, bw, psm, sx, sy, w: tw, h, x, y, carry, ncarry } = self;
        for v in [bp, bw, psm, sx, sy, tw, h, x, y, carry, ncarry] {
            v.save(w);
        }
        active.save(w);
    }
    fn load(&mut self, r: &mut crate::savestate::Reader) -> crate::savestate::Res {
        let Trx { active, swz, bp, bw, psm, sx, sy, w, h, x, y, carry, ncarry } = self;
        for v in [bp, bw, &mut *psm, sx, sy, w, h, x, y, carry, ncarry] {
            v.load(r)?;
        }
        // The swizzle table always follows the transfer's pixel format.
        *swz = vram::swizzle(*psm);
        active.load(r)
    }
}
impl Gs {
    /// After `load_state`: drop the decoded-texture and drawing-state caches.
    pub(crate) fn after_state_load(&mut self) {
        self.texcache = texcache::TexCache::default();
        self.draw_cache = None;
    }
}
