//! Split GS: a light-weight front end on the emulation thread and a back end (VRAM, drawing,
//! display) that may run elsewhere, connected by a byte stream.
//!
//! # What lives where
//!
//! The **front end** is the `Gs` the bus talks to, switched into remote mode with
//! [`Gs::set_remote`]. It keeps everything the emulated machine can observe, with the same
//! timing as the full GS: privileged registers (PMODE..BGCOLOR, CSR, IMR, BUSDIR, SIGLBLID),
//! CSR events (SIGNAL / FINISH / HSINT / VSINT, FIELD) and the interrupt they raise, and the
//! local->host transfer bookkeeping (TRXDIR = 1, FIFO status, BUSDIR events). For that it walks
//! the GIF packets of all three PATHs just far enough to see A+D writes to BITBLTBUF / TRXPOS /
//! TRXREG / TRXDIR / SIGNAL / FINISH / LABEL (tags, PACKED / REGLIST / IMAGE lengths, PATH1
//! restart at every kick, CSR reset). Everything else is skipped without decoding. The front end
//! never touches its own VRAM.
//!
//! The **back end** ([`GsBack`]) is a complete `Gs` that consumes the stream: it decodes the GIF
//! data, owns VRAM / CLUT / transfers, rasterises (or records WebGPU commands) and composes the
//! displayed picture. Its own CSR / interrupt state is never looked at.
//!
//! # Stream format
//!
//! Records, little-endian, no alignment (tags 1..3 are the GS dump format of `Gs::rec`, so a
//! dump can be fed to a back end directly):
//!
//! | tag | payload | meaning |
//! | --- | ------- | ------- |
//! | 1 `S_GIF`    | path u8, len u32, len bytes | GIF data through PATH `path` (consecutive PATH2/3 data is merged) |
//! | 2 `S_PRIV`   | addr u32, value u64 | privileged register write (64-bit) |
//! | 3 `S_FRAME`  | - | (dumps only) vertical blank start + display |
//! | 4 `S_VBLANK` | - | vertical blank start (CSR.FIELD toggles: interlace weaving) |
//! | 5 `S_SHOW`   | - | compose / present the displayed picture (end of an emulated frame) |
//! | 6 `S_DLREQ`  | - | reply with the data of the last local->host transfer |
//! | 7 `S_RESET`  | - | power-on reset of the back end (machine re-created); renderer kept |
//!
//! # Sync points
//!
//! * Local->host transfer (TRXDIR = 1): the front end marks the data outstanding exactly as the
//!   WebGPU recorder does (FIFO reads empty, BUSDIR / start events as usual), and the run loop
//!   stops at the end of the slice (`Gs::must_yield`, same place as a WebGPU readback). Then a
//!   `S_DLREQ` is sent and the reply (packed by the back end when it processed the TRXDIR write,
//!   i.e. after all earlier drawing) is delivered before the slice ends; a waiting VIF1 DMA runs
//!   after it. With a [`GsLink`] that can block (native threads, in-process loop) this happens
//!   inside `run_frame`; without one (wasm host) `run_frame` returns early and the host delivers
//!   the data (`Gs::remote_deliver`) and calls `run_frame` again.
//! * Frame end (`S_SHOW`): the link may apply back-pressure (bounded queue, at most a frame or so
//!   ahead of the back end) or wait for the picture (tests).
//! * Machine reset / BIOS reload: `System::boot_bios` keeps the remote and sends `S_RESET`.

use super::gif::GifPath;
use super::Gs;

pub const S_GIF: u8 = super::REC_GIF;
pub const S_PRIV: u8 = super::REC_PRIV;
pub const S_FRAME: u8 = super::REC_FRAME;
pub const S_VBLANK: u8 = 4;
pub const S_SHOW: u8 = 5;
pub const S_DLREQ: u8 = 6;
pub const S_RESET: u8 = 7;

/// With a link: stream bytes are handed over once this many are buffered (and at every frame
/// end / sync point).
pub const FLUSH_BYTES: usize = 256 * 1024;

/// Where the stream goes. Without a link (wasm host) the bytes stay in the front end's buffer
/// and the host takes them (`Gs::remote_out` / `remote_out_clear`).
pub trait GsLink: Send {
    /// Takes the stream bytes in `out` (leaves it empty).
    fn send(&mut self, out: &mut Vec<u8>);
    /// A `S_DLREQ` was sent: block until the back end answers it.
    fn download(&mut self) -> Vec<u64>;
    /// A frame was sent (`S_SHOW`, flushed). May wait (back-pressure) and may return the
    /// back end's picture of this frame in `out`.
    fn frame(&mut self, out: &mut Vec<u8>) -> Option<(u32, u32)>;
    /// Stops the back end and returns it (tests, tools).
    fn finish(self: Box<Self>) -> Option<GsBack>;
}

/// Counters of the front end.
#[derive(Clone, Copy, Default, Debug)]
pub struct RemoteStats {
    /// Stream bytes produced.
    pub bytes: u64,
    /// Local->host transfers that needed data from the back end (sync points).
    pub downloads: u64,
    /// Of those, the ones the host had to resolve (`run_frame` returned early).
    pub yields: u64,
    /// Frames sent.
    pub frames: u64,
}

pub struct Remote {
    out: Vec<u8>,
    /// Offset and path of the GIF record at the end of `out` (consecutive PATH2/3 data is
    /// appended to it).
    last_gif: Option<(usize, u8)>,
    /// GIFtag walker state per PATH (index 1..3).
    walk: [GifPath; 4],
    link: Option<Box<dyn GsLink>>,
    /// A `S_DLREQ` is in the stream and not answered yet.
    req: bool,
    /// `run_frame` returned early for a download; the next call continues the frame.
    resume: bool,
    pub stats: RemoteStats,
}

/// `Gs::remote`: cloning a GS drops its remote end (it cannot be shared).
#[derive(Default)]
pub struct RemoteSlot(pub(super) Option<Box<Remote>>);

impl Clone for RemoteSlot {
    fn clone(&self) -> Self {
        RemoteSlot(None)
    }
}

impl Remote {
    fn new(link: Option<Box<dyn GsLink>>) -> Self {
        Self { out: Vec::new(), last_gif: None, walk: [GifPath::default(); 4], link, req: false, resume: false, stats: RemoteStats::default() }
    }

    #[inline]
    fn tag(&mut self, t: u8) {
        self.out.push(t);
        self.last_gif = None;
    }

    fn flush(&mut self) {
        if let Some(l) = &mut self.link {
            if !self.out.is_empty() {
                self.stats.bytes += self.out.len() as u64;
                l.send(&mut self.out);
                self.out.clear();
            }
            self.last_gif = None;
        }
    }

    fn maybe_flush(&mut self) {
        if self.link.is_some() && self.out.len() >= FLUSH_BYTES {
            self.flush();
        }
    }

    fn push_gif(&mut self, path: usize, data: &[u8]) {
        let n = data.len() & !15;
        if n == 0 && path != 1 {
            return;
        }
        match self.last_gif {
            // Same PATH2/3 packet stream continues: the back end sees one longer transfer,
            // which decodes identically (GIF state persists between calls of a path).
            Some((at, p)) if p as usize == path && path != 1 => {
                let len = u32::from_le_bytes(self.out[at + 2..at + 6].try_into().unwrap()) as usize + n;
                self.out[at + 2..at + 6].copy_from_slice(&(len as u32).to_le_bytes());
            }
            _ => {
                let at = self.out.len();
                self.out.push(S_GIF);
                self.out.push(path as u8);
                self.out.extend_from_slice(&(n as u32).to_le_bytes());
                self.last_gif = Some((at, path as u8));
            }
        }
        self.out.extend_from_slice(&data[..n]);
        self.maybe_flush();
    }

    pub(super) fn priv_write(&mut self, addr: u32, val: u64) {
        self.tag(S_PRIV);
        self.out.extend_from_slice(&addr.to_le_bytes());
        self.out.extend_from_slice(&val.to_le_bytes());
        if addr & 0x1FF8 == 0x1000 && val & (1 << 9) != 0 {
            // CSR.RESET aborts every packet in progress (`Gs::write_csr`).
            self.walk = [GifPath::default(); 4];
        }
    }

    pub(super) fn vblank(&mut self) {
        self.tag(S_VBLANK);
    }
}

/// Packed size (u64 words) of a local->host transfer: the bits of all pixels rounded up to
/// whole quadwords (`Gs::pack_download`).
#[cfg(test)]
fn download_words(psm: u32, w: u32, h: u32) -> usize {
    let bits = w as u64 * h as u64 * super::vram::bits_per_pixel(psm) as u64;
    let words = bits.div_ceil(64) as usize;
    words + (words & 1)
}

/// Whether the first `nreg` descriptors of a PACKED tag include A+D (0xE).
#[inline]
fn has_ad(regs: u64, nreg: u32) -> bool {
    (0..nreg).any(|i| (regs >> (i * 4)) & 0xF == 0xE)
}

impl Gs {
    /// Make this GS a front end. Its drawing state is not transferred: call this on a fresh GS
    /// (machine power-on). With `link` the stream goes there; without, the host collects it.
    pub fn set_remote(&mut self, link: Option<Box<dyn GsLink>>) {
        let mut r = Box::new(Remote::new(link));
        r.tag(S_RESET);
        self.remote.0 = Some(r);
    }

    /// Back to a self-contained GS (only meaningful right after power-on). Returns the link.
    pub fn clear_remote(&mut self) -> Option<Box<dyn GsLink>> {
        self.remote.0.take().and_then(|r| r.link)
    }

    pub fn is_remote(&self) -> bool {
        self.remote.0.is_some()
    }

    /// Machine re-created (`System::boot_bios`): move the remote end to the new GS and reset
    /// the back end.
    pub fn move_remote_to(&mut self, new: &mut Gs) {
        if let Some(mut r) = self.remote.0.take() {
            r.walk = [GifPath::default(); 4];
            r.req = false;
            r.resume = false;
            r.tag(S_RESET);
            new.remote.0 = Some(r);
        }
    }

    pub fn remote_stats(&self) -> Option<RemoteStats> {
        self.remote.0.as_ref().map(|r| r.stats)
    }

    /// Host-collected stream bytes (no link).
    pub fn remote_out(&self) -> &[u8] {
        self.remote.0.as_ref().map_or(&[], |r| &r.out)
    }

    pub fn remote_out_clear(&mut self) {
        if let Some(r) = &mut self.remote.0 {
            r.stats.bytes += r.out.len() as u64;
            r.out.clear();
            r.last_gif = None;
        }
    }

    /// Stops the back end behind the link (sends what is buffered first) and returns it.
    pub fn remote_finish(&mut self) -> Option<GsBack> {
        let r = self.remote.0.as_mut()?;
        r.flush();
        r.link.take()?.finish()
    }

    /// The run loop must stop at the end of this slice: the WebGPU recorder waits for a
    /// readback, or a local->host transfer waits for the back end and the link cannot block.
    pub fn must_yield(&mut self) -> bool {
        self.wants_yield() || self.remote_yield()
    }

    /// `run_frame` start: true if the previous call stopped mid-frame (the frame continues).
    pub fn take_resume_any(&mut self) -> bool {
        let a = self.take_resume();
        let b = self.remote.0.as_mut().is_some_and(|r| std::mem::take(&mut r.resume));
        a | b
    }

    fn remote_yield(&mut self) -> bool {
        if self.remote.0.is_none() || !self.download_waiting() {
            return false;
        }
        let r = self.remote.0.as_mut().unwrap();
        if !r.req {
            r.tag(S_DLREQ);
            r.req = true;
            r.stats.downloads += 1;
        }
        if r.link.is_some() {
            r.flush();
            let d = r.link.as_mut().unwrap().download();
            r.req = false;
            self.download_deliver(d);
            return false;
        }
        r.stats.yields += 1;
        r.resume = true;
        true
    }

    /// Host without a link: a `S_DLREQ` is in the stream (`must_yield` returned true).
    pub fn remote_waiting(&self) -> bool {
        self.remote.0.as_ref().is_some_and(|r| r.req)
    }

    /// Host without a link: the back end's answer to the `S_DLREQ`.
    pub fn remote_deliver(&mut self, data: Vec<u64>) {
        if let Some(r) = &mut self.remote.0 {
            r.req = false;
        }
        self.download_deliver(data);
    }

    /// GIF data in remote mode: forward it and walk the tags.
    pub(super) fn front_gif(&mut self, path: usize, data: &[u8]) {
        let mut r = self.remote.0.take().unwrap();
        if path == 1 {
            // Every XGKICK starts at a GIFtag (see `gif_transfer_path`).
            r.walk[1] = GifPath::default();
        }
        r.push_gif(path, data);
        let mut g = r.walk[path];
        self.walk(&mut g, data);
        r.walk[path] = g;
        self.remote.0 = Some(r);
    }

    /// The front end's GIFtag walk. Equivalent to `gif_run` / `gif_qword` for everything the
    /// front end keeps: tag boundaries and the A+D register writes.
    fn walk(&mut self, g: &mut GifPath, data: &[u8]) {
        let n = data.len() / 16;
        let qw = |i: usize| {
            let o = i * 16;
            (u64::from_le_bytes(data[o..o + 8].try_into().unwrap()), u64::from_le_bytes(data[o + 8..o + 16].try_into().unwrap()))
        };
        let mut i = 0;
        while i < n {
            if g.nloop == 0 {
                let (lo, hi) = qw(i);
                let nreg = ((lo >> 60) & 0xF) as u32;
                *g = GifPath {
                    nloop: (lo & 0x7FFF) as u32,
                    flg: ((lo >> 58) & 3) as u32,
                    nreg: if nreg == 0 { 16 } else { nreg },
                    regs: hi,
                    reg_idx: 0,
                    q: 1.0,
                };
                i += 1;
            } else if g.flg >= 2 {
                // IMAGE data.
                let k = (g.nloop as usize).min(n - i);
                g.nloop -= k as u32;
                i += k;
            } else if g.flg == 1 || !has_ad(g.regs, g.nreg) {
                // REGLIST (descriptors < 0x0E only reach registers the front end ignores) or
                // PACKED without A+D: skip whole quadwords. Units are halves for REGLIST.
                let per = if g.flg == 1 { 2 } else { 1 };
                let left = g.nloop as u64 * g.nreg as u64 - g.reg_idx as u64;
                let need = left.div_ceil(per);
                let take = need.min((n - i) as u64);
                if take == need {
                    g.nloop = 0;
                    g.reg_idx = 0;
                } else {
                    let p = g.reg_idx as u64 + take * per;
                    g.nloop -= (p / g.nreg as u64) as u32;
                    g.reg_idx = (p % g.nreg as u64) as u32;
                }
                i += take as usize;
            } else {
                let desc = (g.regs >> (g.reg_idx * 4)) & 0xF;
                if desc == 0xE {
                    let (lo, hi) = qw(i);
                    self.front_reg((hi & 0xFF) as u8, lo);
                }
                g.reg_idx += 1;
                if g.reg_idx >= g.nreg {
                    g.reg_idx = 0;
                    g.nloop -= 1;
                }
                i += 1;
            }
        }
    }

    /// A+D write seen by the front end.
    fn front_reg(&mut self, reg: u8, v: u64) {
        match reg {
            // BITBLTBUF / TRXPOS / TRXREG are plain stores; SIGNAL / FINISH / LABEL only touch
            // SIGLBLID and CSR: the full GS's own code.
            0x50..=0x52 | 0x60..=0x62 => self.write_reg(reg, v),
            0x53 => {
                self.trxdir = v;
                self.stats[super::STAT_IMAGE_XFERS] += 1;
                if v & 3 == 1 {
                    self.trx_start_remote();
                }
            }
            _ => {}
        }
    }

    /// End of frame in remote mode. The picture is the back end's; `out` gets it only if the
    /// link waits for it (tests), otherwise it is cleared and (0, 0) returned.
    pub(super) fn front_show(&mut self, out: &mut Vec<u8>) -> (u32, u32) {
        let r = self.remote.0.as_mut().unwrap();
        r.tag(S_SHOW);
        r.stats.frames += 1;
        if r.link.is_some() {
            r.flush();
            if let Some(size) = r.link.as_mut().unwrap().frame(out) {
                return size;
            }
        }
        out.clear();
        (0, 0)
    }
}

// ---------------------------------------------------------------------------------------------
// Back end
// ---------------------------------------------------------------------------------------------

/// `GsBack::run` results.
pub const B_IDLE: u32 = 0;
/// A frame was composed (`fb` / `fb_size`; WebGPU: the package holds the display op).
pub const B_FRAME: u32 = 1;
/// A `S_DLREQ` was reached: answer with `GsBack::download`.
pub const B_DLREQ: u32 = 2;
/// The WebGPU recorder waits for a readback (as `Gs::wants_yield`): submit the package, copy
/// the pages into VRAM, `gs.readback_done()`, then `run` again.
pub const B_YIELD: u32 = 3;

/// Consumer of the stream: a complete GS plus the displayed picture.
pub struct GsBack {
    pub gs: Gs,
    buf: Vec<u8>,
    pos: usize,
    /// Last composed picture (RGBA8, software renderer) and its size.
    pub fb: Vec<u8>,
    pub fb_size: (u32, u32),
    /// Frames composed.
    pub frames: u64,
    /// Frame-buffer hash (`replay::fb_hash`) of every frame, when enabled (tests).
    pub hashes: Option<Vec<u64>>,
    /// Stream bytes consumed.
    pub bytes: u64,
}

impl Default for GsBack {
    fn default() -> Self {
        Self::new()
    }
}

impl GsBack {
    pub fn new() -> Self {
        Self { gs: Gs::new(), buf: Vec::new(), pos: 0, fb: Vec::new(), fb_size: (0, 0), frames: 0, hashes: None, bytes: 0 }
    }

    /// Room for `n` more stream bytes at the end of the input (filled by the caller).
    pub fn input(&mut self, n: usize) -> &mut [u8] {
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else if self.pos >= 1 << 20 && self.pos * 2 >= self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let at = self.buf.len();
        self.buf.resize(at + n, 0);
        &mut self.buf[at..]
    }

    pub fn feed(&mut self, bytes: &[u8]) {
        self.input(bytes.len()).copy_from_slice(bytes);
    }

    /// Stream bytes received but not processed yet (an incomplete record, or a stop).
    pub fn pending(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// Data of the last local->host transfer (the answer to `S_DLREQ`).
    pub fn download(&self) -> &[u64] {
        self.gs.download_snapshot()
    }

    /// Process complete records until one needs the caller (see `B_*`) or the input ends.
    pub fn run(&mut self) -> u32 {
        loop {
            if self.gs.wants_yield() {
                return B_YIELD;
            }
            let b = &self.buf[self.pos..];
            let Some(&t) = b.first() else { return B_IDLE };
            let len = match t {
                S_GIF => {
                    if b.len() < 6 {
                        return B_IDLE;
                    }
                    6 + u32::from_le_bytes(b[2..6].try_into().unwrap()) as usize
                }
                S_PRIV => 13,
                S_FRAME | S_VBLANK | S_SHOW | S_DLREQ | S_RESET => 1,
                _ => panic!("GS stream: bad record tag {t} at {}", self.bytes),
            };
            if b.len() < len {
                return B_IDLE;
            }
            let p = self.pos;
            self.pos += len;
            self.bytes += len as u64;
            match t {
                S_GIF => {
                    let path = self.buf[p + 1] as usize;
                    // Split borrow: the GS does not touch the input buffer.
                    let (gs, buf) = (&mut self.gs, &self.buf);
                    gs.gif_transfer_path(path, &buf[p + 6..p + len]);
                }
                S_PRIV => {
                    let addr = u32::from_le_bytes(self.buf[p + 1..p + 5].try_into().unwrap());
                    let val = u64::from_le_bytes(self.buf[p + 5..p + 13].try_into().unwrap());
                    self.gs.write_priv(addr, val);
                }
                S_VBLANK => self.gs.on_vblank(true),
                S_FRAME | S_SHOW => {
                    if t == S_FRAME {
                        self.gs.on_vblank(true);
                    }
                    self.fb_size = self.gs.render_display(&mut self.fb);
                    self.frames += 1;
                    if let Some(h) = &mut self.hashes {
                        h.push(super::replay::fb_hash(self.fb_size.0, self.fb_size.1, &self.fb));
                    }
                    return B_FRAME;
                }
                S_DLREQ => return B_DLREQ,
                _ => {
                    // S_RESET: power-on state, same renderer.
                    let gpu = self.gs.gpu_mode();
                    let prof = self.gs.prof.enabled;
                    self.gs = Gs::new();
                    self.gs.prof.enabled = prof;
                    self.gs.set_gpu(gpu);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Links
// ---------------------------------------------------------------------------------------------

/// Same thread: the back end runs inside `send` (the single-threaded path through the stream).
pub struct LoopLink {
    pub back: GsBack,
    reply: Option<Vec<u64>>,
}

impl LoopLink {
    pub fn new() -> Box<Self> {
        Box::new(Self { back: GsBack::new(), reply: None })
    }

    fn pump(&mut self) {
        loop {
            match self.back.run() {
                B_IDLE => return,
                B_DLREQ => self.reply = Some(self.back.download().to_vec()),
                B_FRAME => {}
                _ => panic!("LoopLink: the WebGPU recorder needs a host"),
            }
        }
    }
}

impl GsLink for LoopLink {
    fn send(&mut self, out: &mut Vec<u8>) {
        self.back.feed(out);
        out.clear();
        self.pump();
    }
    fn download(&mut self) -> Vec<u64> {
        self.reply.take().expect("GS stream: no download reply")
    }
    fn frame(&mut self, out: &mut Vec<u8>) -> Option<(u32, u32)> {
        out.clear();
        out.extend_from_slice(&self.back.fb);
        Some(self.back.fb_size)
    }
    fn finish(self: Box<Self>) -> Option<GsBack> {
        Some(self.back)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use thread::{ThreadLink, ThreadStats};

#[cfg(not(target_arch = "wasm32"))]
mod thread {
    use super::*;
    use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
    use std::thread::JoinHandle;
    use std::time::Instant;

    enum Reply {
        /// Frame `n` composed; the picture when the link waits for every frame.
        Frame(u64, Option<(u32, u32, Vec<u8>)>),
        Download(Vec<u64>),
    }

    /// Timing of a threaded run.
    #[derive(Clone, Copy, Default, Debug)]
    pub struct ThreadStats {
        /// Nanoseconds the emulation thread waited for the back end (back-pressure, sync points,
        /// pictures).
        pub wait_ns: u64,
        /// Nanoseconds the back end spent processing (excluding waiting for input).
        pub busy_ns: u64,
        pub chunks: u64,
    }

    /// Back end on a `std::thread`, fed through a bounded channel.
    pub struct ThreadLink {
        tx: Option<SyncSender<Vec<u8>>>,
        rx: Receiver<Reply>,
        handle: Option<JoinHandle<(GsBack, u64)>>,
        sent: u64,
        done: u64,
        /// Wait for (and return) every frame's picture.
        sync: bool,
        /// Frames the back end may lag behind (pipelining bound) when not `sync`.
        ahead: u64,
        pub stats: ThreadStats,
    }

    impl ThreadLink {
        /// `sync`: every frame's picture comes back (`run_frame` fills `System::fb`, exact but
        /// sequential); otherwise the back end runs up to `ahead` frames behind.
        pub fn spawn(sync: bool, ahead: u64, keep_hashes: bool) -> Box<Self> {
            let (tx, rx_in) = sync_channel::<Vec<u8>>(64);
            let (tx_out, rx) = sync_channel::<Reply>(1024);
            let handle = std::thread::Builder::new()
                .name("gs-back".into())
                .spawn(move || {
                    let mut back = GsBack::new();
                    if keep_hashes {
                        back.hashes = Some(Vec::new());
                    }
                    let mut busy = 0u64;
                    for chunk in rx_in {
                        let t = Instant::now();
                        back.feed(&chunk);
                        loop {
                            match back.run() {
                                B_IDLE => break,
                                B_DLREQ => {
                                    let _ = tx_out.send(Reply::Download(back.download().to_vec()));
                                }
                                B_FRAME => {
                                    let pic = sync.then(|| (back.fb_size.0, back.fb_size.1, back.fb.clone()));
                                    let _ = tx_out.send(Reply::Frame(back.frames, pic));
                                }
                                _ => panic!("ThreadLink: the WebGPU recorder needs a host"),
                            }
                        }
                        busy += t.elapsed().as_nanos() as u64;
                    }
                    (back, busy)
                })
                .expect("spawn GS thread");
            Box::new(Self { tx: Some(tx), rx, handle: Some(handle), sent: 0, done: 0, sync, ahead, stats: ThreadStats::default() })
        }

        fn recv(&mut self) -> Reply {
            let t = Instant::now();
            let r = self.rx.recv().expect("GS thread stopped");
            self.stats.wait_ns += t.elapsed().as_nanos() as u64;
            if let Reply::Frame(n, _) = &r {
                self.done = *n;
            }
            r
        }
    }

    impl GsLink for ThreadLink {
        fn send(&mut self, out: &mut Vec<u8>) {
            let t = Instant::now();
            self.tx.as_ref().unwrap().send(std::mem::take(out)).expect("GS thread stopped");
            self.stats.wait_ns += t.elapsed().as_nanos() as u64;
            self.stats.chunks += 1;
        }
        fn download(&mut self) -> Vec<u64> {
            loop {
                if let Reply::Download(d) = self.recv() {
                    return d;
                }
            }
        }
        fn frame(&mut self, out: &mut Vec<u8>) -> Option<(u32, u32)> {
            self.sent += 1;
            if self.sync {
                loop {
                    if let Reply::Frame(n, Some((w, h, fb))) = self.recv() {
                        if n == self.sent {
                            *out = fb;
                            return Some((w, h));
                        }
                    }
                }
            }
            while let Ok(r) = self.rx.try_recv() {
                if let Reply::Frame(n, _) = r {
                    self.done = n;
                }
            }
            while self.sent > self.done + self.ahead {
                self.recv();
            }
            None
        }
        fn finish(mut self: Box<Self>) -> Option<GsBack> {
            drop(self.tx.take());
            let (back, busy) = self.handle.take()?.join().ok()?;
            self.stats.busy_ns = busy;
            THREAD_LAST.with(|s| s.set(self.stats));
            Some(back)
        }
    }

    thread_local! {
        /// Stats of the last finished `ThreadLink` on this thread (tools).
        pub static THREAD_LAST: std::cell::Cell<ThreadStats> = std::cell::Cell::new(ThreadStats::default());
    }

    /// Stats of the last `ThreadLink` finished on this thread.
    pub fn last_stats() -> ThreadStats {
        THREAD_LAST.with(|s| s.get())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use thread::last_stats as thread_last_stats;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::System;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn qw(out: &mut Vec<u8>, lo: u64, hi: u64) {
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }

    fn tag(nloop: u64, flg: u64, nreg: u64, regs: u64) -> (u64, u64) {
        (nloop | (flg << 58) | ((nreg & 15) << 60), regs)
    }

    /// Random packets for one path: PACKED with A+D writes to the registers the front end
    /// watches (and others), PACKED without A+D, REGLIST with odd register counts, IMAGE.
    fn packets(rng: &mut Rng, n: usize) -> Vec<Vec<u8>> {
        let mut all = Vec::new();
        for _ in 0..n {
            let mut out = Vec::new();
            match rng.below(5) {
                0 | 1 => {
                    let nl = rng.below(6);
                    let nreg = 1 + rng.below(3);
                    let mut regs = 0u64;
                    for k in 0..nreg {
                        let d = [0xE, 0x1, 0x5, 0xE][rng.below(4) as usize];
                        regs |= d << (4 * k);
                    }
                    let (lo, hi) = tag(nl, 0, nreg, regs);
                    qw(&mut out, lo, hi);
                    for _ in 0..nl * nreg {
                        let reg = [0x50, 0x51, 0x52, 0x53, 0x60, 0x61, 0x62, 0x00, 0x3F][rng.below(9) as usize];
                        let v = match reg {
                            0x50 => rng.next() & !(0xFFu64 << 56) | ([0u64, 1, 2, 0x13, 0x14, 0x30][rng.below(6) as usize] << 56) | ([0u64, 1, 2, 0x13, 0x14][rng.below(5) as usize] << 24),
                            0x51 => rng.next() & 0x07FF_07FF_07FF_07FF,
                            0x52 => (rng.below(40)) | (rng.below(40) << 32),
                            // TRXDIR: mostly local->host (to exercise downloads), some other dirs.
                            0x53 => [1u64, 1, 0, 2, 3][rng.below(5) as usize],
                            _ => rng.next(),
                        };
                        qw(&mut out, v, reg | (rng.next() & !0xFF) & 0xFFFF_FFFF_0000_0000);
                    }
                }
                2 => {
                    let nl = rng.below(5);
                    let (lo, hi) = tag(nl, 0, 2, 0x51);
                    qw(&mut out, lo, hi);
                    for _ in 0..nl * 2 {
                        qw(&mut out, rng.next(), rng.next());
                    }
                }
                3 => {
                    let nl = rng.below(5);
                    let nreg = 1 + rng.below(5);
                    let (lo, hi) = tag(nl, 1, nreg, 0x0102030405);
                    qw(&mut out, lo, hi);
                    for _ in 0..(nl * nreg).div_ceil(2) {
                        qw(&mut out, rng.next(), rng.next());
                    }
                }
                _ => {
                    let nl = rng.below(4);
                    let (lo, hi) = tag(nl, 2 + rng.below(2), 0, 0);
                    qw(&mut out, lo, hi);
                    for _ in 0..nl {
                        qw(&mut out, rng.next(), rng.next());
                    }
                }
            }
            all.push(out);
        }
        all
    }

    /// Observable state of a GS (what the emulated machine can read).
    fn observe(g: &mut Gs) -> (u64, u64, u64, bool, u32, u32) {
        (g.read_priv(0x1200_1000), g.read_priv(0x1200_1080), g.read_priv(0x1200_1040), g.take_irq(), g.download_available(), g.dl.left())
    }

    /// The front end's walker sees exactly what the full GS sees, packet split points, path
    /// interleaving, XGKICK restarts (also after truncated kicks) and CSR resets included;
    /// local->host data arrives through the stream.
    #[test]
    fn front_matches_full_gs_on_random_packets() {
        let mut total_xfers = 0;
        for seed in 1..40u64 {
            let mut rng = Rng(seed * 0x9E37_79B9_7F4A_7C15);
            let mut full = Gs::new();
            let mut front = Gs::new();
            front.set_remote(Some(LoopLink::new()));
            for g in [&mut full, &mut front] {
                g.write_priv(0x1200_1010, 0); // IMR: everything unmasked
                g.write_priv(0x1200_1040, 1); // BUSDIR: GS -> host
            }
            // Per path: the packets, their concatenation and the packet start offsets.
            let mut streams = vec![(Vec::new(), Vec::new()); 4];
            let mut kicks: Vec<Vec<u8>> = Vec::new();
            for (p, s) in streams.iter_mut().enumerate().skip(1) {
                for pk in packets(&mut rng, 40) {
                    if p == 1 {
                        kicks.push(pk);
                    } else {
                        s.1.push(s.0.len());
                        s.0.extend_from_slice(&pk);
                    }
                }
            }
            let mut pos = [0usize; 4];
            let mut steps = 0;
            while !kicks.is_empty() || (2..4).any(|p| pos[p] < streams[p].0.len()) {
                let path = 1 + rng.below(3) as usize;
                if path == 1 {
                    let Some(mut k) = kicks.pop() else { continue };
                    if rng.below(6) == 0 && k.len() > 32 {
                        // A kick whose data ends before the packet does.
                        k.truncate(16 * (1 + rng.below((k.len() / 16 - 1) as u64) as usize));
                    }
                    full.gif_transfer_path(1, &k);
                    front.gif_transfer_path(1, &k);
                } else {
                    let s = &streams[path].0;
                    if pos[path] >= s.len() {
                        continue;
                    }
                    let n = (16 * (1 + rng.below(12)) as usize).min(s.len() - pos[path]);
                    let chunk = &s[pos[path]..pos[path] + n];
                    pos[path] += n;
                    full.gif_transfer_path(path, chunk);
                    front.gif_transfer_path(path, chunk);
                }
                if rng.below(10) == 0 {
                    let reset = rng.below(4) == 0;
                    let v = if reset { 0x200 } else { 3 };
                    full.write_priv(0x1200_1000, v);
                    front.write_priv(0x1200_1000, v);
                    if reset {
                        // Senders restart at a packet boundary after a GS reset.
                        for p in 2..4 {
                            pos[p] = streams[p].1.iter().copied().find(|&b| b >= pos[p]).unwrap_or(streams[p].0.len());
                        }
                    }
                }
                // Between slices: the front end resolves a waiting download.
                assert!(!front.must_yield());
                assert_eq!(observe(&mut full), observe(&mut front), "seed {seed} step {steps}");
                // Read some of the local->host data through the FIFO.
                for _ in 0..rng.below(3) {
                    assert_eq!(full.download_read(), front.download_read(), "seed {seed} step {steps} data");
                }
                assert!(!front.download_waiting());
                steps += 1;
            }
            total_xfers += full.stats[crate::gs::STAT_IMAGE_XFERS];
            assert_eq!(full.stats[crate::gs::STAT_IMAGE_XFERS], front.stats[crate::gs::STAT_IMAGE_XFERS]);
            let back = front.remote_finish().unwrap();
            assert_eq!(back.gs.vram, full.vram, "seed {seed}: back end VRAM");
        }
        assert!(total_xfers > 200, "{total_xfers} transfers");
    }

    #[test]
    fn download_size_formula() {
        let mut g = Gs::new();
        for (psm, w, h) in [(0u32, 3u32, 1u32), (1, 5, 3), (2, 7, 7), (0x13, 9, 1), (0x14, 3, 3), (0x14, 1, 1), (0, 0, 4)] {
            g.bitbltbuf = (psm as u64) << 24;
            g.trxreg = w as u64 | (h as u64) << 32;
            g.trxdir = 1;
            g.trx_start();
            assert_eq!(g.dl.left() as usize * 2, download_words(psm, w, h), "psm {psm:x} {w}x{h}");
        }
    }

    pub(crate) fn run_frames(sys: &mut System, frames: u32) -> (Vec<u64>, Vec<u64>) {
        let mut st = Vec::new();
        let mut fb = Vec::new();
        for _ in 0..frames {
            sys.run_frame();
            assert!(!sys.bus.gs.must_yield());
            st.push(sys.state_hash());
            fb.push(crate::gs::replay::fb_hash(sys.fb_width, sys.fb_height, &sys.fb));
        }
        (st, fb)
    }

    /// Demo ELF: direct GS == through the stream in-process == back end on a thread (state
    /// hashes every frame; picture hashes every frame for the synchronous links, from the
    /// back end's per-frame list for the pipelined one).
    #[test]
    fn demo_direct_loop_thread_identical() {
        let elf = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/web/demo.elf")).expect("web/demo.elf");
        let boot = |link: Option<Box<dyn GsLink>>| {
            let mut s = System::new();
            if let Some(l) = link {
                s.bus.gs.set_remote(Some(l));
            }
            s.load_elf(&elf).unwrap();
            s
        };
        let (st0, fb0) = run_frames(&mut boot(None), 90);
        let (st1, fb1) = run_frames(&mut boot(Some(LoopLink::new())), 90);
        assert_eq!(st0, st1);
        assert_eq!(fb0, fb1);
        let (st2, fb2) = run_frames(&mut boot(Some(ThreadLink::spawn(true, 0, false))), 90);
        assert_eq!(st0, st2);
        assert_eq!(fb0, fb2);
        let mut s = boot(Some(ThreadLink::spawn(false, 1, true)));
        let (st3, _) = run_frames(&mut s, 90);
        let back = s.bus.gs.remote_finish().unwrap();
        assert_eq!(st0, st3);
        assert_eq!(fb0, back.hashes.unwrap());
    }

    /// The local->host test program (several transfers per frame, partial reads, FIFO and DMA
    /// readers) through a threaded back end: same bytes, output and state as the full GS.
    #[test]
    fn readback_program_threaded() {
        use crate::gs::readtest::build;
        let (elf, steps) = build();
        let mut a = System::new();
        a.load_elf(&elf).unwrap();
        let mut b = System::new();
        b.bus.gs.set_remote(Some(ThreadLink::spawn(false, 1, false)));
        b.load_elf(&elf).unwrap();
        for _ in 0..30 {
            a.run_frame();
            b.run_frame();
            assert_eq!(a.state_hash(), b.state_hash());
        }
        assert_eq!(b.bus.gs.remote_stats().unwrap().downloads as usize, steps.len());
        assert_eq!(a.bus.tty, b.bus.tty);
    }

    /// A GS dump replayed directly and through the stream on a thread (random chunking) gives
    /// the same pictures.
    #[test]
    fn dump_replay_through_stream() {
        let elf = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/web/demo.elf")).expect("web/demo.elf");
        let mut s = System::new();
        s.bus.gs.rec = Some(Vec::new());
        s.load_elf(&elf).unwrap();
        for _ in 0..60 {
            s.run_frame();
        }
        let dump = s.bus.gs.rec.take().unwrap();
        let mut gs = Gs::new();
        let (mut pos, mut out, mut want) = (0, Vec::new(), Vec::new());
        while let Some((w, h)) = crate::gs::replay::replay_frame(&mut gs, &dump, &mut pos, &mut out) {
            want.push(crate::gs::replay::fb_hash(w, h, &out));
        }
        assert_eq!(want.len(), 60);
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let t = std::thread::spawn(move || {
            let mut back = GsBack::new();
            back.hashes = Some(Vec::new());
            for c in rx {
                back.feed(&c);
                while back.run() != B_IDLE {}
            }
            back
        });
        let mut rng = Rng(77);
        let mut p = 0;
        while p < dump.len() {
            let n = (1 + rng.below(70_000) as usize).min(dump.len() - p);
            tx.send(dump[p..p + n].to_vec()).unwrap();
            p += n;
        }
        drop(tx);
        let back = t.join().unwrap();
        assert_eq!(back.hashes.unwrap(), want);
        assert_eq!(back.gs.vram, gs.vram);
    }

    /// BIOS (skipped without a local image; slow): direct vs threaded back end, every frame's
    /// state hash and picture hash.
    #[test]
    #[ignore]
    fn bios_direct_vs_threaded() {
        let path = std::env::var("PS2_BIOS").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/scph77004-eu.bin").into());
        let Ok(data) = std::fs::read(path) else { return };
        let frames = std::env::var("PS2_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(800);
        let mut a = System::new();
        a.boot_bios(&data);
        let (st0, fb0) = run_frames(&mut a, frames);
        let mut b = System::new();
        b.bus.gs.set_remote(Some(ThreadLink::spawn(false, 1, true)));
        b.boot_bios(&data);
        let (st1, _) = run_frames(&mut b, frames);
        let stats = b.bus.gs.remote_stats().unwrap();
        let back = b.bus.gs.remote_finish().unwrap();
        assert_eq!(st0, st1);
        assert_eq!(fb0, back.hashes.unwrap());
        eprintln!("{stats:?}");
    }
}
