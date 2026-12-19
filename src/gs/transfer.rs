//! Local memory transfers: host->local (HWREG / IMAGE data), local->local and local->host.
//!
//! Local->host (TRXDIR = 1): the rectangle is packed exactly like host->local data (32/24/16/8/4
//! bits per pixel, little-endian, padded with zeros to a whole quadword) at the moment TRXDIR is
//! written, i.e. after every earlier drawing and transfer. The host reads it quadword by
//! quadword through the VIF1 FIFO (EE reads of 0x10005000 or DMA channel 1 with CHCR.DIR = 0)
//! while BUSDIR = 1. Unread data is dropped by the next TRXDIR write or a CSR reset.
//! With the WebGPU renderer the data is packed when the GPU pages arrive (`readback_done`); the
//! core yields before anyone can read it.

use super::vram::*;
use super::Gs;

#[derive(Clone, Copy)]
pub(super) struct Trx {
    pub active: bool,
    pub swz: &'static Swizzle,
    pub bp: u32,
    pub bw: u32,
    pub psm: u32,
    pub sx: u32,
    pub sy: u32,
    pub w: u32,
    pub h: u32,
    pub x: u32,
    pub y: u32,
    /// Partial pixel bytes (PSMCT24 pixels straddle 64-bit words).
    pub carry: u32,
    pub ncarry: u32,
}

impl Default for Trx {
    fn default() -> Self {
        Self {
            active: false,
            swz: swizzle(PSMCT32),
            bp: 0,
            bw: 0,
            psm: 0,
            sx: 0,
            sy: 0,
            w: 0,
            h: 0,
            x: 0,
            y: 0,
            carry: 0,
            ncarry: 0,
        }
    }
}

/// Pending local->host data.
#[derive(Clone, Default)]
pub(crate) struct Download {
    /// Packed data, two u64 per quadword.
    data: Vec<u64>,
    /// Next u64 to hand out.
    pos: usize,
    /// Transfer parameters (psm, bp, bw, sx, sy, w, h) while the GPU pages are on their way.
    waiting: Option<[u32; 7]>,
    /// Set when a transfer starts or BUSDIR changes: the bus ends the EE slice and lets a
    /// waiting VIF1 DMA run (`Bus` takes it via `Gs::take_download_event`).
    pub event: bool,
}

impl Download {
    /// Data waiting to be read (or still coming from the GPU).
    pub fn pending(&self) -> bool {
        self.waiting.is_some() || self.pos < self.data.len()
    }

    /// Quadwords not yet read (0 while the GPU data is outstanding).
    pub fn left(&self) -> u32 {
        ((self.data.len() - self.pos) / 2) as u32
    }
}

impl Gs {
    /// TRXDIR written: start the transfer it describes.
    pub(super) fn trx_start(&mut self) {
        self.stats[super::STAT_IMAGE_XFERS] += 1;
        let bb = self.bitbltbuf;
        let pos = self.trxpos;
        let w = (self.trxreg & 0xFFF) as u32;
        let h = ((self.trxreg >> 32) & 0xFFF) as u32;
        self.trx.active = false;
        match self.trxdir & 3 {
            0 => {
                let psm = ((bb >> 56) & 0x3F) as u32;
                self.trx = Trx {
                    active: w != 0 && h != 0,
                    swz: swizzle(psm),
                    bp: ((bb >> 32) & 0x3FFF) as u32,
                    bw: ((bb >> 48) & 0x3F) as u32,
                    psm,
                    sx: ((pos >> 32) & 0x7FF) as u32,
                    sy: ((pos >> 48) & 0x7FF) as u32,
                    w,
                    h,
                    x: 0,
                    y: 0,
                    carry: 0,
                    ncarry: 0,
                };
                if self.gpu.is_some() {
                    self.gpu_trx_begin();
                }
            }
            1 => {
                let sbp = (bb & 0x3FFF) as u32;
                let sbw = ((bb >> 16) & 0x3F) as u32;
                let spsm = ((bb >> 24) & 0x3F) as u32;
                let ssx = (pos & 0x7FF) as u32;
                let ssy = ((pos >> 16) & 0x7FF) as u32;
                let p = [spsm, sbp, sbw, ssx, ssy, w, h];
                self.dl = Download { event: true, ..Download::default() };
                if self.gpu.is_some() && w != 0 && h != 0 {
                    self.dl.waiting = Some(p);
                    self.gpu_readback_request();
                } else {
                    self.pack_download(p);
                }
            }
            2 if self.gpu.is_some() => self.gpu_copy(),
            2 => {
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
                let dir = ((pos >> 59) & 3) as u32;
                let vram = &mut self.vram[..];
                let dswz = swizzle(dpsm);
                for j in 0..h {
                    let yy = if dir & 1 != 0 { h - 1 - j } else { j };
                    for i in 0..w {
                        let xx = if dir & 2 != 0 { w - 1 - i } else { i };
                        let v = read_pixel(vram, spsm, sbp, sbw, ssx + xx, ssy + yy);
                        let a = dswz.addr(dbp, dbw, dsx + xx, dsy + yy);
                        write_at(vram, dpsm, a, v);
                        self.texcache.mark_page(dswz.page_of(a));
                    }
                }
            }
            _ => {}
        }
    }

    /// 64 bits of host->local transfer data (HWREG write).
    pub(super) fn trx_write(&mut self, d: u64) {
        #[cfg(test)]
        if self.use_ref {
            return self.trx_write_ref(d);
        }
        self.trx_data(&d.to_le_bytes());
    }

    /// Host->local data for the transfer in progress: `data` is a whole number of 64-bit words
    /// (HWREG writes or IMAGE quadwords). Words after the last pixel of the rectangle are
    /// dropped. Equivalent to feeding `trx_write_ref` one word at a time.
    pub(super) fn trx_data(&mut self, data: &[u8]) {
        if !self.trx.active || data.len() < 8 {
            return;
        }
        let t = self.trx;
        let bpp = bits_per_pixel(t.psm);
        let total = t.w as u64 * t.h as u64;
        let done = t.y as u64 * t.w as u64 + t.x as u64;
        let bits = (total - done) * bpp as u64 - t.ncarry as u64 * 8;
        let n = ((bits + 63) / 64).min((data.len() / 8) as u64) as usize;
        let data = &data[..n * 8];
        if self.gpu.is_some() {
            // Recorded for the GPU and also written to the CPU-side VRAM below, so the
            // software renderer can take over after a GPU device loss.
            self.gpu_trx_data(data);
        }
        if bpp == 24 {
            // 3-byte pixels straddle 64-bit words: assemble them first.
            let mut px: Vec<u32> = Vec::with_capacity(data.len() / 3 + 2);
            let (mut carry, mut nc) = (t.carry, t.ncarry);
            let mut rest = data;
            // Finish a pixel left over from the previous call byte-wise.
            while nc != 0 && !rest.is_empty() {
                carry |= (rest[0] as u32) << (nc * 8);
                nc += 1;
                rest = &rest[1..];
                if nc == 3 {
                    px.push(carry);
                    carry = 0;
                    nc = 0;
                }
            }
            // 24 bytes are 8 pixels.
            let mut groups = rest.chunks_exact(24);
            for c in &mut groups {
                for k in 0..8 {
                    px.push(c[3 * k] as u32 | (c[3 * k + 1] as u32) << 8 | (c[3 * k + 2] as u32) << 16);
                }
            }
            for &b in groups.remainder() {
                carry |= (b as u32) << (nc * 8);
                nc += 1;
                if nc == 3 {
                    px.push(carry);
                    carry = 0;
                    nc = 0;
                }
            }
            self.trx.carry = carry;
            self.trx.ncarry = nc;
            let k = px.len().min((total - done) as usize);
            self.trx_pixels(Src::Px(&px[..k]), k);
        } else {
            let k = (data.len() * 8 / bpp as usize).min((total - done) as usize);
            self.trx_pixels(Src::Bytes(data, bpp), k);
        }
    }

    /// Write `npx` pixels from `src` into the rectangle, continuing at the current position.
    fn trx_pixels(&mut self, src: Src, npx: usize) {
        let mut t = self.trx;
        let psm = t.psm;
        let swz = t.swz;
        let (pw, _) = swz.page_size();
        let vram: &mut [u32; VRAM_WORDS] = (&mut self.vram[..]).try_into().unwrap();
        let mut buf = [0u32; 128];
        let mut pi = 0usize;
        while pi < npx {
            let ya = (t.sy + t.y) & 0x7FF;
            let row = swz.row(t.bp, t.bw, ya);
            // One pixel row of the rectangle, split at page boundaries.
            let mut left = (t.w - t.x).min((npx - pi) as u32);
            while left > 0 {
                let xa = (t.sx + t.x) & 0x7FF;
                let k = left.min(pw - (xa & (pw - 1))) as usize;
                let px = src.fill(pi, k, &mut buf);
                let (lo, hi) = write_chunk(vram, psm, &row, xa, px);
                self.texcache.mark_page(swz.page_of(lo));
                self.texcache.mark_page(swz.page_of(hi));
                pi += k;
                t.x += k as u32;
                left -= k as u32;
            }
            if t.x >= t.w {
                t.x = 0;
                t.y += 1;
            }
        }
        if t.y >= t.h {
            t.active = false;
        }
        self.trx = t;
    }
}

/// Pixel source of a transfer chunk.
enum Src<'a> {
    /// Packed little-endian pixels of 32, 16, 8 or 4 bits.
    Bytes(&'a [u8], u32),
    /// Already assembled pixels (PSMCT24).
    Px(&'a [u32]),
}

impl<'a> Src<'a> {
    /// Pixels `i..i + k` as u32 values (`buf` is scratch space for the decoded ones).
    #[inline(always)]
    fn fill<'b>(&'b self, i: usize, k: usize, buf: &'b mut [u32; 128]) -> &'b [u32] {
        match *self {
            Src::Px(p) => &p[i..i + k],
            Src::Bytes(b, bpp) => {
                let out = &mut buf[..k];
                match bpp {
                    32 => {
                        for (o, c) in out.iter_mut().zip(b[i * 4..(i + k) * 4].chunks_exact(4)) {
                            *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        }
                    }
                    16 => {
                        for (o, c) in out.iter_mut().zip(b[i * 2..(i + k) * 2].chunks_exact(2)) {
                            *o = u16::from_le_bytes([c[0], c[1]]) as u32;
                        }
                    }
                    8 => {
                        for (o, &c) in out.iter_mut().zip(&b[i..i + k]) {
                            *o = c as u32;
                        }
                    }
                    _ => {
                        for (j, o) in out.iter_mut().enumerate() {
                            *o = ((b[(i + j) >> 1] >> (((i + j) & 1) * 4)) & 0xF) as u32;
                        }
                    }
                }
                out
            }
        }
    }
}

/// Write `px` into one row of local memory starting at (masked) x `xa`; the pixels stay inside
/// one page column. Returns the lowest and highest unit address written.
#[inline(always)]
fn write_chunk(m: &mut [u32; VRAM_WORDS], psm: u32, row: &RowAddr, xa: u32, px: &[u32]) -> (u32, u32) {
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    // Sub-word formats: `$at` addresses units, `$f(word index, unit address, pixel)` stores.
    macro_rules! each {
        ($at:expr, $f:expr) => {{
            for (i, &v) in px.iter().enumerate() {
                let a = $at(xa + i as u32);
                lo = lo.min(a);
                hi = hi.max(a);
                $f(a, v);
            }
        }};
    }
    const WM: usize = VRAM_WORDS - 1;
    match psm {
        PSMCT24 | PSMZ24 => words8(m, row, xa, px, &mut lo, &mut hi, |old, v| (old & 0xFF00_0000) | (v & 0xFF_FFFF)),
        PSMT8H => words8(m, row, xa, px, &mut lo, &mut hi, |old, v| (old & 0x00FF_FFFF) | (v << 24)),
        PSMT4HL => words8(m, row, xa, px, &mut lo, &mut hi, |old, v| (old & 0xF0FF_FFFF) | ((v & 0xF) << 24)),
        PSMT4HH => words8(m, row, xa, px, &mut lo, &mut hi, |old, v| (old & 0x0FFF_FFFF) | ((v & 0xF) << 28)),
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => each!(|x| row.at_g::<6, 7>(x), |a: u32, v: u32| {
            let w = &mut m[(a >> 1) as usize & WM];
            let s = (a & 1) << 4;
            *w = (*w & !(0xFFFF << s)) | ((v & 0xFFFF) << s);
        }),
        PSMT8 => each!(|x| row.at_g::<7, 8>(x), |a: u32, v: u32| {
            let w = &mut m[(a >> 2) as usize & WM];
            let s = (a & 3) << 3;
            *w = (*w & !(0xFF << s)) | ((v & 0xFF) << s);
        }),
        PSMT4 => each!(|x| row.at_g::<7, 9>(x), |a: u32, v: u32| {
            let w = &mut m[(a >> 3) as usize & WM];
            let s = (a & 7) << 2;
            *w = (*w & !(0xF << s)) | ((v & 0xF) << s);
        }),
        _ => words8(m, row, xa, px, &mut lo, &mut hi, |_, v| v),
    }
    (lo, hi)
}

/// Word-unit formats (the 32-bit layouts and the formats that own part of a word).
/// A pixel row of an 8x8 block is 8 words in 4 adjacent pairs, 4 words apart (words 0, 4, 8, 12
/// from the row start), and a block never straddles a page, so whole aligned 8-pixel groups need
/// a single address computation. `f(old word, pixel)` gives the new word.
#[inline(always)]
fn words8<F: Fn(u32, u32) -> u32>(
    m: &mut [u32; VRAM_WORDS],
    row: &RowAddr,
    xa: u32,
    px: &[u32],
    lo: &mut u32,
    hi: &mut u32,
    f: F,
) {
    const WM: usize = VRAM_WORDS - 1;
    let n = px.len();
    let mut i = 0usize;
    while i < n && (xa + i as u32) & 7 != 0 {
        let a = row.at32(xa + i as u32);
        let w = &mut m[a as usize & WM];
        *w = f(*w, px[i]);
        *lo = (*lo).min(a);
        *hi = (*hi).max(a);
        i += 1;
    }
    while i + 8 <= n {
        let a = row.at32(xa + i as u32);
        let d: &mut [u32; 14] = (&mut m[a as usize..a as usize + 14]).try_into().unwrap();
        let s: &[u32; 8] = px[i..i + 8].try_into().unwrap();
        for (k, &o) in [0usize, 1, 4, 5, 8, 9, 12, 13].iter().enumerate() {
            d[o] = f(d[o], s[k]);
        }
        *lo = (*lo).min(a);
        *hi = (*hi).max(a);
        i += 8;
    }
    while i < n {
        let a = row.at32(xa + i as u32);
        let w = &mut m[a as usize & WM];
        *w = f(*w, px[i]);
        *lo = (*lo).min(a);
        *hi = (*hi).max(a);
        i += 1;
    }
}

/// Reference implementation: one pixel at a time through `Swizzle::addr`.
#[cfg(test)]
impl Gs {
    #[inline(always)]
    fn trx_put_ref(&mut self, v: u32) {
        let t = &mut self.trx;
        if !t.active {
            return;
        }
        let a = t.swz.addr(t.bp, t.bw, t.sx + t.x, t.sy + t.y);
        write_at(&mut self.vram, t.psm, a, v);
        self.texcache.mark_page(t.swz.page_of(a));
        t.x += 1;
        if t.x >= t.w {
            t.x = 0;
            t.y += 1;
            if t.y >= t.h {
                t.active = false;
            }
        }
    }

    /// 64 bits of host->local transfer data (HWREG write or half an IMAGE qword).
    pub(super) fn trx_write_ref(&mut self, d: u64) {
        if !self.trx.active {
            return;
        }
        if self.gpu.is_some() {
            // Recorded for the GPU and also written to the CPU-side VRAM below, so the
            // software renderer can take over after a GPU device loss.
            self.gpu_trx_write_ref(d);
            self.trx.active = true;
        }
        match bits_per_pixel(self.trx.psm) {
            32 => {
                self.trx_put_ref(d as u32);
                self.trx_put_ref((d >> 32) as u32);
            }
            16 => {
                for k in 0..4 {
                    self.trx_put_ref(((d >> (k * 16)) & 0xFFFF) as u32);
                }
            }
            8 => {
                for k in 0..8 {
                    self.trx_put_ref(((d >> (k * 8)) & 0xFF) as u32);
                }
            }
            4 => {
                for k in 0..16 {
                    self.trx_put_ref(((d >> (k * 4)) & 0xF) as u32);
                }
            }
            _ => {
                for k in 0..8 {
                    let b = ((d >> (k * 8)) & 0xFF) as u32;
                    self.trx.carry |= b << (self.trx.ncarry * 8);
                    self.trx.ncarry += 1;
                    if self.trx.ncarry == 3 {
                        let v = self.trx.carry;
                        self.trx.carry = 0;
                        self.trx.ncarry = 0;
                        self.trx_put_ref(v);
                    }
                }
            }
        }
    }
}


impl Gs {
    /// Pack the local->host rectangle `p` = [psm, bp, bw, sx, sy, w, h] from `vram`.
    pub(super) fn pack_download(&mut self, p: [u32; 7]) {
        let [psm, bp, bw, sx, sy, w, h] = p;
        let bpp = bits_per_pixel(psm);
        let mask = if bpp == 32 { u32::MAX } else { (1u32 << bpp) - 1 };
        let mut data = std::mem::take(&mut self.dl.data);
        data.clear();
        let mut acc: u128 = 0;
        let mut nbits = 0;
        for y in 0..h {
            for x in 0..w {
                // Coordinates wrap at 2048 like the GS address counters.
                let v = read_pixel(&self.vram, psm, bp, bw, (sx + x) & 2047, (sy + y) & 2047) & mask;
                acc |= (v as u128) << nbits;
                nbits += bpp;
                if nbits >= 64 {
                    data.push(acc as u64);
                    acc >>= 64;
                    nbits -= 64;
                }
            }
        }
        if nbits > 0 {
            data.push(acc as u64);
        }
        if data.len() % 2 != 0 {
            data.push(0);
        }
        self.dl.data = data;
        self.dl.pos = 0;
        self.dl.waiting = None;
    }

    /// GPU pages for a waiting local->host transfer have been copied into `vram`.
    pub(super) fn download_ready(&mut self) {
        if let Some(p) = self.dl.waiting {
            self.pack_download(p);
        }
    }

    /// Quadwords the host can read now through the VIF1 FIFO (BUSDIR must point GS -> host).
    pub fn download_available(&self) -> u32 {
        if self.busdir & 1 == 0 {
            0
        } else {
            self.dl.left()
        }
    }

    /// Read one quadword of local->host data (0 if none is available).
    pub fn download_read(&mut self) -> u128 {
        if self.download_available() == 0 {
            return 0;
        }
        let d = &mut self.dl;
        let v = d.data[d.pos] as u128 | (d.data[d.pos + 1] as u128) << 64;
        d.pos += 2;
        v
    }

    /// True once after a local->host transfer started or BUSDIR changed.
    pub fn take_download_event(&mut self) -> bool {
        std::mem::take(&mut self.dl.event)
    }

    // ---- split GS (see the stream module) ----

    /// Front end: TRXDIR = 1 written. Same bookkeeping as `trx_start` with the WebGPU recorder:
    /// the data is outstanding (`waiting`, the FIFO reads empty) until the back end delivers it.
    pub(super) fn trx_start_remote(&mut self) {
        let bb = self.bitbltbuf;
        let pos = self.trxpos;
        let w = (self.trxreg & 0xFFF) as u32;
        let h = ((self.trxreg >> 32) & 0xFFF) as u32;
        let p = [((bb >> 24) & 0x3F) as u32, (bb & 0x3FFF) as u32, ((bb >> 16) & 0x3F) as u32, (pos & 0x7FF) as u32, ((pos >> 16) & 0x7FF) as u32, w, h];
        self.dl = Download { event: true, ..Download::default() };
        if w != 0 && h != 0 {
            self.dl.waiting = Some(p);
        }
    }

    /// Front end: a local->host transfer waits for its data from the back end.
    pub(super) fn download_waiting(&self) -> bool {
        self.dl.waiting.is_some()
    }

    /// Front end: the back end's packed data for the waiting transfer.
    pub(super) fn download_deliver(&mut self, data: Vec<u64>) {
        if self.dl.waiting.take().is_some() {
            self.dl.data = data;
            self.dl.pos = 0;
        }
    }

    /// Back end: the packed data of the last local->host transfer (nothing is read here).
    pub(super) fn download_snapshot(&self) -> &[u64] {
        &self.dl.data
    }
}

crate::savestate::snap_struct!(Download { data, pos, waiting, event });
