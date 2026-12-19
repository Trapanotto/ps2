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

    #[inline(always)]
    fn trx_put(&mut self, v: u32) {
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
    pub(super) fn trx_write(&mut self, d: u64) {
        if !self.trx.active {
            return;
        }
        if self.gpu.is_some() {
            // Recorded for the GPU and also written to the CPU-side VRAM below, so the
            // software renderer can take over after a GPU device loss.
            self.gpu_trx_write(d);
            self.trx.active = true;
        }
        match bits_per_pixel(self.trx.psm) {
            32 => {
                self.trx_put(d as u32);
                self.trx_put((d >> 32) as u32);
            }
            16 => {
                for k in 0..4 {
                    self.trx_put(((d >> (k * 16)) & 0xFFFF) as u32);
                }
            }
            8 => {
                for k in 0..8 {
                    self.trx_put(((d >> (k * 8)) & 0xFF) as u32);
                }
            }
            4 => {
                for k in 0..16 {
                    self.trx_put(((d >> (k * 4)) & 0xF) as u32);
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
                        self.trx_put(v);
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
}

crate::savestate::snap_struct!(Download { data, pos, waiting, event });
