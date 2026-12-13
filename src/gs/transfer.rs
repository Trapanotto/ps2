//! Local memory transfers: host->local (HWREG / IMAGE data), local->local. Local->host is a
//! stub (the transfer is accepted but produces no data).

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
            }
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
