//! General register writes (A+D / REGLIST / PACKED targets) and CLUT loading.

use super::vram::*;
use super::{Gs, CSR_FINISH, CSR_SIGNAL};

/// Expand a 16-bit texel / CLUT entry to RGBA32 using TEXA.
#[inline(always)]
pub(super) fn expand16(c: u32, ta0: u32, ta1: u32, aem: bool) -> u32 {
    let rgb = ((c & 0x1F) << 3) | (((c >> 5) & 0x1F) << 11) | (((c >> 10) & 0x1F) << 19);
    let a = if c & 0x8000 != 0 {
        ta1
    } else if aem && c == 0 {
        0
    } else {
        ta0
    };
    rgb | (a << 24)
}

/// CSM1 CLUT entry -> position in the 16x16 CLUT rectangle (bits 3 and 4 swapped).
#[inline(always)]
pub(super) fn csm1_swap(i: u32) -> u32 {
    (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1)
}

impl Gs {
    pub(crate) fn write_reg(&mut self, reg: u8, v: u64) {
        match reg {
            0x00 => {
                self.prim = v & 0x7FF;
                self.vcount = 0;
            }
            0x01 => {
                self.rgba = [v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8];
                self.q = f32::from_bits((v >> 32) as u32);
            }
            0x02 => {
                self.s = f32::from_bits(v as u32);
                self.t = f32::from_bits((v >> 32) as u32);
            }
            0x03 => {
                self.u = (v & 0x3FFF) as u32;
                self.v = ((v >> 16) & 0x3FFF) as u32;
            }
            0x04 | 0x0C => self.vertex_kick(
                (v & 0xFFFF) as u32,
                ((v >> 16) & 0xFFFF) as u32,
                ((v >> 32) & 0xFF_FFFF) as u32,
                Some((v >> 56) as u8),
                reg == 0x04,
            ),
            0x05 | 0x0D => self.vertex_kick(
                (v & 0xFFFF) as u32,
                ((v >> 16) & 0xFFFF) as u32,
                (v >> 32) as u32,
                None,
                reg == 0x05,
            ),
            0x06 | 0x07 => self.write_tex0((reg - 0x06) as usize, v),
            0x08 | 0x09 => self.ctx[(reg - 0x08) as usize].clamp = v,
            0x0A => self.fog = (v >> 56) as u8,
            0x14 | 0x15 => self.ctx[(reg - 0x14) as usize].tex1 = v,
            0x16 | 0x17 => {
                let i = (reg - 0x16) as usize;
                let mask = (0x3Fu64 << 20) | (!0u64 << 37);
                let n = (self.ctx[i].tex0 & !mask) | (v & mask);
                self.write_tex0(i, n);
            }
            0x18 | 0x19 => self.ctx[(reg - 0x18) as usize].xyoffset = v,
            0x1A => self.prmodecont = v,
            0x1B => self.prmode = v,
            0x1C => self.texclut = v,
            0x22 => self.scanmsk = v,
            0x34 | 0x35 => self.ctx[(reg - 0x34) as usize].miptbp1 = v,
            0x36 | 0x37 => self.ctx[(reg - 0x36) as usize].miptbp2 = v,
            0x3B => {
                self.texa = v;
                self.pal_valid = false;
            }
            0x3D => self.fogcol = v,
            0x3F => {} // TEXFLUSH
            0x40 | 0x41 => self.ctx[(reg - 0x40) as usize].scissor = v,
            0x42 | 0x43 => self.ctx[(reg - 0x42) as usize].alpha = v,
            0x44 => self.dimx = v,
            0x45 => self.dthe = v,
            0x46 => self.colclamp = v,
            0x47 | 0x48 => self.ctx[(reg - 0x47) as usize].test = v,
            0x49 => self.pabe = v,
            0x4A | 0x4B => self.ctx[(reg - 0x4A) as usize].fba = v,
            0x4C | 0x4D => self.ctx[(reg - 0x4C) as usize].frame = v,
            0x4E | 0x4F => self.ctx[(reg - 0x4E) as usize].zbuf = v,
            0x50 => self.bitbltbuf = v,
            0x51 => self.trxpos = v,
            0x52 => self.trxreg = v,
            0x53 => {
                self.trxdir = v;
                self.trx_start();
            }
            0x54 => self.trx_write(v),
            0x60 => {
                let id = v & 0xFFFF_FFFF;
                let msk = v >> 32;
                let cur = self.siglblid & 0xFFFF_FFFF;
                self.siglblid = (self.siglblid & !0xFFFF_FFFF) | (cur & !msk) | (id & msk);
                self.raise(CSR_SIGNAL);
            }
            0x61 => self.raise(CSR_FINISH),
            0x62 => {
                let id = v & 0xFFFF_FFFF;
                let msk = v >> 32;
                let cur = self.siglblid >> 32;
                let n = (cur & !msk) | (id & msk);
                self.siglblid = (self.siglblid & 0xFFFF_FFFF) | (n << 32);
            }
            _ => {}
        }
    }

    fn write_tex0(&mut self, i: usize, v: u64) {
        self.ctx[i].tex0 = v;
        self.clut_load(v);
    }

    /// Evaluate TEX0.CLD and load the CLUT buffer from local memory if requested.
    fn clut_load(&mut self, tex0: u64) {
        let psm = ((tex0 >> 20) & 0x3F) as u32;
        if !is_indexed(psm) {
            return;
        }
        let cbp = ((tex0 >> 37) & 0x3FFF) as u32;
        let load = match (tex0 >> 61) & 7 {
            1 => true,
            2 => {
                self.cbp0 = cbp;
                true
            }
            3 => {
                self.cbp1 = cbp;
                true
            }
            4 => {
                let l = self.cbp0 != cbp;
                self.cbp0 = cbp;
                l
            }
            5 => {
                let l = self.cbp1 != cbp;
                self.cbp1 = cbp;
                l
            }
            _ => false,
        };
        if !load {
            return;
        }
        if self.gpu.is_some() {
            self.gpu_clut_load(tex0);
            // Also loaded below from the CPU-side VRAM (best effort mirror, so the software
            // renderer can take over after a GPU device loss).
        }
        let cpsm = ((tex0 >> 51) & 0xF) as u32;
        let csm = (tex0 >> 55) & 1;
        let csa = ((tex0 >> 56) & 0x1F) as u32;
        let eight = matches!(psm, PSMT8 | PSMT8H);
        let n: u32 = if eight { 256 } else { 16 };
        let ct32 = cpsm == PSMCT32 || cpsm == PSMCT24;
        let vram = &self.vram[..];
        if csm == 0 {
            for i in 0..n {
                let (x, y) = if eight {
                    let p = csm1_swap(i);
                    (p & 15, p >> 4)
                } else {
                    (i & 7, i >> 3)
                };
                if ct32 {
                    let c = read_pixel(vram, PSMCT32, cbp, 1, x, y);
                    let e = (((csa & 15) * 16 + i) & 0xFF) as usize;
                    self.clut[e] = c as u16;
                    self.clut[e + 256] = (c >> 16) as u16;
                } else {
                    let fmt = if cpsm == PSMCT16S { PSMCT16S } else { PSMCT16 };
                    let c = read_pixel(vram, fmt, cbp, 1, x, y);
                    self.clut[((csa * 16 + i) & 511) as usize] = c as u16;
                }
            }
        } else {
            // CSM2: a single CT16 row at (COU*16, COV) of a CBW-wide buffer.
            let cbw = (self.texclut & 0x3F) as u32;
            let cou = ((self.texclut >> 6) & 0x3F) as u32;
            let cov = ((self.texclut >> 12) & 0x3FF) as u32;
            for i in 0..n {
                let c = read_pixel(vram, PSMCT16, cbp, cbw, cou * 16 + i, cov);
                self.clut[((csa * 16 + i) & 511) as usize] = c as u16;
            }
        }
        self.pal_valid = false;
    }

    /// Resolve the CLUT into an RGBA32 palette for texture `tex0` (cached).
    pub(super) fn refresh_pal(&mut self, tex0: u64) {
        let psm = ((tex0 >> 20) & 0x3F) as u32;
        let cpsm = ((tex0 >> 51) & 0xF) as u32;
        let csa = ((tex0 >> 56) & 0x1F) as u32;
        let eight = matches!(psm, PSMT8 | PSMT8H);
        let key = cpsm | (csa << 4) | ((eight as u32) << 9);
        if self.pal_valid && self.pal_key == key {
            return;
        }
        let n: u32 = if eight { 256 } else { 16 };
        let ta0 = (self.texa & 0xFF) as u32;
        let aem = (self.texa >> 15) & 1 != 0;
        let ta1 = ((self.texa >> 32) & 0xFF) as u32;
        let ct32 = cpsm == PSMCT32 || cpsm == PSMCT24;
        for i in 0..n {
            self.pal[i as usize] = if ct32 {
                let e = (((csa & 15) * 16 + i) & 0xFF) as usize;
                self.clut[e] as u32 | ((self.clut[e + 256] as u32) << 16)
            } else {
                expand16(self.clut[((csa * 16 + i) & 511) as usize] as u32, ta0, ta1, aem)
            };
        }
        self.pal_valid = true;
        self.pal_key = key;
        self.texcache.pal_gen += 1;
    }
}
