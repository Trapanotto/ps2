//! GIFtag decoding: PACKED, REGLIST and IMAGE formats. State persists across `gif_transfer`
//! calls, so a packet may be split at any quadword boundary.

use super::Gs;

#[derive(Clone, Copy)]
pub(super) struct GifPath {
    /// Remaining loops of the current tag (0 = next qword is a GIFtag).
    pub nloop: u32,
    pub flg: u32,
    pub nreg: u32,
    pub regs: u64,
    pub reg_idx: u32,
    /// Internal Q latched by packed ST, consumed by packed RGBAQ.
    pub q: f32,
}

impl Default for GifPath {
    fn default() -> Self {
        Self { nloop: 0, flg: 0, nreg: 16, regs: 0, reg_idx: 0, q: 1.0 }
    }
}

impl Gs {
    pub(super) fn gif_qword(&mut self, lo: u64, hi: u64) {
        if self.gif.nloop == 0 {
            let nloop = (lo & 0x7FFF) as u32;
            let pre = (lo >> 46) & 1 != 0;
            let prim = (lo >> 47) & 0x7FF;
            let flg = ((lo >> 58) & 3) as u32;
            let nreg = ((lo >> 60) & 0xF) as u32;
            self.gif = GifPath {
                nloop,
                flg,
                nreg: if nreg == 0 { 16 } else { nreg },
                regs: hi,
                reg_idx: 0,
                q: 1.0,
            };
            if flg == 0 && pre {
                self.write_reg(0x00, prim);
            }
            return;
        }
        match self.gif.flg {
            0 => {
                let desc = ((self.gif.regs >> (self.gif.reg_idx * 4)) & 0xF) as u8;
                self.packed(desc, lo, hi);
                self.advance_reg();
            }
            1 => {
                for half in [lo, hi] {
                    if self.gif.nloop == 0 {
                        // Odd register count: upper half of the last qword is padding.
                        break;
                    }
                    let desc = ((self.gif.regs >> (self.gif.reg_idx * 4)) & 0xF) as u8;
                    if desc < 0x0E {
                        self.write_reg(desc, half);
                    }
                    self.advance_reg();
                }
            }
            _ => {
                let t = self.prof.start();
                self.trx_write(lo);
                self.trx_write(hi);
                self.gif.nloop -= 1;
                self.prof.stop(super::prof::P_XFER, t);
            }
        }
    }

    #[inline]
    fn advance_reg(&mut self) {
        self.gif.reg_idx += 1;
        if self.gif.reg_idx >= self.gif.nreg {
            self.gif.reg_idx = 0;
            self.gif.nloop -= 1;
        }
    }

    /// One PACKED-mode register descriptor with its 128-bit data.
    fn packed(&mut self, desc: u8, lo: u64, hi: u64) {
        match desc {
            0x0 => self.write_reg(0x00, lo & 0x7FF),
            0x1 => {
                self.rgba = [lo as u8, (lo >> 32) as u8, hi as u8, (hi >> 32) as u8];
                self.q = self.gif.q;
            }
            0x2 => {
                self.s = f32::from_bits(lo as u32);
                self.t = f32::from_bits((lo >> 32) as u32);
                self.gif.q = f32::from_bits(hi as u32);
            }
            0x3 => {
                self.u = (lo & 0x3FFF) as u32;
                self.v = ((lo >> 32) & 0x3FFF) as u32;
            }
            0x4 | 0xC => {
                let kick = desc == 0x4 && (hi >> 47) & 1 == 0;
                self.vertex_kick(
                    (lo & 0xFFFF) as u32,
                    ((lo >> 32) & 0xFFFF) as u32,
                    ((hi >> 4) & 0xFF_FFFF) as u32,
                    Some(((hi >> 36) & 0xFF) as u8),
                    kick,
                );
            }
            0x5 | 0xD => {
                let kick = desc == 0x5 && (hi >> 47) & 1 == 0;
                self.vertex_kick(
                    (lo & 0xFFFF) as u32,
                    ((lo >> 32) & 0xFFFF) as u32,
                    hi as u32,
                    None,
                    kick,
                );
            }
            0x6..=0x9 => self.write_reg(desc, lo),
            0xA => self.fog = ((hi >> 36) & 0xFF) as u8,
            0xE => self.write_reg((hi & 0xFF) as u8, lo),
            _ => {}
        }
    }
}
