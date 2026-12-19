//! Lower instructions. Encoding of the lower word: bits 31-25 opcode; bits 24-21 dest
//! (or fsf = bits 22-21, ftf = bits 24-23 for FDIV/EFU/MTIR/R ops), 20-16 ft/it, 15-11 fs/is,
//! 10-6 fd/id, imm11 = bits 10-0 (signed). Opcode 0x40 selects the integer/special table by
//! bits 5-0 (0x30 IADD, 0x31 ISUB, 0x32 IADDI, 0x34 IAND, 0x35 IOR, 0x3C-0x3F second table
//! indexed by `(bits 10-6) << 2 | (bits 1-0)`).
//!
//! Side effects other than VF writes are applied immediately; the VF write is returned so the
//! caller can resolve the upper/lower same-register conflict (upper wins).

use super::float::{clamp, clamp64, cv, from_f64, MAXF};
use super::upper::{dest, has};
use super::{Ctx, Vu};

pub(crate) type VfWrite = Option<(usize, u8, [u32; 4])>;

/// Location of a VU data address.
enum Loc {
    Mem(usize),
    /// VU1 register window seen by VU0 at 0x4000-0x43FF (qword index 0..0x3F).
    Reg(usize),
}

#[inline]
fn imm11(op: u32) -> u16 {
    (((op & 0x7FF) << 21) as i32 >> 21) as u16
}

#[inline]
fn imm15(op: u32) -> u16 {
    (((op >> 10) & 0x7800) | (op & 0x7FF)) as u16
}

#[inline]
fn imm12(op: u32) -> u32 {
    ((op >> 10) & 0x800) | (op & 0x7FF)
}

/// FDIV/EFU latencies (cycles until Q/P are written).
pub(crate) const LAT_DIV: u64 = 7;
pub(crate) const LAT_SQRT: u64 = 7;
pub(crate) const LAT_RSQRT: u64 = 13;

/// Lower table index for opcode 0x40 / 0x3C-0x3F, or None.
#[inline]
pub(crate) fn special_idx(op: u32) -> Option<u32> {
    if op >> 25 == 0x40 && op & 0x3C == 0x3C {
        Some(((op >> 4) & 0x7C) | (op & 3))
    } else {
        None
    }
}

/// VF registers (and field masks) read by a lower instruction, for stall detection.
pub(crate) fn lower_reads(op: u32) -> [(usize, u8); 2] {
    let d = dest(op);
    let ft = ((op >> 16) & 31) as usize;
    let fs = ((op >> 11) & 31) as usize;
    let fsf = 8u8 >> ((op >> 21) & 3);
    let ftf = 8u8 >> ((op >> 23) & 3);
    if op >> 25 == 0x01 {
        return [(fs, d), (0, 0)];
    }
    match special_idx(op) {
        Some(0x30) | Some(0x35) | Some(0x37) => [(fs, d), (0, 0)],
        Some(0x31) => [(fs, 0xF), (0, 0)],
        Some(0x38) | Some(0x3A) => [(fs, fsf), (ft, ftf)],
        Some(0x39) => [(ft, ftf), (0, 0)],
        Some(0x3C) | Some(0x42) | Some(0x43) | Some(0x78..=0x7A) | Some(0x7C..=0x7E) => {
            [(fs, fsf), (0, 0)]
        }
        Some(0x70..=0x73) => [(fs, 0xE), (0, 0)],
        Some(0x74) => [(fs, 0xC), (0, 0)],
        Some(0x75) => [(fs, 0xA), (0, 0)],
        Some(0x76) => [(fs, 0xF), (0, 0)],
        _ => [(0, 0); 2],
    }
}

/// EFU latency (cycles until P is written) for a lower table index.
pub(crate) fn efu_latency(idx: u32) -> Option<u64> {
    Some(match idx {
        0x70 => 11, // ESADD
        0x71 => 18, // ERSADD
        0x72 => 18, // ELENG
        0x73 => 24, // ERLENG
        0x74 | 0x75 => 54, // EATANxy / EATANxz
        0x76 => 12, // ESUM
        0x78 => 12, // ESQRT
        0x79 => 18, // ERSQRT
        0x7A => 12, // ERCPR
        0x7C => 29, // ESIN
        0x7D => 54, // EATAN
        0x7E => 44, // EEXP
        _ => return None,
    })
}

impl Vu {
    // ---- integer registers -------------------------------------------------------------

    #[inline]
    pub(crate) fn set_vi(&mut self, r: usize, v: u16) {
        if r == 0 {
            return;
        }
        if self.vi_backup_cur.is_none() {
            self.vi_backup_cur = Some((r, self.vi[r]));
        }
        self.vi[r] = v;
    }

    /// VI write by a flag-reading instruction (FCxx / FSxx / FMxx / FCGET). Unlike the
    /// integer ALU / load results, a branch right after it already sees the new value (no
    /// branch VI delay). The BIOS Browser's VU1 backface culling depends on it:
    /// `FMAND vi13, vi12` directly followed by `IBNE vi13, vi0, cull`.
    #[inline]
    pub(crate) fn set_vi_flag(&mut self, r: usize, v: u16) {
        if r != 0 {
            self.vi[r] = v;
        }
    }

    /// VI read by a branch: a register written by the immediately preceding instruction
    /// still reads its old value (not after flag-reading instructions, see `set_vi_flag`).
    #[inline]
    fn vi_br(&self, r: usize) -> u16 {
        match self.vi_backup_prev {
            Some((br, old)) if br == r => old,
            _ => self.vi[r],
        }
    }

    // ---- data memory ---------------------------------------------------------------------

    fn loc(&self, qaddr: u16) -> Loc {
        if self.id == 0 {
            if qaddr & 0x400 != 0 {
                Loc::Reg((qaddr & 0x3F) as usize)
            } else {
                Loc::Mem((qaddr as usize & 0xFF) * 16)
            }
        } else {
            Loc::Mem((qaddr as usize * 16) & self.mem_mask())
        }
    }

    pub(crate) fn read_qw(&self, other: &Vu, qaddr: u16) -> [u32; 4] {
        match self.loc(qaddr) {
            Loc::Mem(a) => {
                let m = &self.data[a..a + 16];
                std::array::from_fn(|i| u32::from_le_bytes(m[i * 4..i * 4 + 4].try_into().unwrap()))
            }
            Loc::Reg(r) => other.reg_window_read(r),
        }
    }

    pub(crate) fn write_qw(&mut self, other: &mut Vu, qaddr: u16, v: [u32; 4], d: u8) {
        match self.loc(qaddr) {
            Loc::Mem(a) => {
                for (i, &w) in v.iter().enumerate() {
                    if has(d, i) {
                        self.data[a + i * 4..a + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
            Loc::Reg(r) => other.reg_window_write(r, v, d),
        }
    }

    /// Register window (VU1 registers as seen from VU0 at 0x4000): qwords 0x00-0x1F VF,
    /// 0x20-0x2F VI, 0x30-0x3F control registers (CFC2 numbering 16-31) in the x word.
    fn reg_window_read(&self, r: usize) -> [u32; 4] {
        match r {
            0..=0x1F => self.vf[r],
            0x20..=0x2F => [self.vi[r - 0x20] as u32, 0, 0, 0],
            _ => {
                let v = match r - 0x20 {
                    16 => self.status & 0xFFF,
                    17 => self.mac & 0xFFFF,
                    18 => self.clip,
                    20 => self.r,
                    21 => self.i,
                    22 => self.q,
                    23 => self.p,
                    26 => self.tpc,
                    _ => 0,
                };
                [v, 0, 0, 0]
            }
        }
    }

    fn reg_window_write(&mut self, r: usize, v: [u32; 4], d: u8) {
        match r {
            1..=0x1F => {
                for i in 0..4 {
                    if has(d, i) {
                        self.vf[r][i] = v[i];
                    }
                }
            }
            0x21..=0x2F if has(d, 0) => self.vi[r - 0x20] = v[0] as u16,
            0x30..=0x3F if has(d, 0) => match r - 0x20 {
                16 => self.status = (self.status & 0x3F) | (v[0] & 0xFC0),
                18 => self.clip = v[0] & 0xFF_FFFF,
                20 => self.r = (v[0] & 0x7F_FFFF) | 0x3F80_0000,
                21 => self.i = v[0],
                22 => self.q = v[0],
                _ => {}
            },
            _ => {}
        }
    }

    // ---- Q / P ----------------------------------------------------------------------------

    pub(crate) fn commit_q(&mut self, v: u32, id: u32) {
        self.q = v;
        self.status = (self.status & !0x30) | id | (id << 6);
    }

    fn issue_q(&mut self, ctx: &Ctx, v: u32, id: u32, lat: u64) {
        if ctx.macro_mode {
            self.commit_q(v, id);
        } else {
            self.q_pending = Some((self.cycles + lat, v, id));
        }
    }

    fn issue_p(&mut self, ctx: &Ctx, v: u32, lat: u64) {
        if ctx.macro_mode {
            self.p = v;
        } else {
            self.p_pending = Some((self.cycles + lat, v));
        }
    }

    // ---- execution -------------------------------------------------------------------------

    /// Execute lower instruction `op`. Branches set `self.next_pc` (the caller has already
    /// advanced `pc` to the delay slot).
    pub(crate) fn exec_lower(&mut self, ctx: &mut Ctx, op: u32) -> VfWrite {
        let d = dest(op);
        let it = ((op >> 16) & 15) as usize;
        let is = ((op >> 11) & 15) as usize;
        let ft = ((op >> 16) & 31) as usize;
        let fs = ((op >> 11) & 31) as usize;
        let cmask = (self.code.len() - 1) as u32;
        match op >> 25 {
            0x00 => {
                // LQ ft, imm(is)
                let a = self.vi[is].wrapping_add(imm11(op));
                return vfw(ft, d, self.read_qw(ctx.other, a));
            }
            0x01 => {
                // SQ fs, imm(it)
                let a = self.vi[it].wrapping_add(imm11(op));
                let v = self.vf[fs];
                self.write_qw(ctx.other, a, v, d);
            }
            0x04 => {
                // ILW it, imm(is)
                let a = self.vi[is].wrapping_add(imm11(op));
                let v = self.read_qw(ctx.other, a);
                self.set_vi(it, v[first(d)] as u16);
            }
            0x05 => {
                // ISW it, imm(is)
                let a = self.vi[is].wrapping_add(imm11(op));
                let v = self.vi[it] as u32;
                self.write_qw(ctx.other, a, [v; 4], d);
            }
            0x08 => self.set_vi(it, self.vi[is].wrapping_add(imm15(op))),
            0x09 => self.set_vi(it, self.vi[is].wrapping_sub(imm15(op))),
            0x10 => self.set_vi_flag(1, ((self.clip & 0xFF_FFFF) == (op & 0xFF_FFFF)) as u16),
            0x11 => self.clip = op & 0xFF_FFFF,
            0x12 => self.set_vi_flag(1, (self.clip & op & 0xFF_FFFF != 0) as u16),
            0x13 => self.set_vi_flag(1, ((self.clip | op) & 0xFF_FFFF == 0xFF_FFFF) as u16),
            0x14 => self.set_vi_flag(it, ((self.status & 0xFFF) == imm12(op)) as u16),
            0x15 => self.status = (self.status & 0x3F) | (imm12(op) & 0xFC0),
            0x16 => self.set_vi_flag(it, (self.status & imm12(op)) as u16),
            0x17 => self.set_vi_flag(it, ((self.status & 0xFFF) | imm12(op)) as u16),
            0x18 => self.set_vi_flag(it, (self.vi[is] as u32 == self.mac & 0xFFFF) as u16),
            0x1A => self.set_vi_flag(it, self.vi[is] & self.mac as u16),
            0x1B => self.set_vi_flag(it, self.vi[is] | self.mac as u16),
            0x1C => self.set_vi_flag(it, (self.clip & 0xFFF) as u16),
            0x20 => self.next_pc = self.br_target(op, cmask),
            0x21 => {
                let link = (((self.pc + 8) & cmask) / 8) as u16;
                self.next_pc = self.br_target(op, cmask);
                self.set_vi(it, link);
            }
            0x24 => self.next_pc = (self.vi_br(is) as u32 * 8) & cmask,
            0x25 => {
                let link = (((self.pc + 8) & cmask) / 8) as u16;
                self.next_pc = (self.vi_br(is) as u32 * 8) & cmask;
                self.set_vi(it, link);
            }
            0x28..=0x2F => {
                let s = self.vi_br(is) as i16;
                let t = match op >> 25 {
                    0x28 => s == self.vi_br(it) as i16,
                    0x29 => s != self.vi_br(it) as i16,
                    0x2C => s < 0,
                    0x2D => s > 0,
                    0x2E => s <= 0,
                    0x2F => s >= 0,
                    _ => false,
                };
                if t {
                    self.next_pc = self.br_target(op, cmask);
                }
            }
            0x40 => return self.lower_special(ctx, op),
            _ => {}
        }
        None
    }

    #[inline]
    fn br_target(&self, op: u32, cmask: u32) -> u32 {
        self.pc.wrapping_add((imm11(op) as i16 as i32 * 8) as u32) & cmask
    }

    fn lower_special(&mut self, ctx: &mut Ctx, op: u32) -> VfWrite {
        let d = dest(op);
        let it = ((op >> 16) & 15) as usize;
        let is = ((op >> 11) & 15) as usize;
        let id = ((op >> 6) & 15) as usize;
        let ft = ((op >> 16) & 31) as usize;
        let fs = ((op >> 11) & 31) as usize;
        let fsf = ((op >> 21) & 3) as usize;
        let ftf = ((op >> 23) & 3) as usize;
        match op & 0x3F {
            0x30 => self.set_vi(id, self.vi[is].wrapping_add(self.vi[it])),
            0x31 => self.set_vi(id, self.vi[is].wrapping_sub(self.vi[it])),
            0x32 => {
                let imm5 = ((((op >> 6) & 0x1F) << 27) as i32 >> 27) as u16;
                self.set_vi(it, self.vi[is].wrapping_add(imm5));
            }
            0x34 => self.set_vi(id, self.vi[is] & self.vi[it]),
            0x35 => self.set_vi(id, self.vi[is] | self.vi[it]),
            0x3C..=0x3F => {
                let idx = ((op >> 4) & 0x7C) | (op & 3);
                let s = self.vf[fs];
                match idx {
                    0x30 => return vfw(ft, d, s),
                    0x31 => return vfw(ft, d, [s[1], s[2], s[3], s[0]]),
                    0x34 => {
                        let v = self.read_qw(ctx.other, self.vi[is]);
                        self.set_vi(is, self.vi[is].wrapping_add(1));
                        return vfw(ft, d, v);
                    }
                    0x35 => {
                        self.write_qw(ctx.other, self.vi[it], s, d);
                        self.set_vi(it, self.vi[it].wrapping_add(1));
                    }
                    0x36 => {
                        self.set_vi(is, self.vi[is].wrapping_sub(1));
                        return vfw(ft, d, self.read_qw(ctx.other, self.vi[is]));
                    }
                    0x37 => {
                        self.set_vi(it, self.vi[it].wrapping_sub(1));
                        self.write_qw(ctx.other, self.vi[it], s, d);
                    }
                    0x38 => {
                        // DIV Q, fs.fsf, ft.ftf
                        let a = cv(s[fsf]);
                        let b = cv(self.vf[ft][ftf]);
                        let (q, f) = if b == 0.0 {
                            let sign = (a.to_bits() ^ b.to_bits()) & 0x8000_0000;
                            (sign | MAXF, if a == 0.0 { 0x10 } else { 0x20 })
                        } else {
                            (clamp64(a as f64 / b as f64).0, 0)
                        };
                        self.issue_q(ctx, q, f, LAT_DIV);
                    }
                    0x39 => {
                        // SQRT Q, ft.ftf
                        let b = cv(self.vf[ft][ftf]);
                        let f = if b < 0.0 { 0x10 } else { 0 };
                        self.issue_q(ctx, clamp(b.abs().sqrt()).0, f, LAT_SQRT);
                    }
                    0x3A => {
                        // RSQRT Q, fs.fsf, ft.ftf
                        let a = cv(s[fsf]);
                        let b = cv(self.vf[ft][ftf]);
                        let (q, f) = if b == 0.0 {
                            (
                                (a.to_bits() & 0x8000_0000) | MAXF,
                                if a == 0.0 { 0x10 } else { 0x20 },
                            )
                        } else {
                            let f = if b < 0.0 { 0x10 } else { 0 };
                            (clamp64(a as f64 / (b as f64).abs().sqrt()).0, f)
                        };
                        self.issue_q(ctx, q, f, LAT_RSQRT);
                    }
                    0x3B => {} // WAITQ: handled by the stall logic
                    0x3C => self.set_vi(it, s[fsf] as u16),
                    0x3D => return vfw(ft, d, [self.vi[is] as i16 as i32 as u32; 4]),
                    0x3E => {
                        let v = self.read_qw(ctx.other, self.vi[is]);
                        self.set_vi(it, v[first(d)] as u16);
                    }
                    0x3F => {
                        let v = self.vi[it] as u32;
                        self.write_qw(ctx.other, self.vi[is], [v; 4], d);
                    }
                    0x40 => {
                        self.rnext();
                        return vfw(ft, d, [self.r; 4]);
                    }
                    0x41 => return vfw(ft, d, [self.r; 4]),
                    0x42 => self.r = (s[fsf] & 0x7F_FFFF) | 0x3F80_0000,
                    0x43 => self.r = ((self.r ^ s[fsf]) & 0x7F_FFFF) | 0x3F80_0000,
                    0x64 => return vfw(ft, d, [self.p; 4]),
                    0x68 => self.set_vi(it, self.top & (if self.id == 0 { 0xFF } else { 0x3FF })),
                    0x69 => self.set_vi(it, self.itop & (if self.id == 0 { 0xFF } else { 0x3FF })),
                    0x6C => {
                        if self.id == 1 {
                            self.xgkick(ctx, self.vi[is]);
                        }
                    }
                    0x7B => {} // WAITP: handled by the stall logic
                    _ => {
                        if let Some(lat) = efu_latency(idx) {
                            let p = efu(idx, s, fsf);
                            self.issue_p(ctx, p, lat);
                        }
                    }
                }
            }
            _ => {}
        }
        None
    }

    fn rnext(&mut self) {
        let x = (self.r >> 4) & 1;
        let y = (self.r >> 22) & 1;
        self.r = (((self.r << 1) ^ x ^ y) & 0x7F_FFFF) | 0x3F80_0000;
    }

    /// XGKICK: send the GIF packet at VU1 data address `qaddr * 16` (wrapping at 16 KiB) up to
    /// and including the GIFtag with EOP to the GS (PATH1).
    pub(crate) fn xgkick(&mut self, ctx: &mut Ctx, qaddr: u16) {
        let mask = self.mem_mask();
        let mut a = (qaddr as usize * 16) & mask;
        self.xgkick_addr = a as u32;
        let max_qw = self.data.len() / 16;
        let start = a;
        // Walk the GIFtags to find the packet's length in quadwords (at most all of memory).
        let mut total = 0usize;
        loop {
            let lo = u64::from_le_bytes(self.data[a..a + 8].try_into().unwrap());
            total += 1;
            let nloop = (lo & 0x7FFF) as usize;
            let eop = lo & 0x8000 != 0;
            let flg = (lo >> 58) & 3;
            let nreg = match (lo >> 60) as usize {
                0 => 16,
                n => n,
            };
            let qws = match flg {
                0 => nloop * nreg,
                1 => (nloop * nreg + 1) / 2,
                _ => nloop,
            };
            let qws = qws.min(max_qw - total);
            total += qws;
            a = (a + 16 * (qws + 1)) & mask;
            if eop || total >= max_qw {
                break;
            }
        }
        ctx.gs.stats[crate::gs::STAT_XGKICKS] += 1;
        ctx.gs.stats[crate::gs::STAT_PATH1_QW] += total as u64;
        let len = total * 16;
        if start + len <= self.data.len() {
            ctx.gs.gif_transfer_path(1, &self.data[start..start + len]);
        } else {
            // Wraps around the end of data memory.
            let mut buf = Vec::with_capacity(len);
            buf.extend_from_slice(&self.data[start..]);
            buf.extend_from_slice(&self.data[..len - (self.data.len() - start)]);
            ctx.gs.gif_transfer_path(1, &buf);
        }
        ctx.kicked = true;
    }
}

#[inline]
fn vfw(r: usize, d: u8, v: [u32; 4]) -> VfWrite {
    if r == 0 || d == 0 {
        None
    } else {
        Some((r, d, v))
    }
}

/// First component selected by `d` (x first).
#[inline]
fn first(d: u8) -> usize {
    (0..4).find(|&i| has(d, i)).unwrap_or(0)
}

/// EFU result (raw bits) for lower table index `idx`.
pub(crate) fn efu(idx: u32, s: [u32; 4], fsf: usize) -> u32 {
    let c = |i: usize| cv(s[i]) as f64;
    let sq = || c(0) * c(0) + c(1) * c(1) + c(2) * c(2);
    let x = c(fsf);
    let r = match idx {
        0x70 => sq(),
        0x71 => 1.0 / sq(),
        0x72 => sq().sqrt(),
        0x73 => 1.0 / sq().sqrt(),
        0x74 => c(1).atan2(c(0)),
        0x75 => c(2).atan2(c(0)),
        0x76 => c(0) + c(1) + c(2) + c(3),
        0x78 => x.abs().sqrt(),
        0x79 => 1.0 / x.abs().sqrt(),
        0x7A => 1.0 / x,
        0x7C => x.sin(),
        0x7D => x.atan(),
        0x7E => (-x).exp(),
        _ => 0.0,
    };
    if r.is_nan() {
        return 0;
    }
    if r.is_infinite() {
        return if r < 0.0 { 0x8000_0000 | MAXF } else { MAXF };
    }
    from_f64(r)
}
