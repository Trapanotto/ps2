//! Upper (FMAC) instructions. Encoding of the upper word:
//! bit 31 I, 30 E, 29 M, 28 D, 27 T, 24-21 dest (x = bit 24 .. w = bit 21), 20-16 ft,
//! 15-11 fs, 10-6 fd, 5-0 opcode. Opcodes 0x3C-0x3F select the second table indexed by
//! `(bits 10-6) << 2 | (bits 1-0)` (no fd field). The same layout is used by the COP2 macro
//! instructions (V prefix).
//!
//! Upper instructions are evaluated without side effects: [`Vu::exec_upper`] returns an
//! [`UpperOut`] that the caller writes back after the lower instruction of the pair has read
//! its operands.

use super::float::{add, cv, fix, fmac, mac_bits, smkey, to_f32};
use super::Vu;

/// Destination index used for the accumulator.
pub(crate) const ACC: usize = 32;

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct UpperOut {
    /// (register 0-31 or ACC, dest mask (bit 3 = x .. bit 0 = w), value).
    pub write: Option<(usize, u8, [u32; 4])>,
    /// New MAC flags (FMAC arithmetic only).
    pub mac: Option<u16>,
    /// CLIP judgement (6 bits).
    pub clip: Option<u32>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Add,
    Sub,
    Mul,
    Madd,
    Msub,
    Max,
    Min,
}

#[derive(Clone, Copy)]
enum Src {
    Bc(usize),
    Q,
    I,
    Vec,
}

#[inline]
pub(crate) fn dest(op: u32) -> u8 {
    ((op >> 21) & 0xF) as u8
}

#[inline]
pub(crate) fn has(d: u8, i: usize) -> bool {
    d & (8 >> i) != 0
}

/// VF registers (and field masks) read by an upper instruction, for stall detection.
pub(crate) fn upper_reads(op: u32) -> [(usize, u8); 2] {
    let d = dest(op);
    let ft = ((op >> 16) & 31) as usize;
    let fs = ((op >> 11) & 31) as usize;
    let bc = 8u8 >> (op & 3);
    match op & 0x3F {
        0x00..=0x1B => [(fs, d), (ft, bc)],
        0x1C..=0x27 => [(fs, d), (0, 0)],
        0x28..=0x2F => [(fs, d), (ft, d)],
        0x3C..=0x3F => {
            let idx = ((op >> 4) & 0x7C) | (op & 3);
            match idx {
                0x00..=0x0F | 0x18..=0x1B => [(fs, d), (ft, bc)],
                0x10..=0x17 | 0x1C..=0x1E | 0x20..=0x27 => [(fs, d), (0, 0)],
                0x1F => [(fs, 0xE), (ft, 0x1)],
                0x28..=0x2A | 0x2C..=0x2E => [(fs, d), (ft, d)],
                _ => [(0, 0); 2],
            }
        }
        _ => [(0, 0); 2],
    }
}

impl Vu {
    /// Evaluate the upper instruction `op` against the current register state.
    pub(crate) fn exec_upper(&self, op: u32) -> UpperOut {
        let fd = ((op >> 6) & 31) as usize;
        let bc = (op & 3) as usize;
        use Kind::*;
        use Src::*;
        match op & 0x3F {
            0x00..=0x03 => self.arith(op, Add, Bc(bc), fd),
            0x04..=0x07 => self.arith(op, Sub, Bc(bc), fd),
            0x08..=0x0B => self.arith(op, Madd, Bc(bc), fd),
            0x0C..=0x0F => self.arith(op, Msub, Bc(bc), fd),
            0x10..=0x13 => self.arith(op, Max, Bc(bc), fd),
            0x14..=0x17 => self.arith(op, Min, Bc(bc), fd),
            0x18..=0x1B => self.arith(op, Mul, Bc(bc), fd),
            0x1C => self.arith(op, Mul, Q, fd),
            0x1D => self.arith(op, Max, I, fd),
            0x1E => self.arith(op, Mul, I, fd),
            0x1F => self.arith(op, Min, I, fd),
            0x20 => self.arith(op, Add, Q, fd),
            0x21 => self.arith(op, Madd, Q, fd),
            0x22 => self.arith(op, Add, I, fd),
            0x23 => self.arith(op, Madd, I, fd),
            0x24 => self.arith(op, Sub, Q, fd),
            0x25 => self.arith(op, Msub, Q, fd),
            0x26 => self.arith(op, Sub, I, fd),
            0x27 => self.arith(op, Msub, I, fd),
            0x28 => self.arith(op, Add, Vec, fd),
            0x29 => self.arith(op, Madd, Vec, fd),
            0x2A => self.arith(op, Mul, Vec, fd),
            0x2B => self.arith(op, Max, Vec, fd),
            0x2C => self.arith(op, Sub, Vec, fd),
            0x2D => self.arith(op, Msub, Vec, fd),
            0x2E => self.opmul(op, fd, true),
            0x2F => self.arith(op, Min, Vec, fd),
            0x3C..=0x3F => self.special(op),
            _ => UpperOut::default(),
        }
    }

    fn special(&self, op: u32) -> UpperOut {
        let idx = ((op >> 4) & 0x7C) | (op & 3);
        let bc = (op & 3) as usize;
        use Kind::*;
        use Src::*;
        match idx {
            0x00..=0x03 => self.arith(op, Add, Bc(bc), ACC),
            0x04..=0x07 => self.arith(op, Sub, Bc(bc), ACC),
            0x08..=0x0B => self.arith(op, Madd, Bc(bc), ACC),
            0x0C..=0x0F => self.arith(op, Msub, Bc(bc), ACC),
            0x10..=0x13 => self.itof(op, [0, 4, 12, 15][bc]),
            0x14..=0x17 => self.ftoi(op, [0, 4, 12, 15][bc]),
            0x18..=0x1B => self.arith(op, Mul, Bc(bc), ACC),
            0x1C => self.arith(op, Mul, Q, ACC),
            0x1D => self.abs(op),
            0x1E => self.arith(op, Mul, I, ACC),
            0x1F => self.clip_op(op),
            0x20 => self.arith(op, Add, Q, ACC),
            0x21 => self.arith(op, Madd, Q, ACC),
            0x22 => self.arith(op, Add, I, ACC),
            0x23 => self.arith(op, Madd, I, ACC),
            0x24 => self.arith(op, Sub, Q, ACC),
            0x25 => self.arith(op, Msub, Q, ACC),
            0x26 => self.arith(op, Sub, I, ACC),
            0x27 => self.arith(op, Msub, I, ACC),
            0x28 => self.arith(op, Add, Vec, ACC),
            0x29 => self.arith(op, Madd, Vec, ACC),
            0x2A => self.arith(op, Mul, Vec, ACC),
            0x2C => self.arith(op, Sub, Vec, ACC),
            0x2D => self.arith(op, Msub, Vec, ACC),
            0x2E => self.opmul(op, ACC, false),
            _ => UpperOut::default(), // 0x2F NOP, 0x2B undefined
        }
    }

    fn arith(&self, op: u32, kind: Kind, src: Src, dst: usize) -> UpperOut {
        let d = dest(op);
        let fs = self.vf[((op >> 11) & 31) as usize];
        let ft = self.vf[((op >> 16) & 31) as usize];
        let mut out = if dst == ACC { self.acc } else { self.vf[dst] };
        let mut mac = 0u16;
        let fa = self.float_accurate;
        for i in 0..4 {
            if !has(d, i) {
                continue;
            }
            let rb = match src {
                Src::Bc(k) => ft[k],
                Src::Q => self.q,
                Src::I => self.i,
                Src::Vec => ft[i],
            };
            // MAX / MINI compare the raw words as sign-magnitude integers and return one of
            // them unchanged (no cv, no flags).
            match kind {
                Kind::Max => {
                    out[i] = if smkey(fs[i]) >= smkey(rb) { fs[i] } else { rb };
                    continue;
                }
                Kind::Min => {
                    out[i] = if smkey(fs[i]) < smkey(rb) { fs[i] } else { rb };
                    continue;
                }
                _ => {}
            }
            let a = cv(fs[i]);
            let b = cv(rb);
            // Exact results, rounded by `fmac` in the float mode (`fa`). MADD / MSUB round and
            // clamp the product first, then add it to ACC like ADD / SUB.
            let r = match kind {
                Kind::Add => add(a, b, false, fa),
                Kind::Sub => add(a, b, true, fa),
                Kind::Mul => a as f64 * b as f64,
                Kind::Madd => add(cv(self.acc[i]), fix(a as f64 * b as f64, fa), false, fa),
                _ => add(cv(self.acc[i]), fix(a as f64 * b as f64, fa), true, fa),
            };
            let (bits, f) = fmac(r, fa);
            out[i] = bits;
            mac |= mac_bits(f, i);
        }
        let flags = !matches!(kind, Kind::Max | Kind::Min);
        UpperOut { write: Some((dst, d, out)), mac: flags.then_some(mac), clip: None }
    }

    /// OPMULA (dst = ACC, `sub == false`) / OPMSUB (dst = fd, `sub == true`).
    fn opmul(&self, op: u32, dst: usize, sub: bool) -> UpperOut {
        let d = dest(op);
        let fs = self.vf[((op >> 11) & 31) as usize];
        let ft = self.vf[((op >> 16) & 31) as usize];
        let mut out = if dst == ACC { self.acc } else { self.vf[dst] };
        let mut mac = 0u16;
        let fa = self.float_accurate;
        // x = fs.y*ft.z, y = fs.z*ft.x, z = fs.x*ft.y
        const SEL: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];
        for (i, &(a, b)) in SEL.iter().enumerate() {
            if !has(d, i) {
                continue;
            }
            let p = cv(fs[a]) as f64 * cv(ft[b]) as f64;
            let r = if sub { add(cv(self.acc[i]), fix(p, fa), true, fa) } else { p };
            let (bits, f) = fmac(r, fa);
            out[i] = bits;
            mac |= mac_bits(f, i);
        }
        UpperOut { write: Some((dst, d, out)), mac: Some(mac), clip: None }
    }

    fn ftoi(&self, op: u32, shift: u32) -> UpperOut {
        let d = dest(op);
        let ft = ((op >> 16) & 31) as usize;
        let fs = self.vf[((op >> 11) & 31) as usize];
        let mut out = self.vf[ft];
        let scale = (1u32 << shift) as f64;
        for i in 0..4 {
            if has(d, i) {
                // `as i32` truncates toward zero and saturates.
                out[i] = (cv(fs[i]) as f64 * scale) as i32 as u32;
            }
        }
        UpperOut { write: Some((ft, d, out)), ..Default::default() }
    }

    fn itof(&self, op: u32, shift: u32) -> UpperOut {
        let d = dest(op);
        let ft = ((op >> 16) & 31) as usize;
        let fs = self.vf[((op >> 11) & 31) as usize];
        let mut out = self.vf[ft];
        let scale = (1u32 << shift) as f64;
        for i in 0..4 {
            if has(d, i) {
                // Exact in f64, then rounded like the FMAC results (truncated when accurate).
                out[i] = to_f32(fs[i] as i32 as f64 / scale, self.float_accurate).to_bits();
            }
        }
        UpperOut { write: Some((ft, d, out)), ..Default::default() }
    }

    fn abs(&self, op: u32) -> UpperOut {
        let d = dest(op);
        let ft = ((op >> 16) & 31) as usize;
        let fs = self.vf[((op >> 11) & 31) as usize];
        let mut out = self.vf[ft];
        for i in 0..4 {
            if has(d, i) {
                out[i] = cv(fs[i]).to_bits() & 0x7FFF_FFFF;
            }
        }
        UpperOut { write: Some((ft, d, out)), ..Default::default() }
    }

    fn clip_op(&self, op: u32) -> UpperOut {
        let fs = self.vf[((op >> 11) & 31) as usize];
        let w = cv(self.vf[((op >> 16) & 31) as usize][3]).abs();
        let mut j = 0u32;
        for i in 0..3 {
            let v = cv(fs[i]);
            if v > w {
                j |= 1 << (2 * i);
            }
            if v < -w {
                j |= 2 << (2 * i);
            }
        }
        UpperOut { write: None, mac: None, clip: Some(j) }
    }
}
