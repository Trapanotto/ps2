//! COP1 (FPU) of the R5900. Not IEEE-754 compliant:
//!
//! * No NaN / Inf / denormals. Operands with exponent 255 are read as +-FLT_MAX
//!   (0x7F7FFFFF with the sign kept); denormal operands are read as signed zero.
//! * Results that overflow clamp to +-FLT_MAX and set O / SO; results that underflow
//!   become signed zero and set U / SU.
//! * DIV by zero sets D/SD (or I/SI for 0/0) and yields +-FLT_MAX; SQRT / RSQRT of a
//!   negative operand use its absolute value and set I/SI; SQRT(-0) = -0 without I.
//!   DIV / SQRT / RSQRT only report I and D (they clamp without touching O / U) and round
//!   to nearest.
//! * Float mode (`Ee::float_accurate`, `System::set_float_accurate`). Accurate: ADD/SUB/MUL,
//!   the accumulator forms and CVT.S.W round toward zero; ADD/SUB align the
//!   smaller operand with a single guard bit (`crate::vu::float::align`). MADD/MSUB truncate
//!   and clamp the product (its O/U count) before accumulating. Fast (default): the same
//!   operations round to nearest without alignment (the results of the host's f32
//!   arithmetic); underflow still sets U/SU for every non-zero exact result that rounds to
//!   zero or a denormal (products too).
//! * MAX.S / MIN.S compare the raw words as sign-magnitude integers (-0 < +0) and return
//!   one of them unchanged.
//!
//! FCR31 bits: C=23, I=17, D=16, O=15, U=14, SI=6, SD=5, SO=4, SU=3.
//!
//! Cycle cost table (returned by `execute`):
//!
//! | instruction                                   | cycles |
//! |-----------------------------------------------|--------|
//! | MFC1/MTC1/CFC1/CTC1/BC1x, MOV/ABS/NEG, CVT, MAX/MIN, compares | 1 |
//! | ADD/SUB/MUL/ADDA/SUBA/MULA/MADD/MSUB/MADDA/MSUBA | 4   |
//! | DIV, SQRT                                     | 8      |
//! | RSQRT                                         | 13     |

use super::Ee;
use crate::vu::float;

const FLAG_C: u32 = 1 << 23;
const FLAG_I: u32 = 1 << 17;
const FLAG_D: u32 = 1 << 16;
const FLAG_O: u32 = 1 << 15;
const FLAG_U: u32 = 1 << 14;
const FLAG_SI: u32 = 1 << 6;
const FLAG_SD: u32 = 1 << 5;
const FLAG_SO: u32 = 1 << 4;
const FLAG_SU: u32 = 1 << 3;
const FCR31_MASK: u32 = 0x0183_FFFF;
const MAX_BITS: u32 = 0x7F7F_FFFF;

/// Convert raw bits to a PS2 float (no NaN/Inf/denormals).
#[inline]
fn cv(x: u32) -> f32 {
    let e = (x >> 23) & 0xFF;
    if e == 255 {
        f32::from_bits((x & 0x8000_0000) | MAX_BITS)
    } else if e == 0 {
        f32::from_bits(x & 0x8000_0000)
    } else {
        f32::from_bits(x)
    }
}

/// Convert an exact FMAC result (ADD/SUB/MUL family) to PS2 bits in the float mode: round
/// toward zero (accurate) or to nearest (fast), clamp, and raise O/SO or U/SU. Underflow is
/// judged on the exact value in both modes (fast mode: a product that rounds to the smallest
/// normal is still a normal result, see `mk_fast`).
#[inline]
fn mk(ee: &mut Ee, r: f64) -> u32 {
    if !ee.float_accurate {
        return mk_fast(ee, r);
    }
    let (bits, f) = float::clamp_rz(r);
    if f & float::FO != 0 {
        ee.fcr31 |= FLAG_O | FLAG_SO;
    }
    if f & float::FU != 0 {
        ee.fcr31 |= FLAG_U | FLAG_SU;
    }
    bits
}

/// Fast mode: the result rounded to nearest by the host; a zero or denormal f32 result of a
/// non-zero exact value underflows (the generated code tests the rounded f32 the same way).
#[inline]
fn mk_fast(ee: &mut Ee, r: f64) -> u32 {
    let bits = (r as f32).to_bits();
    let sign = bits & 0x8000_0000;
    match (bits >> 23) & 0xFF {
        255 => {
            ee.fcr31 |= FLAG_O | FLAG_SO;
            sign | MAX_BITS
        }
        0 => {
            if r != 0.0 {
                ee.fcr31 |= FLAG_U | FLAG_SU;
            }
            sign
        }
        _ => bits,
    }
}

/// Clamp a DIV/SQRT/RSQRT result (already rounded to nearest by the host) to PS2 bits. These
/// instructions only report I and D: overflow / underflow clamp silently.
#[inline]
fn clamp_quiet(r: f32) -> u32 {
    let bits = r.to_bits();
    let sign = bits & 0x8000_0000;
    match (bits >> 23) & 0xFF {
        255 => sign | MAX_BITS,
        0 => sign,
        _ => bits,
    }
}

#[inline]
fn clear_ou(ee: &mut Ee) {
    ee.fcr31 &= !(FLAG_O | FLAG_U);
}

#[inline]
fn clear_id(ee: &mut Ee) {
    ee.fcr31 &= !(FLAG_I | FLAG_D);
}

fn set_gpr_lo(ee: &mut Ee, r: usize, v: u64) {
    if r != 0 {
        ee.gpr[r] = (ee.gpr[r] & !(u64::MAX as u128)) | v as u128;
    }
}

fn div_op(ee: &mut Ee, a: u32, b: u32) -> u32 {
    clear_id(ee);
    let (fa, fb) = (cv(a), cv(b));
    if fb == 0.0 {
        if fa == 0.0 {
            ee.fcr31 |= FLAG_I | FLAG_SI;
        } else {
            ee.fcr31 |= FLAG_D | FLAG_SD;
        }
        ((a ^ b) & 0x8000_0000) | MAX_BITS
    } else {
        clamp_quiet(fa / fb)
    }
}

fn sqrt_op(ee: &mut Ee, b: u32) -> u32 {
    clear_id(ee);
    let fb = cv(b);
    if fb == 0.0 {
        // The square root of a (signed) zero keeps its sign; a negative denormal reads as -0.
        return fb.to_bits();
    }
    if fb.is_sign_negative() {
        ee.fcr31 |= FLAG_I | FLAG_SI;
    }
    clamp_quiet(fb.abs().sqrt())
}

fn rsqrt_op(ee: &mut Ee, a: u32, b: u32) -> u32 {
    clear_id(ee);
    let (fa, fb) = (cv(a), cv(b));
    if fb == 0.0 {
        if fa == 0.0 {
            ee.fcr31 |= FLAG_I | FLAG_SI;
        } else {
            ee.fcr31 |= FLAG_D | FLAG_SD;
        }
        return (a & 0x8000_0000) | MAX_BITS;
    }
    if fb.is_sign_negative() {
        ee.fcr31 |= FLAG_I | FLAG_SI;
    }
    clamp_quiet(fa / fb.abs().sqrt())
}

/// Execute a COP1 instruction (primary opcode 0x11), including MFC1/MTC1/CFC1/CTC1,
/// BC1x branches (use `Ee::branch`) and all S/W format operations.
/// Returns the cycle cost of the instruction.
pub fn execute(ee: &mut Ee, op: u32) -> u32 {
    let fmt = (op >> 21) & 31;
    let rt = ((op >> 16) & 31) as usize;
    let fs = ((op >> 11) & 31) as usize;
    let fd = ((op >> 6) & 31) as usize;
    match fmt {
        0x00 => {
            set_gpr_lo(ee, rt, ee.fpr[fs] as i32 as i64 as u64);
            1
        }
        0x02 => {
            let v = match fs {
                0 => 0x2E00,
                31 => ee.fcr31,
                _ => 0,
            };
            set_gpr_lo(ee, rt, v as i32 as i64 as u64);
            1
        }
        0x04 => {
            ee.fpr[fs] = if rt == 0 { 0 } else { ee.gpr[rt] as u32 };
            1
        }
        0x06 => {
            if fs == 31 {
                let v = if rt == 0 { 0 } else { ee.gpr[rt] as u32 };
                ee.fcr31 = v & FCR31_MASK;
            }
            1
        }
        0x08 => {
            let c = ee.fcr31 & FLAG_C != 0;
            let off = op as u16 as i16;
            match rt & 3 {
                0 => ee.branch(!c, off, false),
                1 => ee.branch(c, off, false),
                2 => ee.branch(!c, off, true),
                _ => ee.branch(c, off, true),
            }
            1
        }
        0x10 => single(ee, op, rt, fs, fd),
        0x14 => {
            if op & 0x3F == 0x20 {
                // CVT.S.W rounds like the FMAC results (toward zero when accurate).
                ee.fpr[fd] = float::to_f32(ee.fpr[fs] as i32 as f64, ee.float_accurate).to_bits();
            }
            1
        }
        _ => 1,
    }
}

fn single(ee: &mut Ee, op: u32, ft: usize, fs: usize, fd: usize) -> u32 {
    let sb = ee.fpr[fs];
    let tb = ee.fpr[ft];
    let a = cv(sb);
    let b = cv(tb);
    let acc = cv(ee.facc);
    // ADD/SUB-type results (accurate: aligned with one guard bit and exact in f64; fast: f64
    // sums, which round to the same f32 as f32 sums) are rounded by `mk`
    // (see `crate::vu::float`). Products are exact in f64.
    let mul = a as f64 * b as f64;
    let fa = ee.float_accurate;
    match op & 0x3F {
        0x00 => {
            clear_ou(ee);
            ee.fpr[fd] = mk(ee, float::add(a, b, false, fa));
            4
        }
        0x01 => {
            clear_ou(ee);
            ee.fpr[fd] = mk(ee, float::add(a, b, true, fa));
            4
        }
        0x02 => {
            clear_ou(ee);
            ee.fpr[fd] = mk(ee, mul);
            4
        }
        0x03 => {
            ee.fpr[fd] = div_op(ee, sb, tb);
            8
        }
        0x04 => {
            ee.fpr[fd] = sqrt_op(ee, tb);
            8
        }
        0x05 => {
            clear_ou(ee);
            ee.fpr[fd] = sb & 0x7FFF_FFFF;
            1
        }
        0x06 => {
            ee.fpr[fd] = sb;
            1
        }
        0x07 => {
            clear_ou(ee);
            ee.fpr[fd] = sb ^ 0x8000_0000;
            1
        }
        0x16 => {
            ee.fpr[fd] = rsqrt_op(ee, sb, tb);
            13
        }
        0x18 => {
            clear_ou(ee);
            ee.facc = mk(ee, float::add(a, b, false, fa));
            4
        }
        0x19 => {
            clear_ou(ee);
            ee.facc = mk(ee, float::add(a, b, true, fa));
            4
        }
        0x1A => {
            clear_ou(ee);
            ee.facc = mk(ee, mul);
            4
        }
        0x1C | 0x1D | 0x1E | 0x1F => {
            clear_ou(ee);
            // The product is rounded and clamped first (its O/U count), then accumulated.
            let p = f32::from_bits(mk(ee, mul));
            let bits = mk(ee, float::add(acc, p, op & 1 != 0, fa));
            if op & 2 == 0 {
                ee.fpr[fd] = bits;
            } else {
                ee.facc = bits;
            }
            4
        }
        0x24 => {
            ee.fpr[fd] = (a as i32) as u32;
            1
        }
        // MAX.S / MIN.S: raw words compared as sign-magnitude integers, returned unchanged.
        0x28 => {
            clear_ou(ee);
            ee.fpr[fd] = if float::smkey(sb) >= float::smkey(tb) { sb } else { tb };
            1
        }
        0x29 => {
            clear_ou(ee);
            ee.fpr[fd] = if float::smkey(sb) <= float::smkey(tb) { sb } else { tb };
            1
        }
        0x30 | 0x32 | 0x34 | 0x36 => {
            let c = match op & 0x3F {
                0x30 => false,
                0x32 => a == b,
                0x34 => a < b,
                _ => a <= b,
            };
            if c {
                ee.fcr31 |= FLAG_C;
            } else {
                ee.fcr31 &= !FLAG_C;
            }
            1
        }
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(funct: u32, ft: u32, fs: u32, fd: u32) -> u32 {
        (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
    }
    fn fr(fmt: u32, rt: u32, fs: u32) -> u32 {
        (0x11 << 26) | (fmt << 21) | (rt << 16) | (fs << 11)
    }
    fn setf(ee: &mut Ee, r: usize, v: f32) {
        ee.fpr[r] = v.to_bits();
    }
    fn getf(ee: &Ee, r: usize) -> f32 {
        f32::from_bits(ee.fpr[r])
    }

    #[test]
    fn moves_and_control() {
        let mut ee = Ee::new();
        ee.fpr[3] = 0x8000_0001;
        assert_eq!(execute(&mut ee, fr(0, 5, 3)), 1);
        assert_eq!(ee.gpr[5] as u64, 0xFFFF_FFFF_8000_0001);
        ee.gpr[6] = 0x1234_5678_9ABC_DEF0;
        execute(&mut ee, fr(4, 6, 7));
        assert_eq!(ee.fpr[7], 0x9ABC_DEF0);
        execute(&mut ee, fr(2, 8, 0));
        assert_eq!(ee.gpr[8] as u64, 0x2E00);
        ee.gpr[9] = 0xFFFF_FFFF;
        execute(&mut ee, fr(6, 9, 31));
        assert_eq!(ee.fcr31, 0xFFFF_FFFF & FCR31_MASK);
        execute(&mut ee, fr(2, 10, 31));
        assert_eq!(ee.gpr[10] as u32, ee.fcr31);
        execute(&mut ee, fr(4, 0, 2));
        assert_eq!(ee.fpr[2], 0);
        // rt = 0 reads must not modify r0
        execute(&mut ee, fr(0, 0, 3));
        assert_eq!(ee.gpr[0], 0);
    }

    #[test]
    fn branches() {
        let mut ee = Ee::new();
        ee.set_pc(0x1004);
        ee.fcr31 = FLAG_C;
        execute(&mut ee, (0x11 << 26) | (8 << 21) | (1 << 16) | 4); // BC1T
        assert_eq!(ee.next_pc, 0x1004 + 16);
        ee.set_pc(0x1004);
        execute(&mut ee, (0x11 << 26) | (8 << 21) | 4); // BC1F not taken
        assert_eq!(ee.next_pc, 0x1008);
        ee.set_pc(0x1004);
        ee.pc = 0x1004;
        ee.next_pc = 0x1008;
        execute(&mut ee, (0x11 << 26) | (8 << 21) | (2 << 16) | 4); // BC1FL not taken -> skip
        assert_eq!(ee.pc, 0x1008);
        ee.set_pc(0x1004);
        execute(&mut ee, (0x11 << 26) | (8 << 21) | (3 << 16) | 0xFFFF); // BC1TL taken, offset -1
        assert_eq!(ee.next_pc, 0x1000);
    }

    #[test]
    fn arithmetic() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, 1.5);
        setf(&mut ee, 2, 2.25);
        assert_eq!(execute(&mut ee, s(0, 2, 1, 3)), 4);
        assert_eq!(getf(&ee, 3), 3.75);
        execute(&mut ee, s(1, 2, 1, 3));
        assert_eq!(getf(&ee, 3), -0.75);
        execute(&mut ee, s(2, 2, 1, 3));
        assert_eq!(getf(&ee, 3), 3.375);
        assert_eq!(execute(&mut ee, s(3, 1, 2, 3)), 8);
        assert_eq!(getf(&ee, 3), 1.5);
        setf(&mut ee, 4, 16.0);
        execute(&mut ee, s(4, 4, 0, 5));
        assert_eq!(getf(&ee, 5), 4.0);
        setf(&mut ee, 6, -2.0);
        execute(&mut ee, s(5, 0, 6, 7));
        assert_eq!(getf(&ee, 7), 2.0);
        execute(&mut ee, s(7, 0, 6, 7));
        assert_eq!(getf(&ee, 7), 2.0);
        execute(&mut ee, s(6, 0, 6, 8));
        assert_eq!(getf(&ee, 8), -2.0);
        setf(&mut ee, 9, 2.0);
        assert_eq!(execute(&mut ee, s(0x16, 4, 9, 10)), 13);
        assert_eq!(getf(&ee, 10), 0.5);
    }

    #[test]
    fn accumulator_ops() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, 2.0);
        setf(&mut ee, 2, 3.0);
        execute(&mut ee, s(0x1A, 2, 1, 0)); // MULA
        assert_eq!(f32::from_bits(ee.facc), 6.0);
        execute(&mut ee, s(0x1C, 2, 1, 4)); // MADD: 6 + 6
        assert_eq!(getf(&ee, 4), 12.0);
        execute(&mut ee, s(0x1D, 2, 1, 4)); // MSUB: 6 - 6
        assert_eq!(getf(&ee, 4), 0.0);
        execute(&mut ee, s(0x1E, 2, 1, 0)); // MADDA
        assert_eq!(f32::from_bits(ee.facc), 12.0);
        execute(&mut ee, s(0x1F, 2, 1, 0)); // MSUBA
        assert_eq!(f32::from_bits(ee.facc), 6.0);
        execute(&mut ee, s(0x18, 2, 1, 0)); // ADDA
        assert_eq!(f32::from_bits(ee.facc), 5.0);
        execute(&mut ee, s(0x19, 2, 1, 0)); // SUBA
        assert_eq!(f32::from_bits(ee.facc), -1.0);
    }

    #[test]
    fn overflow_clamps() {
        let mut ee = Ee::new();
        ee.fpr[1] = MAX_BITS;
        ee.fpr[2] = MAX_BITS;
        execute(&mut ee, s(0, 2, 1, 3));
        assert_eq!(ee.fpr[3], MAX_BITS);
        assert_ne!(ee.fcr31 & FLAG_O, 0);
        assert_ne!(ee.fcr31 & FLAG_SO, 0);
        // negative overflow
        ee.fpr[2] = 0x8000_0000 | MAX_BITS;
        execute(&mut ee, s(2, 2, 1, 3));
        assert_eq!(ee.fpr[3], 0x8000_0000 | MAX_BITS);
        // a following non-overflowing op clears O but not SO
        setf(&mut ee, 1, 1.0);
        setf(&mut ee, 2, 1.0);
        execute(&mut ee, s(0, 2, 1, 3));
        assert_eq!(ee.fcr31 & FLAG_O, 0);
        assert_ne!(ee.fcr31 & FLAG_SO, 0);
    }

    #[test]
    fn inf_nan_inputs_treated_as_max() {
        let mut ee = Ee::new();
        ee.fpr[1] = 0x7F80_0000; // +Inf
        setf(&mut ee, 2, 0.0);
        execute(&mut ee, s(0, 2, 1, 3));
        assert_eq!(ee.fpr[3], MAX_BITS);
        ee.fpr[1] = 0x7FC0_0000; // NaN
        execute(&mut ee, s(6, 0, 1, 4));
        execute(&mut ee, s(0, 2, 1, 3));
        assert_eq!(ee.fpr[3], MAX_BITS);
    }

    #[test]
    fn underflow_and_denormal() {
        let mut ee = Ee::new();
        ee.fpr[1] = 0x0080_0000; // smallest normal
        setf(&mut ee, 2, 0.5);
        execute(&mut ee, s(2, 2, 1, 3));
        assert_eq!(ee.fpr[3], 0);
        assert_ne!(ee.fcr31 & FLAG_U, 0);
        assert_ne!(ee.fcr31 & FLAG_SU, 0);
        // denormal input behaves as zero
        ee.fpr[1] = 0x0000_0001;
        setf(&mut ee, 2, 5.0);
        execute(&mut ee, s(0, 2, 1, 3));
        assert_eq!(getf(&ee, 3), 5.0);
    }

    #[test]
    fn div_edge_cases() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, 1.0);
        setf(&mut ee, 2, 0.0);
        execute(&mut ee, s(3, 2, 1, 3));
        assert_eq!(ee.fpr[3], MAX_BITS);
        assert_ne!(ee.fcr31 & FLAG_D, 0);
        assert_ne!(ee.fcr31 & FLAG_SD, 0);
        setf(&mut ee, 1, -1.0);
        execute(&mut ee, s(3, 2, 1, 3));
        assert_eq!(ee.fpr[3], 0x8000_0000 | MAX_BITS);
        setf(&mut ee, 1, 0.0);
        execute(&mut ee, s(3, 2, 1, 3));
        assert_ne!(ee.fcr31 & FLAG_I, 0);
        assert_ne!(ee.fcr31 & FLAG_SI, 0);
        assert_eq!(ee.fcr31 & FLAG_D, 0);
    }

    #[test]
    fn sqrt_negative() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, -9.0);
        execute(&mut ee, s(4, 1, 0, 2));
        assert_eq!(getf(&ee, 2), 3.0);
        assert_ne!(ee.fcr31 & FLAG_I, 0);
        assert_ne!(ee.fcr31 & FLAG_SI, 0);
        setf(&mut ee, 1, 4.0);
        execute(&mut ee, s(4, 1, 0, 2));
        assert_eq!(ee.fcr31 & FLAG_I, 0);
        // RSQRT of zero divisor
        setf(&mut ee, 3, 1.0);
        setf(&mut ee, 4, 0.0);
        execute(&mut ee, s(0x16, 4, 3, 5));
        assert_eq!(ee.fpr[5], MAX_BITS);
        assert_ne!(ee.fcr31 & FLAG_D, 0);
    }

    #[test]
    fn cvt() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, -3.9);
        execute(&mut ee, s(0x24, 0, 1, 2));
        assert_eq!(ee.fpr[2] as i32, -3);
        setf(&mut ee, 1, 1.0e20);
        execute(&mut ee, s(0x24, 0, 1, 2));
        assert_eq!(ee.fpr[2], 0x7FFF_FFFF);
        setf(&mut ee, 1, -1.0e20);
        execute(&mut ee, s(0x24, 0, 1, 2));
        assert_eq!(ee.fpr[2], 0x8000_0000);
        ee.fpr[1] = 0x7F80_0000;
        execute(&mut ee, s(0x24, 0, 1, 2));
        assert_eq!(ee.fpr[2], 0x7FFF_FFFF);
        // CVT.S.W
        ee.fpr[3] = (-7i32) as u32;
        execute(&mut ee, (0x11 << 26) | (0x14 << 21) | (3 << 11) | (4 << 6) | 0x20);
        assert_eq!(getf(&ee, 4), -7.0);
    }

    #[test]
    fn max_min() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, 1.0);
        setf(&mut ee, 2, -2.0);
        execute(&mut ee, s(0x28, 2, 1, 3));
        assert_eq!(getf(&ee, 3), 1.0);
        execute(&mut ee, s(0x29, 2, 1, 3));
        assert_eq!(getf(&ee, 3), -2.0);
    }

    #[test]
    fn compares() {
        let mut ee = Ee::new();
        setf(&mut ee, 1, 1.0);
        setf(&mut ee, 2, 2.0);
        execute(&mut ee, s(0x34, 2, 1, 0)); // C.LT 1<2
        assert_ne!(ee.fcr31 & FLAG_C, 0);
        execute(&mut ee, s(0x34, 1, 2, 0)); // 2<1
        assert_eq!(ee.fcr31 & FLAG_C, 0);
        execute(&mut ee, s(0x36, 1, 1, 0)); // C.LE
        assert_ne!(ee.fcr31 & FLAG_C, 0);
        execute(&mut ee, s(0x32, 2, 1, 0)); // C.EQ
        assert_eq!(ee.fcr31 & FLAG_C, 0);
        execute(&mut ee, s(0x32, 1, 1, 0));
        assert_ne!(ee.fcr31 & FLAG_C, 0);
        execute(&mut ee, s(0x30, 1, 1, 0)); // C.F
        assert_eq!(ee.fcr31 & FLAG_C, 0);
    }
}
