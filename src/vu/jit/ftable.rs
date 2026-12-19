//! Table-driven check of the PS2 float rules (EE FPU and VU FMAC / FDIV) on every execution
//! path: each case runs as a one-instruction program through
//!
//! * the EE interpreter (`Ee::step`), the EE block interpreter (`Ee::run`, JIT off) and the
//!   EE JIT (`Ee::run`, JIT on, threshold 1, the program run three times so the later runs
//!   execute compiled code) — COP1 cases and COP2 macro cases (VU0);
//! * the VU1 interpreter and the VU1 JIT (micro program, three runs) — VU cases;
//!
//! and every path must produce exactly the expected bits and flags, in each float mode
//! (`run(accurate)`; cases marked `acc` / `fast` apply to one mode only). Natively the JITs do not
//! execute (their runs fall back to the interpreters); in wasm (`ps2_float_table`, run by
//! `tools/jit-fuzz.mjs`) they do, and the report counts their activity.
//!
//! Where the rules come from (paraphrased; see also `crate::vu::float` and `ee/fpu.rs`):
//!
//! * [EE] Sony EE Core User's Manual, FPU chapter: no NaN / infinity / denormals; an
//!   exponent-255 operand is an ordinary number (read here as +-FLT_MAX); overflow clamps to
//!   +-FLT_MAX with O/SO, underflow gives +-0 with U/SU; DIV by zero sets D/SD (0/0: I/SI);
//!   square roots of negative numbers use the absolute value and set I/SI; ABS / NEG /
//!   MAX / MIN clear O and U; CVT.W.S saturates; the arithmetic rounds toward zero.
//! * [VU] Sony VU User's Manual: the same number model for the FMAC units, MAC flags Z / S /
//!   U / O per field with the status summary and sticky bits, FDIV D / I status flags,
//!   FTOI saturation, MAX / MINI as sign-magnitude integer comparisons.
//! * [HW] Results of hardware tests published by the emulation community (not in Sony's
//!   documents): ADD / SUB align the smaller operand with a single guard bit and no sticky
//!   bit; DIV / SQRT round to nearest (only the FMAC results are truncated); SQRT(-0) = -0.
//! * [KEPT] Not settled by any source available to us; the emulator's earlier behaviour is
//!   kept and the case documents it.

use crate::bus::Bus;
use crate::ee::cop0::STATUS;
use crate::ee::Ee;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Madd,
    Msub,
    Div,
    Sqrt,
    Rsqrt,
    Max,
    Min,
    /// FPU only.
    CvtSW,
    CvtWS,
    Ceq,
    Clt,
    Cle,
    Abs,
    Neg,
    /// VU only: ITOF / FTOI with the shift index 0..3 (0, 4, 12, 15 fraction bits).
    Itof(u32),
    Ftoi(u32),
}

/// Expected flags (abstract): FPU O/U/D/I in FCR31, VU MAC O/U or status D/I.
const O: u8 = 1;
const U: u8 = 2;
const D: u8 = 4;
const I: u8 = 8;

/// Which units a case applies to.
const FPU: u8 = 1;
const VU: u8 = 2;
const BOTH: u8 = 3;

/// Float modes (`System::set_float_accurate`): accurate, fast.
const ACC: u8 = 1;
const FAST: u8 = 2;

pub(crate) struct Case {
    op: Op,
    /// fs, ft (for SQRT only ft) and ACC (MADD / MSUB).
    a: u32,
    b: u32,
    acc: u32,
    /// Result bits (C.cond: 1 = true).
    r: u32,
    fl: u8,
    units: u8,
    /// Float modes the case applies to (`ACC` / `FAST`).
    modes: u8,
    why: &'static str,
}

const fn c(op: Op, a: u32, b: u32, r: u32, fl: u8, units: u8, why: &'static str) -> Case {
    Case { op, a, b, acc: 0, r, fl, units, modes: ACC | FAST, why }
}
const fn m(op: Op, acc: u32, a: u32, b: u32, r: u32, fl: u8, units: u8, why: &'static str) -> Case {
    Case { op, a, b, acc, r, fl, units, modes: ACC | FAST, why }
}
/// The case applies to the accurate float mode only.
const fn acc(mut k: Case) -> Case {
    k.modes = ACC;
    k
}
/// The case applies to the fast float mode only.
const fn fast(mut k: Case) -> Case {
    k.modes = FAST;
    k
}

const ONE: u32 = 0x3F80_0000;
const MAX: u32 = 0x7F7F_FFFF;
const NMAX: u32 = 0xFF7F_FFFF;
const INF: u32 = 0x7F80_0000;
const NINF: u32 = 0xFF80_0000;
const NAN: u32 = 0x7FFF_FFFF;
const NZ: u32 = 0x8000_0000;

use Op::*;

#[rustfmt::skip]
pub(crate) const CASES: &[Case] = &[
    // ---- ADD / SUB: guard-bit alignment [HW] + truncation [EE] ----
    acc(c(Add, ONE, 0x33C0_0000, ONE, 0, BOTH, "1 + 0.75 ulp: the guard bit keeps 2^-24, truncation drops it")),
    fast(c(Add, ONE, 0x33C0_0000, 0x3F80_0001, 0, BOTH, "fast: 1 + 0.75 ulp rounds to nearest (1 + ulp)")),
    acc(c(Add, ONE, 0xB340_0000, ONE, 0, BOTH, "1 - 0.375 ulp: exponent difference 25 leaves only the sign of the small operand")),
    fast(c(Add, ONE, 0xB340_0000, 0x3F7F_FFFF, 0, BOTH, "fast: 1 - 0.375 ulp(1) rounds to 1 - 2^-24")),
    c(Add, ONE, 0xB380_0000, 0x3F7F_FFFF, 0, BOTH, "1 - 2^-24 is exact"),
    acc(c(Add, ONE, 0xB3C0_0000, 0x3F7F_FFFF, 0, BOTH, "1 - 1.5*2^-24: only -2^-24 survives the alignment")),
    fast(c(Add, ONE, 0xB3C0_0000, 0x3F7F_FFFE, 0, BOTH, "fast: 1 - 1.5*2^-24 rounds to nearest")),
    c(Add, MAX, MAX, MAX, O, BOTH, "overflow clamps to +MAX with O [EE]"),
    c(Add, NMAX, NMAX, NMAX, O, BOTH, "overflow clamps to -MAX with O [EE]"),
    acc(c(Add, MAX, 0x7300_0000, MAX, 0, BOTH, "MAX + half an ulp stays below 2^128: truncates to MAX, no overflow")),
    fast(c(Add, MAX, 0x7300_0000, MAX, O, BOTH, "fast: MAX + half an ulp rounds (ties to even) to 2^128: overflow")),
    c(Add, 0x0100_0000, 0x80C0_0000, 0, U, BOTH, "2^-125 - 1.5*2^-126 = 2^-127 underflows to +0 with U [EE]"),
    c(Add, 0x0000_0001, ONE, ONE, 0, BOTH, "a denormal operand reads as zero [EE]"),
    c(Add, INF, 0, MAX, 0, BOTH, "an exponent-255 operand reads as MAX; the result MAX is not an overflow [EE]"),
    c(Add, NAN, NMAX, 0, 0, BOTH, "0x7FFFFFFF is +MAX, not a NaN [EE]"),
    c(Add, ONE, 0xBF80_0000, 0, 0, BOTH, "x + -x = +0"),
    c(Add, NZ, NZ, NZ, 0, BOTH, "-0 + -0 = -0"),
    acc(c(Sub, ONE, 0x33C0_0000, 0x3F7F_FFFF, 0, BOTH, "1 - 1.5*2^-24 as SUB")),
    fast(c(Sub, ONE, 0x33C0_0000, 0x3F7F_FFFE, 0, BOTH, "fast: 1 - 1.5*2^-24 as SUB")),
    c(Sub, 0x4000_0000, 0x3F80_0001, 0x3F7F_FFFE, 0, BOTH, "2 - (1 + 2^-23): exponent difference 1, exact"),
    c(Sub, MAX, NMAX, MAX, O, BOTH, "MAX - -MAX overflows"),
    // ---- MUL: truncation [EE] ----
    acc(c(Mul, 0x3F80_0001, 0x3FE0_0000, 0x3FE0_0001, 0, BOTH, "(1 + 2^-23) * 1.75 = 1.75 + 1.75 ulp truncates to 1.75 + ulp")),
    fast(c(Mul, 0x3F80_0001, 0x3FE0_0000, 0x3FE0_0002, 0, BOTH, "fast: (1 + 2^-23) * 1.75 rounds to 1.75 + 2 ulp")),
    c(Mul, MAX, 0x4000_0000, MAX, O, BOTH, "MAX * 2 overflows"),
    c(Mul, 0x3FFF_FFFF, 0x7F00_0000, MAX, 0, BOTH, "(2 - 2^-23) * 2^127 is exactly MAX: no overflow"),
    c(Mul, 0x0D80_0000, 0x0D80_0000, 0, U, BOTH, "2^-100 * 2^-100 underflows (both modes; the FPU used to miss U when the f32 product was 0)"),
    acc(c(Mul, 0x3F7F_FFFF, 0x0080_0000, 0, U, BOTH, "(1 - 2^-24) * 2^-126 is below 2^-126: truncated, it underflows")),
    fast(c(Mul, 0x3F7F_FFFF, 0x0080_0000, 0x0080_0000, 0, FPU, "fast FPU: (1 - 2^-24) * 2^-126 rounds to 2^-126, a normal result (tininess after rounding)")),
    fast(c(Mul, 0x3F7F_FFFF, 0x0080_0000, 0, U, VU, "fast VU: (1 - 2^-24) * 2^-126 underflows (tininess judged on the exact product, as before)")),
    c(Mul, 0x8D80_0000, 0x0D80_0000, NZ, U, BOTH, "negative underflow gives -0"),
    c(Mul, MAX, 0, 0, 0, BOTH, "MAX * 0 = 0"),
    // ---- MADD / MSUB: product truncated and clamped, then accumulated like ADD ----
    acc(m(Madd, ONE, 0x3FE0_0000, 0x3F80_0001, 0x4030_0000, 0, BOTH, "1 + trunc(1.75 * (1 + 2^-23)) = 2.75 + 2^-23 truncates to 2.75")),
    fast(m(Madd, ONE, 0x3FE0_0000, 0x3F80_0001, 0x4030_0001, 0, BOTH, "fast: 1 + round(1.75 * (1 + 2^-23)) rounds to 2.75 + 2^-22")),
    m(Madd, MAX, MAX, ONE, MAX, O, BOTH, "ACC + product overflows"),
    acc(m(Msub, ONE, 0x33C0_0000, ONE, 0x3F7F_FFFF, 0, BOTH, "1 - 1.5*2^-24 through the accumulator")),
    fast(m(Msub, ONE, 0x33C0_0000, ONE, 0x3F7F_FFFE, 0, BOTH, "fast: 1 - 1.5*2^-24 through the accumulator")),
    m(Madd, 0, MAX, 0x4000_0000, MAX, O, FPU, "[KEPT] FPU: an overflowing product sets O even when the sum does not overflow"),
    m(Madd, 0, MAX, 0x4000_0000, MAX, 0, VU, "[KEPT] VU: only the final sum sets MAC flags"),
    // ---- DIV: nearest [HW], D / I flags [EE][VU] ----
    c(Div, ONE, 0, MAX, D, BOTH, "x / 0 = +-MAX with D"),
    c(Div, 0xBF80_0000, 0, NMAX, D, BOTH, "sign of x / 0 = sign(x) ^ sign(0)"),
    c(Div, 0, 0, MAX, I, BOTH, "0 / 0 = MAX with I"),
    c(Div, NZ, 0, NMAX, I, BOTH, "-0 / 0 = -MAX with I"),
    c(Div, ONE, 0x0000_0001, MAX, D, BOTH, "a denormal divisor is zero"),
    c(Div, ONE, 0x4040_0000, 0x3EAA_AAAB, 0, BOTH, "1 / 3 rounds to nearest [HW] (truncation would give 0x3EAAAAAA)"),
    c(Div, MAX, 0x3F00_0000, MAX, 0, BOTH, "an overflowing quotient clamps silently: DIV reports only I / D [EE]"),
    c(Div, 0x0080_0000, 0x4080_0000, 0, 0, BOTH, "an underflowing quotient flushes silently"),
    // ---- SQRT / RSQRT ----
    c(Sqrt, 0, 0x4080_0000, 0x4000_0000, 0, BOTH, "sqrt(4) = 2"),
    c(Sqrt, 0, 0xC080_0000, 0x4000_0000, I, BOTH, "sqrt(-4) = sqrt(4) with I [EE][VU]"),
    c(Sqrt, 0, NZ, NZ, 0, FPU, "FPU: sqrt(-0) = -0 without I [HW] (was +0)"),
    c(Sqrt, 0, NZ, 0, 0, VU, "[KEPT] VU: sqrt(-0) = +0 without I"),
    c(Sqrt, 0, 0x8000_0001, NZ, 0, FPU, "a negative denormal is -0"),
    c(Sqrt, 0, 0x4000_0000, 0x3FB5_04F3, 0, BOTH, "sqrt(2)"),
    c(Rsqrt, ONE, 0x4080_0000, 0x3F00_0000, 0, BOTH, "1 / sqrt(4)"),
    c(Rsqrt, ONE, 0, MAX, D, BOTH, "x / sqrt(0) = MAX with D"),
    c(Rsqrt, ONE, 0xC080_0000, 0x3F00_0000, I, BOTH, "1 / sqrt(-4) uses |ft| and sets I"),
    c(Rsqrt, 0, 0, MAX, I, BOTH, "[KEPT] 0 / sqrt(0) = MAX with I"),
    // ---- MAX / MIN: sign-magnitude integer comparison of the raw words [VU] ----
    c(Max, 0, NZ, 0, 0, BOTH, "max(+0, -0) = +0"),
    c(Max, NZ, 0, 0, 0, BOTH, "max(-0, +0) = +0 (float comparison returned -0)"),
    c(Min, 0, NZ, NZ, 0, BOTH, "min(+0, -0) = -0 (float comparison returned +0)"),
    c(Min, NZ, 0, NZ, 0, BOTH, "min(-0, +0) = -0"),
    c(Max, INF, MAX, INF, 0, BOTH, "exponent-255 words compare above MAX and are returned unchanged (was MAX)"),
    c(Max, 0x0000_0001, 0, 0x0000_0001, 0, BOTH, "denormal words are returned unchanged (was 0)"),
    c(Max, 0xBF80_0000, 0xC000_0000, 0xBF80_0000, 0, BOTH, "max(-1, -2) = -1"),
    c(Min, 0xBF80_0000, 0xC000_0000, 0xC000_0000, 0, BOTH, "min(-1, -2) = -2"),
    c(Min, NINF, NMAX, NINF, 0, BOTH, "min(-exp255, -MAX) = the exp-255 word"),
    // ---- FPU conversions ----
    acc(c(CvtSW, 0x7FFF_FFFF, 0, 0x4EFF_FFFF, 0, FPU, "2^31 - 1 truncates to 2^31 - 128")),
    fast(c(CvtSW, 0x7FFF_FFFF, 0, 0x4F00_0000, 0, FPU, "fast: 2^31 - 1 rounds to 2^31")),
    acc(c(CvtSW, 0x0100_0003, 0, 0x4B80_0001, 0, FPU, "16777219 truncates to 16777218")),
    fast(c(CvtSW, 0x0100_0003, 0, 0x4B80_0002, 0, FPU, "fast: 16777219 rounds (ties to even) to 16777220")),
    acc(c(CvtSW, 0xFEFF_FFFD, 0, 0xCB80_0001, 0, FPU, "-16777219 truncates toward zero")),
    fast(c(CvtSW, 0xFEFF_FFFD, 0, 0xCB80_0002, 0, FPU, "fast: -16777219 rounds to -16777220")),
    c(CvtSW, 0x8000_0000, 0, 0xCF00_0000, 0, FPU, "-2^31 is exact"),
    c(CvtWS, 0x4F00_0000, 0, 0x7FFF_FFFF, 0, FPU, "2^31 saturates [EE]"),
    c(CvtWS, 0xCF00_0000, 0, 0x8000_0000, 0, FPU, "-2^31"),
    c(CvtWS, INF, 0, 0x7FFF_FFFF, 0, FPU, "exponent 255 saturates"),
    c(CvtWS, NINF, 0, 0x8000_0000, 0, FPU, "negative exponent 255 saturates"),
    c(CvtWS, 0xC079_999A, 0, 0xFFFF_FFFD, 0, FPU, "-3.9 truncates to -3"),
    c(CvtWS, 0x4EFF_FFFF, 0, 0x7FFF_FF80, 0, FPU, "largest float below 2^31"),
    // ---- FPU compares (C bit) ----
    c(Ceq, 0, NZ, 1, 0, FPU, "+0 == -0"),
    c(Ceq, INF, MAX, 1, 0, FPU, "exp-255 == MAX (both read as MAX)"),
    c(Ceq, 0x0000_0001, 0, 1, 0, FPU, "denormal == 0"),
    c(Clt, NZ, 0, 0, 0, FPU, "-0 < +0 is false"),
    c(Cle, NAN, MAX, 1, 0, FPU, "0x7FFFFFFF <= MAX (equal)"),
    c(Clt, ONE, 0x4000_0000, 1, 0, FPU, "1 < 2"),
    // ---- FPU ABS / NEG: raw sign operations, clear O / U [EE] ----
    c(Abs, NINF, 0, INF, 0, FPU, "ABS clears the sign bit only"),
    c(Neg, 0, 0, NZ, 0, FPU, "NEG flips the sign bit only"),
    // ---- VU ITOF / FTOI ----
    acc(c(Itof(0), 0x7FFF_FFFF, 0, 0x4EFF_FFFF, 0, VU, "ITOF0 truncates like the FMAC")),
    fast(c(Itof(0), 0x7FFF_FFFF, 0, 0x4F00_0000, 0, VU, "fast: ITOF0 rounds to nearest")),
    acc(c(Itof(0), 0x0100_0003, 0, 0x4B80_0001, 0, VU, "ITOF0 16777219")),
    fast(c(Itof(0), 0x0100_0003, 0, 0x4B80_0002, 0, VU, "fast: ITOF0 16777219")),
    c(Itof(0), 0x8000_0000, 0, 0xCF00_0000, 0, VU, "ITOF0 -2^31"),
    acc(c(Itof(1), 0x7FFF_FFFF, 0, 0x4CFF_FFFF, 0, VU, "ITOF4 of 2^31 - 1")),
    fast(c(Itof(1), 0x7FFF_FFFF, 0, 0x4D00_0000, 0, VU, "fast: ITOF4 of 2^31 - 1")),
    c(Itof(3), 0x0000_8000, 0, ONE, 0, VU, "ITOF15 of 2^15 = 1"),
    c(Ftoi(0), MAX, 0, 0x7FFF_FFFF, 0, VU, "FTOI0 saturates [VU]"),
    c(Ftoi(0), NMAX, 0, 0x8000_0000, 0, VU, "FTOI0 saturates negative"),
    c(Ftoi(0), INF, 0, 0x7FFF_FFFF, 0, VU, "FTOI0 of exp 255"),
    c(Ftoi(0), 0xBFC0_0000, 0, 0xFFFF_FFFF, 0, VU, "FTOI0 truncates -1.5 to -1"),
    c(Ftoi(1), 0x3D80_0000, 0, 1, 0, VU, "FTOI4 of 1/16"),
    c(Ftoi(3), 0x4780_0000, 0, 0x7FFF_FFFF, 0, VU, "FTOI15 of 65536 saturates"),
];

// ---- EE (COP1, and COP2 macro mode on VU0) -------------------------------------------------

const BASE: u32 = 0x8000_1000;

/// COP1 instruction for a case: fd = 3, fs = 1, ft = 2.
fn fpu_word(op: Op) -> Option<u32> {
    let s = |funct: u32| (0x11 << 26) | (0x10 << 21) | (2 << 16) | (1 << 11) | (3 << 6) | funct;
    Some(match op {
        Add => s(0x00),
        Sub => s(0x01),
        Mul => s(0x02),
        Div => s(0x03),
        Sqrt => s(0x04),
        Abs => s(0x05),
        Neg => s(0x07),
        Rsqrt => s(0x16),
        Madd => s(0x1C),
        Msub => s(0x1D),
        CvtWS => s(0x24),
        Max => s(0x28),
        Min => s(0x29),
        Ceq => s(0x32),
        Clt => s(0x34),
        Cle => s(0x36),
        CvtSW => (0x11 << 26) | (0x14 << 21) | (1 << 11) | (3 << 6) | 0x20,
        Itof(_) | Ftoi(_) => return None,
    })
}

/// VU upper / FDIV encoding without the COP2 or lower prefix: (word, is FDIV).
fn vu_word(op: Op) -> (u32, bool) {
    let up = |f: u32| (0xF << 21) | (2 << 16) | (1 << 11) | (3 << 6) | f;
    let sp = |idx: u32, dest: u32, ft: u32| (dest << 21) | (ft << 16) | (1 << 11) | ((idx >> 2) << 6) | 0x3C | (idx & 3);
    match op {
        Add => (up(0x28), false),
        Madd => (up(0x29), false),
        Mul => (up(0x2A), false),
        Max => (up(0x2B), false),
        Sub => (up(0x2C), false),
        Msub => (up(0x2D), false),
        Min => (up(0x2F), false),
        Itof(k) => (sp(0x10 + k, 0xF, 3), false),
        Ftoi(k) => (sp(0x14 + k, 0xF, 3), false),
        // FDIV: fsf = ftf = x
        Div => (sp(0x38, 0, 2), true),
        Sqrt => (sp(0x39, 0, 2), true),
        Rsqrt => (sp(0x3A, 0, 2), true),
        _ => unreachable!(),
    }
}

type Machine = (Box<Ee>, Box<Bus>);

fn machine(word: u32, jit: bool, fa: bool) -> Machine {
    let mut ee = Box::new(Ee::new());
    let mut bus = Box::new(Bus::new());
    bus.mmu.install_flat();
    bus.write32(BASE, word);
    bus.write32(BASE + 4, 0x1000_FFFF); // b . (spin until the limit)
    bus.write32(BASE + 8, 0);
    ee.cop0[STATUS] = 0;
    ee.jit.enabled = jit;
    ee.jit.threshold = 1;
    ee.jit.batch = 1;
    ee.float_accurate = fa;
    bus.vu0.float_accurate = fa;
    (ee, bus)
}

fn ee_inputs(m: &mut Machine, k: &Case, fcr31: u32) {
    let (ee, bus) = m;
    ee.fpr = [0; 32];
    ee.fpr[1] = k.a;
    ee.fpr[2] = k.b;
    ee.facc = k.acc;
    ee.fcr31 = fcr31;
    let v = &mut bus.vu0;
    v.vf[1] = [k.a; 4];
    v.vf[2] = [k.b; 4];
    v.vf[3] = [0; 4];
    v.acc = [k.acc; 4];
    v.mac = 0;
    v.status = 0;
    v.q = 0;
    ee.set_pc(BASE);
}

/// Execute the first instruction: `step` = `Ee::step`, else `Ee::run` (block interpreter
/// or JIT) up to a short cycle limit.
fn ee_exec(m: &mut Machine, step: bool) {
    let (ee, bus) = m;
    if step {
        let c = ee.step(bus);
        bus.sched.advance(c as u64);
    } else {
        let lim = bus.sched.now() + 60;
        let c = ee.run(bus, lim, u64::MAX, 0);
        bus.sched.advance(c as u64);
    }
}

/// Expected FCR31 after an FPU case started with `init`.
fn fpu_expect(k: &Case, init: u32) -> u32 {
    const C: u32 = 1 << 23;
    let (fo, fu, fd, fi) = (1 << 15, 1 << 14, 1 << 16, 1 << 17);
    let mut f = init;
    match k.op {
        Add | Sub | Mul | Madd | Msub | Abs | Neg | Max | Min => f &= !(fo | fu),
        Div | Sqrt | Rsqrt => f &= !(fd | fi),
        Ceq | Clt | Cle => f = (f & !C) | if k.r != 0 { C } else { 0 },
        _ => {}
    }
    if k.fl & O != 0 {
        f |= fo | 1 << 4;
    }
    if k.fl & U != 0 {
        f |= fu | 1 << 3;
    }
    if k.fl & D != 0 {
        f |= fd | 1 << 5;
    }
    if k.fl & I != 0 {
        f |= fi | 1 << 6;
    }
    f
}

/// Expected VU state for a case: (result word or Q, MAC, status).
fn vu_expect(k: &Case, fdiv: bool) -> (u32, u32, u32) {
    if fdiv {
        let s = (if k.fl & I != 0 { 0x10 } else { 0 }) | (if k.fl & D != 0 { 0x20 } else { 0 });
        return (k.r, 0, s | s << 6);
    }
    match k.op {
        Add | Sub | Mul | Madd | Msub => {
            let mut zsuo = 0u32;
            if k.r & 0x7FFF_FFFF == 0 {
                zsuo |= 1;
            }
            if k.r & NZ != 0 {
                zsuo |= 2;
            }
            if k.fl & U != 0 {
                zsuo |= 4;
            }
            if k.fl & O != 0 {
                zsuo |= 8;
            }
            let mac = (0..4).fold(0, |m, b| if zsuo & (1 << b) != 0 { m | 0xF << (4 * b) } else { m });
            (k.r, mac, zsuo | zsuo << 6)
        }
        _ => (k.r, 0, 0),
    }
}

/// Outcome of the table run.
#[derive(Default, Debug)]
pub struct TableReport {
    /// (case, path) checks done and failed.
    pub checks: u32,
    pub failures: u32,
    pub first: String,
    /// EE JIT region calls, VU1 JIT pairs executed by compiled code.
    pub ee_jit_calls: u64,
    pub vu1_jit_pairs: u64,
}

impl TableReport {
    fn check(&mut self, ok: bool, msg: impl FnOnce() -> String) {
        self.checks += 1;
        if !ok {
            if self.failures < 8 {
                self.first += &msg();
                self.first += "; ";
            }
            self.failures += 1;
        }
    }
}

const PATHS: [&str; 3] = ["Ee::step", "block interpreter", "EE JIT"];

fn run_ee(rep: &mut TableReport, k: &Case, n: usize, fa: bool) {
    // COP1
    if k.units & FPU != 0 {
        let word = fpu_word(k.op).unwrap();
        for (p, name) in PATHS.iter().enumerate() {
            let mut mc = machine(word, p == 2, fa);
            // Once with clean flags, once with every non-sticky flag of the other group
            // set (shows which flags an instruction clears).
            for (run, init) in [0u32, 0x0003_C000, 0, 0x0003_C000, 0].into_iter().enumerate() {
                if p < 2 && run > 1 {
                    break;
                }
                ee_inputs(&mut mc, k, init);
                ee_exec(&mut mc, p == 0);
                let got_r = if matches!(k.op, Ceq | Clt | Cle) { (mc.0.fcr31 >> 23) & 1 } else { mc.0.fpr[3] };
                let (want_f, got_f) = (fpu_expect(k, init), mc.0.fcr31);
                rep.check(got_r == k.r && got_f == want_f, || {
                    format!("case {n} {:?} {:08x},{:08x},{:08x} FPU {name} run {run}: {:08x} fcr31 {:08x}, want {:08x} fcr31 {:08x} ({})", k.op, k.a, k.b, k.acc, got_r, got_f, k.r, want_f, k.why)
                });
            }
            rep.ee_jit_calls += mc.0.jit.stats.calls;
        }
    }
    // COP2 macro (VU0)
    if k.units & VU != 0 {
        let (w, fdiv) = vu_word(k.op);
        let word = (0x12 << 26) | (1 << 25) | w;
        let (want_r, want_mac, want_st) = vu_expect(k, fdiv);
        for (p, name) in PATHS.iter().enumerate() {
            let mut mc = machine(word, p == 2, fa);
            for run in 0..if p == 2 { 3 } else { 1 } {
                ee_inputs(&mut mc, k, 0);
                ee_exec(&mut mc, p == 0);
                let v = &mc.1.vu0;
                let got_r = if fdiv { v.q } else { v.vf[3][0] };
                let lanes_same = fdiv || v.vf[3].iter().all(|&x| x == v.vf[3][0]);
                rep.check(got_r == want_r && lanes_same && v.mac == want_mac && v.status == want_st, || {
                    format!("case {n} {:?} {:08x},{:08x},{:08x} VU0 macro {name} run {run}: {:08x?} q {:08x} mac {:04x} status {:03x}, want {want_r:08x} mac {want_mac:04x} status {want_st:03x} ({})", k.op, k.a, k.b, k.acc, v.vf[3], v.q, v.mac, v.status, k.why)
                });
            }
            rep.ee_jit_calls += mc.0.jit.stats.calls;
        }
    }
}

// ---- VU1 micro mode ----------------------------------------------------------------------------

const NOP_U: u32 = 0x2FF;
const NOP_L: u32 = 0x8000_033C;
const EBIT: u32 = 1 << 30;

fn run_vu1(rep: &mut TableReport, k: &Case, n: usize, fa: bool) {
    if k.units & VU == 0 {
        return;
    }
    let (w, fdiv) = vu_word(k.op);
    let first = if fdiv { (NOP_U | EBIT, 0x8000_0000 | w) } else { (w | EBIT, NOP_L) };
    let prog = [first, (NOP_U, NOP_L)];
    let (want_r, want_mac, want_st) = vu_expect(k, fdiv);
    for jit in [false, true] {
        let mut bus = Box::new(Bus::new());
        bus.vu1.jit.enabled = jit;
        bus.vu1.jit.threshold = 1;
        bus.vu1.float_accurate = fa;
        for (i, &(u, l)) in prog.iter().enumerate() {
            bus.vu1.code[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
            bus.vu1.code[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
        }
        bus.vu1.note_code_write();
        for run in 0..3 {
            let v = &mut bus.vu1;
            v.vf[1] = [k.a; 4];
            v.vf[2] = [k.b; 4];
            v.vf[3] = [0; 4];
            v.acc = [k.acc; 4];
            v.mac = 0;
            v.status = 0;
            v.q = 0;
            super::super::run(&mut bus, 1, Some(0));
            let v = &bus.vu1;
            let got_r = if fdiv { v.q } else { v.vf[3][0] };
            let lanes_same = fdiv || v.vf[3].iter().all(|&x| x == v.vf[3][0]);
            let name = if jit { "VU1 JIT" } else { "VU1 interpreter" };
            rep.check(got_r == want_r && lanes_same && v.mac == want_mac && v.status == want_st, || {
                format!("case {n} {:?} {:08x},{:08x},{:08x} {name} run {run}: {:08x?} q {:08x} mac {:04x} status {:03x}, want {want_r:08x} mac {want_mac:04x} status {want_st:03x} ({})", k.op, k.a, k.b, k.acc, v.vf[3], v.q, v.mac, v.status, k.why)
            });
        }
        if jit {
            rep.vu1_jit_pairs += bus.vu1.jit.stats.pairs_jit;
        }
    }
}

/// Run every case of the float mode (`fa`: accurate) on every path.
pub fn run(fa: bool) -> TableReport {
    let mut rep = TableReport::default();
    let mode = if fa { ACC } else { FAST };
    for (n, k) in CASES.iter().enumerate().filter(|(_, k)| k.modes & mode != 0) {
        run_ee(&mut rep, k, n, fa);
        run_vu1(&mut rep, k, n, fa);
    }
    rep
}

#[cfg(test)]
mod tests {
    #[test]
    fn float_table_all_paths() {
        for fa in [false, true] {
            let r = super::run(fa);
            assert!(r.checks > 400, "{} checks", r.checks);
            assert_eq!(r.failures, 0, "accurate={fa}: {} of {} checks failed: {}", r.failures, r.checks, r.first);
        }
    }
}
