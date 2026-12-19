//! WebAssembly building blocks for PS2 vector-unit float semantics (`crate::vu::float`),
//! shared by the EE JIT's inline COP2 code and the VU1 recompiler (`crate::vu::jit`).
//!
//! All functions emit into a `Func` and use caller-provided scratch locals, so the same
//! code sequences (and therefore the same bit-exact results) are produced by both users.

use super::wasm::{op::*, simd::*, Func};

pub const SIGN: u32 = 0x8000_0000;
pub const EXPM: u32 = 0x7F80_0000;
pub const MAXF: u32 = 0x7F7F_FFFF;
pub const MANT: u32 = 0x007F_FFFF;
/// `f32::MIN_POSITIVE as f64` (2^-126) in both f64x2 lanes.
const MINPOS2: [u32; 4] = [0, 0x3810_0000, 0, 0x3810_0000];
const MINPOS: f64 = 1.1754943508222875e-38;
/// Per f64 lane: keep sign, exponent and the 23 high mantissa bits (`float::rz`).
const RZM: [u32; 4] = [0xE000_0000, 0xFFFF_FFFF, 0xE000_0000, 0xFFFF_FFFF];
/// Per f64 lane: exponent field only.
const EXP64: [u32; 4] = [0, 0x7FF0_0000, 0, 0x7FF0_0000];
/// 2^-24 in both f64 lanes.
const P2M24: [u32; 4] = [0, 0x3E70_0000, 0, 0x3E70_0000];
/// 2046 << 52: `EXPSUM - bits(2^k)` = `bits(2^-k)`.
const EXPSUM: [u32; 4] = [0, 0x7FE0_0000, 0, 0x7FE0_0000];

pub const HI_SH: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
const JOIN: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
const LOW32: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
const REV: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

/// Lane mask of a dest field (bit 3 = x .. bit 0 = w).
pub fn dmask(d: u8) -> [u32; 4] {
    core::array::from_fn(|i| if d & (8 >> i) != 0 { u32::MAX } else { 0 })
}

/// Shuffle that broadcasts lane `k` of the first operand.
pub fn bcast(k: u8) -> [u8; 16] {
    core::array::from_fn(|j| 4 * k + (j as u8 & 3))
}

/// v128 on the stack -> `float::cv` of each lane. `t`: three v128 scratch locals.
pub fn cvv(f: &mut Func, t: [u32; 3]) {
    let [t0, t1, t2] = t;
    f.set(t0);
    f.get(t0).vconst([SIGN; 4]).v(V128_AND);
    f.get(t0).vconst([EXPM; 4]).v(V128_AND).tee(t1).vconst([EXPM; 4]).v(I32X4_EQ).tee(t2);
    f.vconst([MAXF; 4]).v(V128_AND).v(V128_OR);
    f.get(t0);
    f.get(t1).vconst([0; 4]).v(I32X4_EQ).get(t2).v(V128_OR);
    f.v(V128_BITSELECT);
}

/// Push the low two f32 lanes of v128 local `x` promoted to f64x2.
pub fn lo(f: &mut Func, x: u32) {
    f.get(x).v(F64X2_PROMOTE_LOW_F32X4);
}

/// Push the high two f32 lanes of v128 local `x` promoted to f64x2.
pub fn hi(f: &mut Func, x: u32) {
    f.get(x).get(x).shuffle(HI_SH).v(F64X2_PROMOTE_LOW_F32X4);
}

/// Scratch locals of [`vclamp`].
#[derive(Clone, Copy)]
pub struct ClampLocals {
    /// Two v128 temporaries.
    pub t: [u32; 2],
    /// v128 locals: result candidate, tiny, zero exponent, overflow, zero-like.
    pub s: [u32; 5],
    /// i32 outputs: MAC flags and Z/S/U/O summary (only with a dest mask).
    pub mac: u32,
    pub zsuo: u32,
}

/// `float::fmac` of the (exact) f64x2 halves in locals `lo` / `hi` (with `acc`, the accurate
/// float mode, `float::clamp_rz`: truncated in place; else `float::clamp64`):
/// pushes the result bits.
/// With a dest mask, also leaves the MAC flags in `c.mac` and the Z/S/U/O summary in
/// `c.zsuo`.
pub fn vclamp(f: &mut Func, lo: u32, hi: u32, dm: Option<u8>, c: ClampLocals, acc: bool) {
    let [t0, t1] = c.t;
    let [v, tiny, m0e, mo, mz] = c.s;
    // Accurate: round toward zero (`float::rz`): clear the f64 mantissa bits below f32
    // precision, so the demotion below is exact for every normal result. Fast: the demotion
    // rounds to nearest.
    for x in [lo, hi].into_iter().filter(|_| acc) {
        f.get(x).vconst(RZM).v(V128_AND).set(x);
    }
    f.get(lo).v(F32X4_DEMOTE_F64X2_ZERO).get(hi).v(F32X4_DEMOTE_F64X2_ZERO).shuffle(JOIN).set(v);
    for x in [lo, hi] {
        f.get(x).v(F64X2_ABS).vconst(MINPOS2).v(F64X2_LT);
        f.get(x).vconst([0; 4]).v(F64X2_NE).v(V128_AND);
    }
    f.shuffle(LOW32).set(tiny);
    f.get(v).vconst([EXPM; 4]).v(V128_AND).tee(t0).vconst([0; 4]).v(I32X4_EQ).set(m0e);
    f.get(t0).vconst([EXPM; 4]).v(I32X4_EQ).set(mo);
    f.get(m0e).get(tiny).v(V128_OR).set(mz);
    // result = zero-like ? sign : overflow ? sign | MAX : v
    f.get(v).vconst([SIGN; 4]).v(V128_AND).get(mo).vconst([MAXF; 4]).v(V128_AND).v(V128_OR);
    f.get(v);
    f.get(mz).get(mo).v(V128_OR);
    f.v(V128_BITSELECT);
    if let Some(d) = dm {
        let m = dmask(d);
        f.get(mz).vconst(m).v(V128_AND);
        f.get(v).i32c(31).v(I32X4_SHR_S).vconst(m).v(V128_AND);
        f.v(I16X8_NARROW_I32X4_S);
        f.get(tiny).get(m0e).get(v).vconst([MANT; 4]).v(V128_AND).vconst([0; 4]).v(I32X4_NE).v(V128_AND).v(V128_OR);
        f.vconst(m).v(V128_AND);
        f.get(mo).vconst(m).v(V128_AND);
        f.v(I16X8_NARROW_I32X4_S);
        f.v(I8X16_NARROW_I16X8_S).tee(t1).get(t1).shuffle(REV).v(I8X16_BITMASK).set(c.mac);
        f.get(t1).vconst([0; 4]).v(I32X4_NE).v(I32X4_BITMASK).set(c.zsuo);
    }
}

/// `float::add` of the `cv` f32x4 values in v128 locals `a` and `b` (`a - b` with `sub`) in
/// the float mode (`acc`): f64x2 halves into locals `lo` / `hi`. `t`: four v128 scratch
/// locals (accurate mode). Fast mode adds the promoted halves.
///
/// The guard-bit alignment is done in the float domain (wasm SIMD has no per-lane variable
/// shift): with `q` = 2^-24 times the larger operand's power of two (the weight of the guard
/// bit), each operand becomes `trunc(x / q) * q`, which drops exactly the bits `align` masks
/// off (and leaves the larger operand unchanged). `1 / q` is formed by negating the f64
/// exponent with an integer subtraction; with two zero operands `q` = 0 and `1 / q` = 2^1023,
/// which keeps the zeros (and their signs).
pub fn vadd(f: &mut Func, a: u32, b: u32, sub: bool, lo: u32, hi: u32, t: [u32; 4], acc: bool) {
    let op = if sub { F64X2_SUB } else { F64X2_ADD };
    if !acc {
        self::lo(f, a);
        self::lo(f, b);
        f.v(op).set(lo);
        self::hi(f, a);
        self::hi(f, b);
        f.v(op).set(hi);
        return;
    }
    let [pa, pb, q, inv] = t;
    for (half, out) in [(false, lo), (true, hi)] {
        let push = |f: &mut Func, x: u32| if half { self::hi(f, x) } else { self::lo(f, x) };
        push(f, a);
        f.set(pa);
        push(f, b);
        f.set(pb);
        f.get(pa).vconst(EXP64).v(V128_AND).get(pb).vconst(EXP64).v(V128_AND).v(F64X2_PMAX);
        f.vconst(P2M24).v(F64X2_MUL).set(q);
        f.vconst(EXPSUM).get(q).v(I64X2_SUB).set(inv);
        // trunc(a / q) +- trunc(b / q) is an exact integer below 2^27; one scaling by q
        // (a power of two) gives the exact aligned sum.
        for x in [pa, pb] {
            f.get(x).get(inv).v(F64X2_MUL).v(F64X2_TRUNC);
        }
        f.v(op).get(q).v(F64X2_MUL).set(out);
    }
}

/// i32x4 on the stack -> f32x4 (ITOF before its scale): rounded toward zero in the accurate
/// float mode (`acc`; uses v128 local `t`), to nearest in fast mode.
pub fn itof(f: &mut Func, t: u32, acc: bool) {
    if !acc {
        f.v(F32X4_CONVERT_I32X4_S);
        return;
    }
    f.set(t);
    f.get(t).v(F64X2_CONVERT_LOW_I32X4_S).vconst(RZM).v(V128_AND).v(F32X4_DEMOTE_F64X2_ZERO);
    f.get(t).get(t).shuffle(HI_SH).v(F64X2_CONVERT_LOW_I32X4_S).vconst(RZM).v(V128_AND).v(F32X4_DEMOTE_F64X2_ZERO);
    f.shuffle(JOIN);
}

/// MAX (`max`) / MINI of the raw words in v128 locals `a` and `b`, compared as
/// sign-magnitude integers (`float::smkey`): pushes the selected words.
pub fn vminmax(f: &mut Func, a: u32, b: u32, max: bool) {
    let key = |f: &mut Func, x: u32| {
        f.get(x).get(x).i32c(31).v(I32X4_SHR_S).i32c(1).v(I32X4_SHR_U).v(V128_XOR);
    };
    f.get(a).get(b);
    key(f, a);
    key(f, b);
    f.v(if max { I32X4_GE_S } else { I32X4_LT_S });
    f.v(V128_BITSELECT);
}

/// i64 mask that truncates the bits of an f64 to f32 precision (`float::rz`), for scalar code.
pub const RZ64: i64 = !0x1FFF_FFFF;

/// Scalar `float::cv` of the i32 on the stack (uses i32 local `t`).
pub fn cvs(f: &mut Func, t: u32) {
    f.tee(t).u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
    f.get(t).u32c(SIGN).op(I32_AND);
    f.get(t);
    f.get(t).u32c(EXPM).op(I32_AND).op(I32_EQZ).op(SELECT);
    f.get(t).u32c(EXPM).op(I32_AND).u32c(EXPM).op(I32_EQ).op(SELECT);
}

/// Scalar `float::clamp64(r).0` of the f64 on the stack (uses f64 local `r`, i32 local `t`).
pub fn clamp64s(f: &mut Func, r: u32, t: u32) {
    f.tee(r).op(F32_DEMOTE_F64).op(I32_REINTERPRET_F32).set(t);
    f.get(t).u32c(SIGN).op(I32_AND);
    f.get(t).u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
    f.get(t);
    f.get(t).u32c(EXPM).op(I32_AND).u32c(EXPM).op(I32_EQ).op(SELECT);
    f.get(r).f64c(0.0).op(F64_NE);
    f.get(r).op(F64_ABS).f64c(MINPOS).op(F64_LT).op(I32_AND);
    f.get(t).u32c(EXPM).op(I32_AND).op(I32_EQZ).op(I32_OR);
    f.op(SELECT);
}
