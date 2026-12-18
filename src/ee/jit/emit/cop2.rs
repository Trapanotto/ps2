//! Inline VU0 macro mode (COP2) and LQC2 / SQC2, bit-exact with `crate::vu` (`upper.rs`,
//! `lower.rs`, `cop2.rs`, `float.rs`).
//!
//! VU0 state stays in memory (`Bus::vu0`, addressed relative to the bus pointer); the
//! generated code works on whole VF registers with WebAssembly SIMD:
//!
//! * operands go through `float::cv` (exponent 255 -> +-MAX, denormals -> signed zero);
//! * FMAC arithmetic is computed in f64 (two `f64x2` halves) exactly like `Vu::arith`, then
//!   `float::clamp64` (underflow judged on the f64 value) gives the result bits and the
//!   Z / S / U / O lane flags, packed into the MAC flags with one narrow + shuffle + bitmask;
//! * MADD / MSUB clamp the product first (`fix64`);
//! * results are blended into the destination by the dest mask; VF00 is never written.
//!
//! Flags are always computed (the status register's sticky bits accumulate every result,
//! so even overwritten MAC values leave a trace).

use super::super::off;
use super::super::wasm::{op::*, simd::*};
use super::{Em, H, Ins, L_BUS, L_EE};

const SIGN: u32 = 0x8000_0000;
const EXPM: u32 = 0x7F80_0000;
const MAXF: u32 = 0x7F7F_FFFF;
const MANT: u32 = 0x007F_FFFF;
/// `f32::MIN_POSITIVE as f64` (2^-126) in both f64x2 lanes.
const MINPOS2: [u32; 4] = [0, 0x3810_0000, 0, 0x3810_0000];
const MINPOS: f64 = 1.1754943508222875e-38;

/// Debug knob for the fuzzer: VMADD* computes VMSUB*.
pub static BREAK_COP2: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Ar {
    Add,
    Sub,
    Mul,
    Madd,
    Msub,
    Max,
    Min,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Src {
    Bc(u8),
    Q,
    I,
    Vec,
}

/// A COP2 instruction with inline code.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum V {
    /// Arithmetic; `true` = destination ACC.
    Arith(Ar, Src, bool),
    Ftoi(u32),
    Itof(u32),
    Abs,
    Clip,
    Nop,
    Move,
    Mr32,
    Div,
    Sqrt,
    Rsqrt,
    Qmfc2,
    Cfc2,
    Qmtc2,
    Ctc2,
}

/// Inline form of COP2 instruction `op` (`H::h_cop2`), if any.
pub(crate) fn decode(op: u32) -> Option<V> {
    use Ar::*;
    use Src::*;
    use V::*;
    let rd = (op >> 11) & 31;
    match (op >> 21) & 31 {
        0x01 => return Some(Qmfc2),
        0x02 => return (!matches!(rd, 29 | 31)).then_some(Cfc2),
        0x05 => return Some(Qmtc2),
        0x06 => return (!matches!(rd, 28 | 31)).then_some(Ctc2),
        0x10..=0x1F => {}
        _ => return None,
    }
    let f = op & 0x3F;
    let bc = Bc((op & 3) as u8);
    let a = |k, s| Some(Arith(k, s, false));
    let acc = |k, s| Some(Arith(k, s, true));
    match f {
        0x00..=0x03 => a(Add, bc),
        0x04..=0x07 => a(Sub, bc),
        0x08..=0x0B => a(Madd, bc),
        0x0C..=0x0F => a(Msub, bc),
        0x10..=0x13 => a(Max, bc),
        0x14..=0x17 => a(Min, bc),
        0x18..=0x1B => a(Mul, bc),
        0x1C => a(Mul, Q),
        0x1D => a(Max, I),
        0x1E => a(Mul, I),
        0x1F => a(Min, I),
        0x20 => a(Add, Q),
        0x21 => a(Madd, Q),
        0x22 => a(Add, I),
        0x23 => a(Madd, I),
        0x24 => a(Sub, Q),
        0x25 => a(Msub, Q),
        0x26 => a(Sub, I),
        0x27 => a(Msub, I),
        0x28 => a(Add, Vec),
        0x29 => a(Madd, Vec),
        0x2A => a(Mul, Vec),
        0x2B => a(Max, Vec),
        0x2C => a(Sub, Vec),
        0x2D => a(Msub, Vec),
        0x2E => None, // OPMSUB
        0x2F => a(Min, Vec),
        0x30 | 0x31 | 0x32 | 0x34 | 0x35 | 0x38 | 0x39 => None,
        0x3C..=0x3F => {
            let idx = ((op >> 4) & 0x7C) | (op & 3);
            let shift = [0, 4, 12, 15][(op & 3) as usize];
            match idx {
                0x00..=0x03 => acc(Add, bc),
                0x04..=0x07 => acc(Sub, bc),
                0x08..=0x0B => acc(Madd, bc),
                0x0C..=0x0F => acc(Msub, bc),
                0x10..=0x13 => Some(Itof(shift)),
                0x14..=0x17 => Some(Ftoi(shift)),
                0x18..=0x1B => acc(Mul, bc),
                0x1C => acc(Mul, Q),
                0x1D => Some(Abs),
                0x1E => acc(Mul, I),
                0x1F => Some(Clip),
                0x20 => acc(Add, Q),
                0x21 => acc(Madd, Q),
                0x22 => acc(Add, I),
                0x23 => acc(Madd, I),
                0x24 => acc(Sub, Q),
                0x25 => acc(Msub, Q),
                0x26 => acc(Sub, I),
                0x27 => acc(Msub, I),
                0x28 => acc(Add, Vec),
                0x29 => acc(Madd, Vec),
                0x2A => acc(Mul, Vec),
                0x2B | 0x2F => Some(Nop),
                0x2C => acc(Sub, Vec),
                0x2D => acc(Msub, Vec),
                0x2E => None, // OPMULA
                0x30 => Some(Move),
                0x31 => Some(Mr32),
                0x38 => Some(Div),
                0x39 => Some(Sqrt),
                0x3A => Some(Rsqrt),
                0x3B => Some(Nop), // WAITQ
                _ => None,
            }
        }
        _ => Some(Nop), // undefined upper opcodes
    }
}

/// EE cycles of an inline COP2 instruction (`cop2::macro_op`).
pub(crate) fn cost(v: V) -> u64 {
    match v {
        V::Arith(Ar::Max | Ar::Min, _, _) => 1,
        V::Arith(..) => 4,
        V::Div | V::Sqrt => 7,
        V::Rsqrt => 13,
        _ => 1,
    }
}

/// GPR written by an inline COP2 instruction.
pub(crate) fn gpr_write(op: u32) -> Option<usize> {
    match decode(op) {
        Some(V::Qmfc2 | V::Cfc2) => Some(((op >> 16) & 31) as usize),
        _ => None,
    }
}

fn dmask(d: u8) -> [u32; 4] {
    core::array::from_fn(|i| if d & (8 >> i) != 0 { u32::MAX } else { 0 })
}

fn bcast(k: u8) -> [u8; 16] {
    core::array::from_fn(|j| 4 * k + (j as u8 & 3))
}

const HI_SH: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
const JOIN: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
const LOW32: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
const REV: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

fn vf(r: usize) -> u32 {
    (off::VU_VF + 16 * r) as u32
}

impl Em<'_> {
    fn vb(&mut self) {
        self.f.get(L_BUS);
    }

    /// `bus.code.probe_dirty |= bus.code.probe` (the interpreter's COP2 handlers do this).
    fn vu_probe(&mut self) {
        self.vb();
        self.f.mem(I32_LOAD8_U, off::BUS_PROBE as u32);
        self.f.if_();
        self.vb();
        self.f.i32c(1).mem(I32_STORE8, off::BUS_PROBE_DIRTY as u32);
        self.f.end();
    }

    /// v128 on the stack -> `float::cv` of each lane.
    fn cvv(&mut self) {
        let [t0, t1, t2] = [self.lv[0], self.lv[1], self.lv[2]];
        self.f.set(t0);
        self.f.get(t0).vconst([SIGN; 4]).v(V128_AND);
        self.f.get(t0).vconst([EXPM; 4]).v(V128_AND).tee(t1).vconst([EXPM; 4]).v(I32X4_EQ).tee(t2);
        self.f.vconst([MAXF; 4]).v(V128_AND).v(V128_OR);
        self.f.get(t0);
        self.f.get(t1).vconst([0; 4]).v(I32X4_EQ).get(t2).v(V128_OR);
        self.f.v(V128_BITSELECT);
    }

    /// Push VF `r` (raw bits).
    fn vload(&mut self, r: usize) {
        self.vb();
        self.f.vmem(V128_LOAD, vf(r));
    }

    fn lo(&mut self, x: u32) {
        self.f.get(x).v(F64X2_PROMOTE_LOW_F32X4);
    }
    fn hi(&mut self, x: u32) {
        self.f.get(x).get(x).shuffle(HI_SH).v(F64X2_PROMOTE_LOW_F32X4);
    }

    /// `float::clamp64` of the f64x2 halves in locals `lo` / `hi`: pushes the result bits.
    /// With a dest mask, also leaves the MAC flags in `l_u` and the Z/S/U/O summary in `l_w`.
    fn vclamp(&mut self, lo: u32, hi: u32, dm: Option<u8>) {
        let [t0, t1] = [self.lv[0], self.lv[1]];
        let [v, tiny, m0e, mo, mz] = [self.lv[9], self.lv[10], self.lv[11], self.lv[12], self.lv[13]];
        self.f.get(lo).v(F32X4_DEMOTE_F64X2_ZERO).get(hi).v(F32X4_DEMOTE_F64X2_ZERO).shuffle(JOIN).set(v);
        for x in [lo, hi] {
            self.f.get(x).v(F64X2_ABS).vconst(MINPOS2).v(F64X2_LT);
            self.f.get(x).vconst([0; 4]).v(F64X2_NE).v(V128_AND);
        }
        self.f.shuffle(LOW32).set(tiny);
        self.f.get(v).vconst([EXPM; 4]).v(V128_AND).tee(t0).vconst([0; 4]).v(I32X4_EQ).set(m0e);
        self.f.get(t0).vconst([EXPM; 4]).v(I32X4_EQ).set(mo);
        self.f.get(m0e).get(tiny).v(V128_OR).set(mz);
        // result = zero-like ? sign : overflow ? sign | MAX : v
        self.f.get(v).vconst([SIGN; 4]).v(V128_AND).get(mo).vconst([MAXF; 4]).v(V128_AND).v(V128_OR);
        self.f.get(v);
        self.f.get(mz).get(mo).v(V128_OR);
        self.f.v(V128_BITSELECT);
        if let Some(d) = dm {
            let m = dmask(d);
            self.f.get(mz).vconst(m).v(V128_AND);
            self.f.get(v).i32c(31).v(I32X4_SHR_S).vconst(m).v(V128_AND);
            self.f.v(I16X8_NARROW_I32X4_S);
            self.f.get(tiny).get(m0e).get(v).vconst([MANT; 4]).v(V128_AND).vconst([0; 4]).v(I32X4_NE).v(V128_AND).v(V128_OR);
            self.f.vconst(m).v(V128_AND);
            self.f.get(mo).vconst(m).v(V128_AND);
            self.f.v(I16X8_NARROW_I32X4_S);
            self.f.v(I8X16_NARROW_I16X8_S).tee(t1).get(t1).shuffle(REV).v(I8X16_BITMASK).set(self.l_u);
            self.f.get(t1).vconst([0; 4]).v(I32X4_NE).v(I32X4_BITMASK).set(self.l_w);
        }
    }

    /// MAC <- `l_u`; status Z/S/U/O <- `l_w` (and their sticky copies), as `apply_flags`.
    fn vflags(&mut self) {
        self.vb();
        self.f.get(self.l_u).mem(I32_STORE, off::VU_MAC as u32);
        self.vb();
        self.vb();
        self.f.mem(I32_LOAD, off::VU_STATUS as u32).u32c(!0xF).op(I32_AND);
        self.f.get(self.l_w).op(I32_OR).get(self.l_w).i32c(6).op(I32_SHL).op(I32_OR);
        self.f.mem(I32_STORE, off::VU_STATUS as u32);
    }

    /// Pop a v128 result into register `dst` (32 = ACC) under dest mask `d`.
    fn vwrite(&mut self, dst: usize, d: u8) {
        if dst == 0 || d == 0 {
            self.f.op(DROP);
            return;
        }
        let o = if dst == 32 { off::VU_ACC as u32 } else { vf(dst) };
        let r = self.lv[8];
        self.f.set(r);
        self.vb();
        self.f.get(r);
        if d != 0xF {
            self.vb();
            self.f.vmem(V128_LOAD, o).vconst(dmask(d)).v(V128_BITSELECT);
        }
        self.f.vmem(V128_STORE, o);
    }

    /// Scalar `float::cv` of the i32 on the stack (uses `l_t`).
    fn cvs(&mut self) {
        let t = self.l_t;
        self.f.tee(t).u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
        self.f.get(t).u32c(SIGN).op(I32_AND);
        self.f.get(t);
        self.f.get(t).u32c(EXPM).op(I32_AND).op(I32_EQZ).op(SELECT);
        self.f.get(t).u32c(EXPM).op(I32_AND).u32c(EXPM).op(I32_EQ).op(SELECT);
    }

    /// Scalar `float::clamp64(r).0` of the f64 on the stack (uses `lf`, `l_t`).
    fn clamp64s(&mut self) {
        let (r, t) = (self.lf, self.l_t);
        self.f.tee(r).op(F32_DEMOTE_F64).op(I32_REINTERPRET_F32).set(t);
        self.f.get(t).u32c(SIGN).op(I32_AND);
        self.f.get(t).u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
        self.f.get(t);
        self.f.get(t).u32c(EXPM).op(I32_AND).u32c(EXPM).op(I32_EQ).op(SELECT);
        self.f.get(r).f64c(0.0).op(F64_NE);
        self.f.get(r).op(F64_ABS).f64c(MINPOS).op(F64_LT).op(I32_AND);
        self.f.get(t).u32c(EXPM).op(I32_AND).op(I32_EQZ).op(I32_OR);
        self.f.op(SELECT);
    }

    /// Q <- i32 on the stack... (`commit_q`): status I/D from `flag` (constant or `l_t`).
    fn commit_q(&mut self, flag: Option<u32>) {
        let q = self.l_q;
        self.f.set(q);
        self.vb();
        self.f.get(q).mem(I32_STORE, off::VU_Q as u32);
        self.vb();
        self.vb();
        self.f.mem(I32_LOAD, off::VU_STATUS as u32).u32c(!0x30).op(I32_AND);
        match flag {
            Some(0) => {}
            Some(f) => {
                self.f.u32c(f | f << 6).op(I32_OR);
            }
            None => {
                self.f.get(self.l_t).op(I32_OR).get(self.l_t).i32c(6).op(I32_SHL).op(I32_OR);
            }
        }
        self.f.mem(I32_STORE, off::VU_STATUS as u32);
    }

    /// Push the i32 lane `l` of VF `r`, through `cv`.
    fn lane_cv(&mut self, r: usize, l: u32) {
        self.vb();
        self.f.mem(I32_LOAD, vf(r) + 4 * l);
        self.cvs();
    }

    /// One inline COP2 instruction (`decode(i.op)` is `Some`).
    pub(super) fn cop2(&mut self, i: &Ins) {
        let op = i.op;
        let v = decode(op).unwrap();
        self.vu_probe();
        let d = ((op >> 21) & 0xF) as u8;
        let ft = ((op >> 16) & 31) as usize;
        let fs = ((op >> 11) & 31) as usize;
        let fd = ((op >> 6) & 31) as usize;
        let [a, b, c, lo, hi] = [self.lv[3], self.lv[4], self.lv[5], self.lv[6], self.lv[7]];
        match v {
            V::Arith(k, src, to_acc) => {
                let dst = if to_acc { 32 } else { fd };
                self.vload(fs);
                self.cvv();
                self.f.set(a);
                match src {
                    Src::Vec => {
                        self.vload(ft);
                        self.cvv();
                    }
                    Src::Bc(l) => {
                        self.vload(ft);
                        self.cvv();
                        self.f.tee(b).get(b).shuffle(bcast(l));
                    }
                    Src::Q | Src::I => {
                        self.vb();
                        let o = if src == Src::Q { off::VU_Q } else { off::VU_I };
                        self.f.mem(I32_LOAD, o as u32).v(I32X4_SPLAT);
                        self.cvv();
                    }
                }
                self.f.set(b);
                let k = if k == Ar::Madd && BREAK_COP2.load(core::sync::atomic::Ordering::Relaxed) { Ar::Msub } else { k };
                match k {
                    Ar::Max | Ar::Min => {
                        self.f.get(a).get(b).get(a).get(b);
                        self.f.v(if k == Ar::Max { F32X4_GE } else { F32X4_LT });
                        self.f.v(V128_BITSELECT);
                        self.vwrite(dst, d);
                        return;
                    }
                    Ar::Add | Ar::Sub | Ar::Mul => {
                        let o = match k {
                            Ar::Add => F64X2_ADD,
                            Ar::Sub => F64X2_SUB,
                            _ => F64X2_MUL,
                        };
                        self.lo(a);
                        self.lo(b);
                        self.f.v(o).set(lo);
                        self.hi(a);
                        self.hi(b);
                        self.f.v(o).set(hi);
                    }
                    Ar::Madd | Ar::Msub => {
                        self.lo(a);
                        self.lo(b);
                        self.f.v(F64X2_MUL).set(lo);
                        self.hi(a);
                        self.hi(b);
                        self.f.v(F64X2_MUL).set(hi);
                        self.vclamp(lo, hi, None);
                        self.f.set(c);
                        self.vb();
                        self.f.vmem(V128_LOAD, off::VU_ACC as u32);
                        self.cvv();
                        self.f.set(a);
                        let o = if k == Ar::Madd { F64X2_ADD } else { F64X2_SUB };
                        self.lo(a);
                        self.lo(c);
                        self.f.v(o).set(lo);
                        self.hi(a);
                        self.hi(c);
                        self.f.v(o).set(hi);
                    }
                }
                self.vclamp(lo, hi, Some(d));
                self.vwrite(dst, d);
                self.vflags();
            }
            V::Ftoi(s) => {
                self.vload(fs);
                self.cvv();
                if s != 0 {
                    self.f.vconst([(127 + s) << 23; 4]).v(F32X4_MUL);
                }
                self.f.v(I32X4_TRUNC_SAT_F32X4_S);
                self.vwrite(ft, d);
            }
            V::Itof(s) => {
                self.vload(fs);
                self.f.v(F32X4_CONVERT_I32X4_S);
                if s != 0 {
                    self.f.vconst([(127 - s) << 23; 4]).v(F32X4_MUL);
                }
                self.vwrite(ft, d);
            }
            V::Abs => {
                self.vload(fs);
                self.cvv();
                self.f.vconst([!SIGN; 4]).v(V128_AND);
                self.vwrite(ft, d);
            }
            V::Clip => {
                self.vload(fs);
                self.cvv();
                self.f.set(a);
                self.vload(ft);
                self.cvv();
                self.f.tee(b).get(b).shuffle(bcast(3)).v(F32X4_ABS).set(b);
                self.f.get(a).get(b).v(F32X4_GT).v(I32X4_BITMASK).set(self.l_u);
                self.f.get(a).get(b).v(F32X4_NEG).v(F32X4_LT).v(I32X4_BITMASK).set(self.l_w);
                self.vb();
                self.vb();
                self.f.mem(I32_LOAD, off::VU_CLIP as u32).i32c(6).op(I32_SHL);
                let (g, l) = (self.l_u, self.l_w);
                for (x, bit, sh) in [(g, 1, 0), (g, 2, 1), (g, 4, 2), (l, 1, 1), (l, 2, 2), (l, 4, 3)] {
                    self.f.get(x).i32c(bit).op(I32_AND);
                    if sh != 0 {
                        self.f.i32c(sh).op(I32_SHL);
                    }
                    self.f.op(I32_OR);
                }
                self.f.u32c(0xFF_FFFF).op(I32_AND).mem(I32_STORE, off::VU_CLIP as u32);
            }
            V::Nop => {}
            V::Move => {
                self.vload(fs);
                self.vwrite(ft, d);
            }
            V::Mr32 => {
                self.vload(fs);
                self.f.tee(a).get(a).shuffle([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3]);
                self.vwrite(ft, d);
            }
            V::Div | V::Rsqrt => {
                let fsf = (op >> 21) & 3;
                let ftf = (op >> 23) & 3;
                let (ua, ub) = (self.l_u, self.l_w);
                self.lane_cv(fs, fsf);
                self.f.set(ua);
                self.lane_cv(ft, ftf);
                self.f.set(ub);
                self.f.get(ub).u32c(!SIGN).op(I32_AND).op(I32_EQZ);
                self.f.if_();
                {
                    // q = sign | MAX, flag I (0/0) or D
                    if v == V::Div {
                        self.f.get(ua).get(ub).op(I32_XOR);
                    } else {
                        self.f.get(ua);
                    }
                    self.f.u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
                    self.f.i32c(0x10).i32c(0x20).get(ua).u32c(!SIGN).op(I32_AND).op(I32_EQZ).op(SELECT).set(self.l_t);
                    self.commit_q(None);
                }
                self.f.else_();
                {
                    self.f.get(ua).op(F32_REINTERPRET_I32).op(F64_PROMOTE_F32);
                    self.f.get(ub).op(F32_REINTERPRET_I32).op(F64_PROMOTE_F32);
                    if v == V::Rsqrt {
                        self.f.op(F64_ABS).op(F64_SQRT);
                    }
                    self.f.op(F64_DIV);
                    self.clamp64s();
                    if v == V::Div {
                        self.commit_q(Some(0));
                    } else {
                        // flag I when b < 0
                        self.f.set(self.l_u);
                        self.f.get(ub).i32c(31).op(I32_SHR_U).i32c(4).op(I32_SHL).set(self.l_t);
                        self.f.get(self.l_u);
                        self.commit_q(None);
                    }
                }
                self.f.end();
            }
            V::Sqrt => {
                let ftf = (op >> 23) & 3;
                let ub = self.l_w;
                self.lane_cv(ft, ftf);
                self.f.set(ub);
                // flag I when b < 0 (b non-zero with the sign set)
                self.f.get(ub).i32c(31).op(I32_SHR_U).get(ub).u32c(!SIGN).op(I32_AND).i32c(0).op(I32_NE).op(I32_AND);
                self.f.i32c(4).op(I32_SHL).set(self.l_t);
                self.f.get(ub).u32c(!SIGN).op(I32_AND).op(F32_REINTERPRET_I32).op(F32_SQRT).op(I32_REINTERPRET_F32);
                self.commit_q(None);
            }
            V::Qmfc2 => {
                let (rt, rd) = (ft, fs);
                if rt != 0 {
                    self.vb();
                    self.f.mem(I64_LOAD, vf(rd));
                    self.w64(rt);
                    self.f.get(L_EE);
                    self.vb();
                    self.f.mem(I64_LOAD, vf(rd) + 8).mem(I64_STORE, (off::GPR + 16 * rt + 8) as u32);
                }
            }
            V::Qmtc2 => {
                let (rt, rd) = (ft, fs);
                if rd != 0 {
                    self.vb();
                    self.r64(rt as u8);
                    self.f.mem(I64_STORE, vf(rd));
                    self.vb();
                    if rt == 0 {
                        self.f.i64c(0);
                    } else {
                        self.f.get(L_EE).mem(I64_LOAD, (off::GPR + 16 * rt + 8) as u32);
                    }
                    self.f.mem(I64_STORE, vf(rd) + 8);
                }
            }
            V::Cfc2 => {
                let (rt, rd) = (ft, fs);
                let ld = |e: &mut Self, o: usize, mask: u32| {
                    e.vb();
                    e.f.mem(I32_LOAD, o as u32);
                    if mask != u32::MAX {
                        e.f.u32c(mask).op(I32_AND);
                    }
                };
                match rd {
                    0..=15 => {
                        self.vb();
                        self.f.mem(I32_LOAD16_U, (off::VU_VI + 2 * rd) as u32);
                    }
                    16 => ld(self, off::VU_STATUS, 0xFFF),
                    17 => ld(self, off::VU_MAC, 0xFFFF),
                    18 => ld(self, off::VU_CLIP, 0xFF_FFFF),
                    20 => ld(self, off::VU_R, u32::MAX),
                    21 => ld(self, off::VU_I, u32::MAX),
                    22 => ld(self, off::VU_Q, u32::MAX),
                    23 => ld(self, off::VU_P, u32::MAX),
                    26 => ld(self, off::VU_TPC, u32::MAX),
                    27 => {
                        self.vb();
                        self.f.mem(I32_LOAD16_U, off::VU_CMSAR as u32);
                    }
                    28 => ld(self, off::VU_FBRST, u32::MAX),
                    _ => {
                        self.f.i32c(0);
                    }
                }
                self.w32(rt);
            }
            V::Ctc2 => {
                let (rt, rd) = (ft as u8, fs);
                match rd {
                    1..=15 => {
                        self.vb();
                        self.r32(rt);
                        self.f.mem(I32_STORE16, (off::VU_VI + 2 * rd) as u32);
                    }
                    16 => {
                        self.vb();
                        self.vb();
                        self.f.mem(I32_LOAD, off::VU_STATUS as u32).i32c(0x3F).op(I32_AND);
                        self.r32(rt);
                        self.f.u32c(0xFC0).op(I32_AND).op(I32_OR).mem(I32_STORE, off::VU_STATUS as u32);
                    }
                    18 => {
                        self.vb();
                        self.r32(rt);
                        self.f.u32c(0xFF_FFFF).op(I32_AND).mem(I32_STORE, off::VU_CLIP as u32);
                    }
                    20 => {
                        self.vb();
                        self.r32(rt);
                        self.f.u32c(0x7F_FFFF).op(I32_AND).u32c(0x3F80_0000).op(I32_OR).mem(I32_STORE, off::VU_R as u32);
                    }
                    21 | 22 => {
                        self.vb();
                        self.r32(rt);
                        let o = if rd == 21 { off::VU_I } else { off::VU_Q };
                        self.f.mem(I32_STORE, o as u32);
                    }
                    27 => {
                        self.vb();
                        self.r32(rt);
                        self.f.mem(I32_STORE16, off::VU_CMSAR as u32);
                    }
                    _ => {}
                }
            }
        }
    }

    /// LQC2 / SQC2: RAM and scratchpad inline, anything else through the handler.
    pub(super) fn lsqc2(&mut self, i: &Ins, gk: usize) {
        let store = i.h == H::h_sqc2;
        let ft = (i.rt & 31) as usize;
        self.vu_probe();
        self.r32(i.rs);
        self.f.u32c(i.imm).op(I32_ADD).i32c(-16).op(I32_AND).set(self.l_a);
        self.ram_test();
        self.f.if_();
        {
            if store {
                self.f.get(self.l_p);
                self.vload(ft);
                self.f.vmem(V128_STORE, self.a.ram);
                self.code_check(i);
            } else if ft != 0 {
                self.vb();
                self.f.get(self.l_p).vmem(V128_LOAD, self.a.ram).vmem(V128_STORE, vf(ft));
            }
        }
        self.f.else_();
        {
            self.spr_test();
            self.f.if_();
            if store {
                self.spr_addr();
                self.vload(ft);
                self.f.vmem(V128_STORE, self.a.spr);
            } else if ft != 0 {
                self.vb();
                self.spr_addr();
                self.f.vmem(V128_LOAD, self.a.spr).vmem(V128_STORE, vf(ft));
            }
            self.f.else_();
            let rs = [i.rs as usize & 31];
            self.call_handler(i, gk, &rs, &[]);
            self.f.end();
        }
        self.f.end();
    }
}
