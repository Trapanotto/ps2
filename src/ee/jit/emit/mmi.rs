//! Inline MMI (primary opcode 0x1C), the SA moves (MFSA / MTSA / MTSAB / MTSAH) and plain
//! MFC0 / MTC0, bit-exact with `crate::ee::mmi::execute` and the interpreter.
//!
//! 128-bit GPRs are split: the low 64 bits live in the region's i64 locals, the upper 64
//! bits stay in `Ee::gpr` (likewise HI / LO: HI1 / LO1 are the upper halves). Parallel
//! operations assemble a v128 from both halves (`v128.load` + `i64x2.replace_lane 0`),
//! compute with WebAssembly SIMD and write the result back the same way
//! (`v128.store64_lane 1` + `i64x2.extract_lane 0`). Operations on 64-bit halves and
//! the multiply / divide family use scalar code. Every input is read before any output is
//! written (rd may equal rs / rt).

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::super::off;
use super::super::wasm::{op::*, simd::*, I32, I64, V128};
use super::{Em, Ins, HI, LO};

/// Debug knob for the fuzzer: deliberately mistranslate one MMI case (0 = none; see
/// `broken`).
pub static BREAK_MMI: AtomicU32 = AtomicU32::new(0);
/// Inline MMI / SA moves / plain COP0 moves (off: the helper calls, for comparisons).
pub static INLINE: AtomicBool = AtomicBool::new(true);

fn broken(k: u32) -> bool {
    BREAK_MMI.load(Ordering::Relaxed) == k
}

pub(crate) fn enabled() -> bool {
    INLINE.load(Ordering::Relaxed)
}

/// MFSA / MTSA / MTSAB / MTSAH (decoded as `h_generic`, block-continuing).
pub(crate) fn is_sa_op(op: u32) -> bool {
    match op >> 26 {
        0x00 => matches!(op & 0x3F, 0x28 | 0x29),
        0x01 => matches!((op >> 16) & 31, 0x18 | 0x19),
        _ => false,
    }
}

/// COP0 registers MTC0 writes as a plain word (`Ee::op_cop0`), among those that do not end
/// the block.
fn mtc0_plain(rd: usize) -> bool {
    use super::super::super::cop0::*;
    !matches!(rd, INDEX | RANDOM | ENTRYLO0 | ENTRYLO1 | CONTEXT | PAGEMASK | WIRED | BADVADDR | COUNT | ENTRYHI | COMPARE | STATUS | CAUSE | PRID | 25)
}

/// MTC0 that is decoded as a block-continuing `h_generic` and writes a plain word.
pub(crate) fn is_mtc0_plain(op: u32) -> bool {
    op >> 26 == 0x10 && (op >> 21) & 31 == 0x04 && mtc0_plain(((op >> 11) & 31) as usize)
}

/// MFC0 (`h_mfc0`) of a register that reads as stored (not Count / Cause / Random).
pub(crate) fn is_mfc0_plain(op: u32) -> bool {
    use super::super::super::cop0::{CAUSE, COUNT, RANDOM};
    // 25: the performance counters (MFPS / MFPC) count cycles and are caught up on access.
    !matches!(((op >> 11) & 31) as usize, CAUSE | COUNT | RANDOM | 25)
}

/// Cycle cost of MMI instruction `op` (`mmi::execute`).
pub(crate) fn cost(op: u32) -> u64 {
    let sub = (op >> 6) & 31;
    match op & 0x3F {
        0x00 | 0x01 | 0x20 | 0x21 | 0x18 | 0x19 => 4,
        0x1A | 0x1B => 37,
        0x09 => match sub {
            0x00 | 0x04 | 0x0C | 0x10 | 0x11 | 0x14 | 0x15 | 0x1C => 4,
            0x0D | 0x1D => 37,
            _ => 1,
        },
        0x29 => match sub {
            0x00 | 0x0C => 4,
            0x0D => 37,
            _ => 1,
        },
        _ => 1,
    }
}

/// Byte selectors of an `i8x16.shuffle` that builds `bits`-wide lanes from (operand,
/// lane) pairs (operand 0 = pushed first).
fn sh(bits: u32, sel: &[(u8, u8)]) -> [u8; 16] {
    let w = (bits / 8) as u8;
    let mut out = [0u8; 16];
    for (i, &(s, l)) in sel.iter().enumerate() {
        for k in 0..w {
            out[i * w as usize + k as usize] = s * 16 + l * w + k;
        }
    }
    out
}

/// One-operand lane permutation: output lane i = input lane idx[i].
fn perm(bits: u32, idx: &[u8]) -> [u8; 16] {
    let sel: Vec<(u8, u8)> = idx.iter().map(|&l| (0, l)).collect();
    sh(bits, &sel)
}

fn splat(v: u32) -> [u32; 4] {
    [v; 4]
}

/// Scratch locals of inline MMI code.
#[derive(Clone, Copy, Default)]
pub(crate) struct MmiLocals {
    pub v: [u32; 8],
    pub i: [u32; 10],
    pub j: [u32; 6],
}

impl MmiLocals {
    pub fn alloc(f: &mut super::super::wasm::Func) -> Self {
        Self { v: core::array::from_fn(|_| f.local(V128)), i: core::array::from_fn(|_| f.local(I32)), j: core::array::from_fn(|_| f.local(I64)) }
    }
}

impl Em<'_> {
    // ---- 128-bit register access ----------------------------------------------------------

    /// Push GPR `r` (or HI / LO) as v128.
    fn v_get(&mut self, r: usize) {
        if r == 0 {
            self.f.vconst([0; 4]);
            return;
        }
        let o = self.mem_gpr_lo(r);
        self.ee();
        self.f.vmem(V128_LOAD, o);
        self.f.get(self.reg[r]).vlane(I64X2_REPLACE_LANE, 0);
    }
    /// Pop a v128 into GPR `r` (or HI / LO); r0 discards it.
    fn v_set(&mut self, r: usize) {
        if r == 0 {
            self.f.op(DROP);
            return;
        }
        let t = self.ml.v[7];
        self.f.set(t);
        let o = self.mem_gpr_lo(r) + 8;
        self.ee();
        self.f.get(t).vmem_lane(V128_STORE64_LANE, o, 1);
        self.f.get(t).vlane(I64X2_EXTRACT_LANE, 0).set(self.reg[r]);
    }
    /// Push the low 64 bits of GPR `r` (or HI / LO).
    fn lo64(&mut self, r: usize) {
        if r == 0 {
            self.f.i64c(0);
        } else {
            self.f.get(self.reg[r]);
        }
    }
    /// Pop an i64 into the low 64 bits of GPR `r` (or HI / LO).
    fn set_lo64(&mut self, r: usize) {
        if r == 0 {
            self.f.op(DROP);
        } else {
            self.f.set(self.reg[r]);
        }
    }
    /// Push the upper 64 bits of GPR `r` (or HI / LO).
    fn hi64(&mut self, r: usize) {
        if r == 0 {
            self.f.i64c(0);
        } else {
            let o = self.mem_gpr_lo(r) + 8;
            self.ee();
            self.f.mem(I64_LOAD, o);
        }
    }
    /// Store i64 local `l` into the upper 64 bits of GPR `r` (or HI / LO).
    fn set_hi64(&mut self, r: usize, l: u32) {
        if r != 0 {
            let o = self.mem_gpr_lo(r) + 8;
            self.ee();
            self.f.get(l).mem(I64_STORE, o);
        }
    }
    /// Push 32-bit word `k` (0..4) of GPR `r` (or HI / LO).
    fn word(&mut self, r: usize, k: u32) {
        if r == 0 {
            self.f.i32c(0);
            return;
        }
        match k {
            0 => {
                self.f.get(self.reg[r]).op(I32_WRAP_I64);
            }
            1 => {
                self.f.get(self.reg[r]).i64c(32).op(I64_SHR_U).op(I32_WRAP_I64);
            }
            _ => {
                let o = self.mem_gpr_lo(r) + 4 * k;
                self.ee();
                self.f.mem(I32_LOAD, o);
            }
        }
    }
    /// Write `sx(l as u32)` (i64 local `l`, low word) into 64-bit half `h` of `r`.
    fn set_half_sx(&mut self, r: usize, h: u32, l: u32, shift: bool) {
        let push = |e: &mut Self| {
            e.f.get(l);
            if shift {
                e.f.i64c(32).op(I64_SHR_U);
            }
            e.f.op(I32_WRAP_I64).op(I64_EXTEND_I32_S);
        };
        if h == 0 {
            push(self);
            self.set_lo64(r);
        } else if r != 0 {
            let o = self.mem_gpr_lo(r) + 8;
            self.ee();
            push(self);
            self.f.mem(I64_STORE, o);
        }
    }

    /// `rd = op(rs, rt)` on whole registers (SIMD instructions in order).
    fn vbin(&mut self, rs: usize, rt: usize, rd: usize, ops: &[u32]) {
        if rd == 0 {
            return;
        }
        self.v_get(rs);
        self.v_get(rt);
        for &o in ops {
            self.f.v(o);
        }
        self.v_set(rd);
    }
    /// `rd = op(rt)`.
    fn vun(&mut self, rt: usize, rd: usize, emit: impl Fn(&mut Self)) {
        if rd == 0 {
            return;
        }
        self.v_get(rt);
        emit(self);
        self.v_set(rd);
    }
    /// `rd = shuffle(x, y)`.
    fn vshuf(&mut self, x: usize, y: usize, rd: usize, lanes: [u8; 16]) {
        if rd == 0 {
            return;
        }
        self.v_get(x);
        self.v_get(y);
        self.f.shuffle(lanes);
        self.v_set(rd);
    }
    /// `rd = permutation of rt`.
    fn vperm(&mut self, rt: usize, rd: usize, lanes: [u8; 16]) {
        if rd == 0 {
            return;
        }
        let t = self.ml.v[0];
        self.v_get(rt);
        self.f.tee(t).get(t).shuffle(lanes);
        self.v_set(rd);
    }

    /// 32-bit division with the R5900 edge cases (`mmi::div_s` / `div_u`): i32 locals
    /// `x`, `y` -> `q`, `r`.
    fn div32(&mut self, x: u32, y: u32, q: u32, r: u32, signed: bool) {
        self.f.get(y).op(I32_EQZ);
        self.f.if_();
        {
            if broken(5) {
                self.f.i32c(0).set(q);
            } else if signed {
                self.f.i32c(1).i32c(-1).get(x).i32c(0).op(I32_LT_S).op(SELECT).set(q);
            } else {
                self.f.i32c(-1).set(q);
            }
            self.f.get(x).set(r);
        }
        self.f.else_();
        if signed {
            self.f.get(x).i32c(i32::MIN).op(I32_EQ).get(y).i32c(-1).op(I32_EQ).op(I32_AND);
            self.f.if_();
            self.f.i32c(i32::MIN).set(q).i32c(0).set(r);
            self.f.else_();
            self.f.get(x).get(y).op(I32_DIV_S).set(q);
            self.f.get(x).get(y).op(I32_REM_S).set(r);
            self.f.end();
        } else {
            self.f.get(x).get(y).op(I32_DIV_U).set(q);
            self.f.get(x).get(y).op(I32_REM_U).set(r);
        }
        self.f.end();
    }

    // ---- instructions ---------------------------------------------------------------------

    /// MFSA / MTSA / MTSAB / MTSAH.
    pub(super) fn sa_op(&mut self, i: &Ins) {
        let op = i.op;
        let rd = i.rd as usize & 31;
        let sa = off::SA as u32;
        if op >> 26 == 0 {
            if op & 0x3F == 0x28 {
                // MFSA: rd = SA (zero-extended into the low 64 bits).
                if rd != 0 {
                    self.ee();
                    self.f.mem(I64_LOAD32_U, sa);
                    self.w64(rd);
                }
            } else {
                // MTSA
                self.ee();
                self.r32(i.rs);
                self.f.mem(I32_STORE, sa);
            }
            return;
        }
        // MTSAB: SA = ((rs ^ imm) & 15) * 8; MTSAH: ((rs ^ imm) & 7) * 16.
        let (m, s) = if (op >> 16) & 31 == 0x18 { (0xF, 3) } else { (0x7, 4) };
        let s = if broken(8) { s + 1 } else { s };
        self.ee();
        self.r32(i.rs);
        self.f.u32c(op).op(I32_XOR).i32c(m).op(I32_AND).i32c(s).op(I32_SHL);
        self.f.mem(I32_STORE, sa);
    }

    /// MFC0 of a plain register (`is_mfc0_plain`): rt = sx(cop0[rd]).
    pub(super) fn mfc0_plain(&mut self, i: &Ins) {
        let rt = i.rt as usize & 31;
        if rt != 0 {
            self.ee();
            self.f.mem(I64_LOAD32_S, (off::COP0 + 4 * (i.rd as usize & 31)) as u32);
            self.w64(rt);
        }
    }

    /// MTC0 to a plain register (`is_mtc0_plain`): cop0[rd] = rt.
    pub(super) fn mtc0_plain(&mut self, i: &Ins) {
        self.ee();
        self.r32(i.rt);
        self.f.mem(I32_STORE, (off::COP0 + 4 * (i.rd as usize & 31)) as u32);
    }

    /// An MMI instruction (`mmi::execute`).
    pub(super) fn mmi(&mut self, i: &Ins) {
        let op = i.op;
        let (rs, rt, rd) = (i.rs as usize & 31, i.rt as usize & 31, i.rd as usize & 31);
        let sa = (op >> 6) & 31;
        match op & 0x3F {
            f @ (0x00 | 0x01 | 0x20 | 0x21) => self.madd(rs, rt, rd, (f >= 0x20) as u32, f & 1 != 0),
            0x04 => self.plzcw(rs, rd),
            0x08 => self.mmi0(rs, rt, rd, sa),
            0x28 => self.mmi1(rs, rt, rd, sa),
            0x09 => self.mmi2(rs, rt, rd, sa),
            0x29 => self.mmi3(rs, rt, rd, sa),
            0x10 | 0x12 => {
                // MFHI1 / MFLO1: rd (low 64) = HI1 / LO1.
                if rd != 0 {
                    self.hi64(if op & 0x3F == 0x10 { HI } else { LO });
                    self.w64(rd);
                }
            }
            0x11 | 0x13 => {
                // MTHI1 / MTLO1
                let r = if op & 0x3F == 0x11 { HI } else { LO };
                self.lo64(rs);
                self.f.set(self.ml.j[0]);
                self.set_hi64(r, self.ml.j[0]);
            }
            0x18 | 0x19 => {
                // MULT1 / MULTU1
                self.product(rs, rt, 0, op & 1 == 0);
                let p = self.ml.j[0];
                self.f.set(p);
                self.set_half_sx(LO, 1, p, false);
                self.set_half_sx(HI, 1, p, true);
                if rd != 0 {
                    self.set_half_sx(rd, 0, p, false);
                }
            }
            0x1A | 0x1B => {
                // DIV1 / DIVU1
                let [x, y, q, r, ..] = self.ml.i;
                self.word(rs, 0);
                self.f.set(x);
                self.word(rt, 0);
                self.f.set(y);
                self.div32(x, y, q, r, op & 1 == 0);
                let t = self.ml.j[0];
                self.f.get(q).op(I64_EXTEND_I32_S).set(t);
                self.set_hi64(LO, t);
                self.f.get(r).op(I64_EXTEND_I32_S).set(t);
                self.set_hi64(HI, t);
            }
            0x30 => self.pmfhl(rd, sa),
            0x31 => {
                // PMTHL.LW: LO.w0 = rs.w0, HI.w0 = rs.w1, LO.w2 = rs.w2, HI.w2 = rs.w3.
                let [a, l, h, ..] = self.ml.v;
                self.v_get(rs);
                self.f.set(a);
                self.v_get(LO);
                self.f.set(l);
                self.v_get(HI);
                self.f.set(h);
                self.f.get(a).get(l).shuffle(sh(32, &[(0, 0), (1, 1), (0, 2), (1, 3)]));
                self.v_set(LO);
                self.f.get(a).get(h).shuffle(sh(32, &[(0, 1), (1, 1), (0, 3), (1, 3)]));
                self.v_set(HI);
            }
            f @ (0x34 | 0x36 | 0x37 | 0x3C | 0x3E | 0x3F) => {
                let o = match f {
                    0x34 => I16X8_SHL,
                    0x36 => I16X8_SHR_U,
                    0x37 => I16X8_SHR_S,
                    0x3C => I32X4_SHL,
                    0x3E => I32X4_SHR_U,
                    _ => I32X4_SHR_S,
                };
                // (Halfword shifts use sa & 15: WebAssembly masks the count by the lane width.)
                self.vun(rt, rd, |e| {
                    e.f.i32c(sa as i32).v(o);
                });
            }
            _ => {}
        }
    }

    /// Push the 64-bit product of word 0 of `rs` and `rt` (or of the words of half `h`).
    fn product(&mut self, rs: usize, rt: usize, h: u32, signed: bool) {
        let ext = if signed { I64_EXTEND_I32_S } else { I64_EXTEND_I32_U };
        self.word(rs, 2 * h);
        self.f.op(ext);
        self.word(rt, 2 * h);
        self.f.op(ext).op(I64_MUL);
    }

    /// Push the 64-bit accumulator `HI.w[2h] : LO.w[2h]`.
    fn acc(&mut self, h: u32) {
        self.word(HI, 2 * h);
        self.f.op(I64_EXTEND_I32_U).i64c(32).op(I64_SHL);
        self.word(LO, 2 * h);
        self.f.op(I64_EXTEND_I32_U).op(I64_OR);
    }

    /// MADD / MADDU / MADD1 / MADDU1.
    fn madd(&mut self, rs: usize, rt: usize, rd: usize, h: u32, unsigned: bool) {
        let p = self.ml.j[0];
        self.acc(h);
        self.product(rs, rt, 0, !unsigned);
        self.f.op(I64_ADD).set(p);
        self.set_half_sx(LO, h, p, false);
        self.set_half_sx(HI, h, p, true);
        if rd != 0 {
            if broken(4) {
                self.f.get(p).i64c(0xFFFF_FFFF).op(I64_AND);
                self.w64(rd);
            } else {
                self.set_half_sx(rd, 0, p, false);
            }
        }
    }

    /// PLZCW: leading sign bits minus one of both words of the low 64 bits.
    fn plzcw(&mut self, rs: usize, rd: usize) {
        if rd == 0 {
            return;
        }
        let t = self.ml.i[0];
        for k in 0..2 {
            self.word(rs, k);
            self.f.tee(t).get(t).i32c(31).op(I32_SHR_S).op(I32_XOR).op(0x67 /* i32.clz */).i32c(1).op(I32_SUB);
            self.f.op(I64_EXTEND_I32_U);
            if k == 1 {
                self.f.i64c(32).op(I64_SHL).op(I64_OR);
            }
        }
        self.w64(rd);
    }

    fn mmi0(&mut self, rs: usize, rt: usize, rd: usize, sub: u32) {
        let ext_lo = |bits| sh(bits, &(0..(128 / bits) as u8).map(|i| (i & 1, i / 2)).collect::<Vec<_>>());
        let pac = |bits| sh(bits, &(0..(128 / bits) as u8).map(|i| { let h = 64 / bits as u8; if i < h { (0, 2 * i) } else { (1, 2 * (i - h)) } }).collect::<Vec<_>>());
        match sub {
            0x00 => self.vbin(rs, rt, rd, &[I32X4_ADD]),
            0x01 => self.vbin(rs, rt, rd, &[I32X4_SUB]),
            0x02 => self.vbin(rs, rt, rd, &[I32X4_GT_S]),
            0x03 => self.vbin(rs, rt, rd, &[I32X4_MAX_S]),
            0x04 => self.vbin(rs, rt, rd, &[I16X8_ADD]),
            0x05 => self.vbin(rs, rt, rd, &[I16X8_SUB]),
            0x06 => self.vbin(rs, rt, rd, &[I16X8_GT_S]),
            0x07 => self.vbin(rs, rt, rd, &[I16X8_MAX_S]),
            0x08 => self.vbin(rs, rt, rd, &[I8X16_ADD]),
            0x09 => self.vbin(rs, rt, rd, &[I8X16_SUB]),
            0x0A => self.vbin(rs, rt, rd, &[I8X16_GT_S]),
            0x10 | 0x11 => self.sat_w(rs, rt, rd, sub == 0x11),
            0x12 => self.vshuf(rt, rs, rd, ext_lo(32)),
            0x13 => self.vshuf(rt, rs, rd, pac(32)),
            0x14 => self.vbin(rs, rt, rd, &[I16X8_ADD_SAT_S]),
            0x15 => self.vbin(rs, rt, rd, &[I16X8_SUB_SAT_S]),
            0x16 => self.vshuf(rt, rs, rd, ext_lo(16)),
            0x17 => self.vshuf(rt, rs, rd, pac(16)),
            0x18 => self.vbin(rs, rt, rd, &[I8X16_ADD_SAT_S]),
            0x19 => self.vbin(rs, rt, rd, &[I8X16_SUB_SAT_S]),
            0x1A => self.vshuf(rt, rs, rd, ext_lo(8)),
            0x1B => self.vshuf(rt, rs, rd, pac(8)),
            0x1E | 0x1F => {
                // PEXT5 / PPAC5: per word, four masked fields shifted by 3 / 6 / 9 / 16.
                let ppac = sub == 0x1F;
                let t = self.ml.v[0];
                self.vun(rt, rd, |e| {
                    e.f.set(t);
                    let fields: [(u32, i32); 4] = if ppac {
                        [(0xF8, 3), (0xF800, 6), (0xF8_0000, 9), (0x8000_0000, 16)]
                    } else {
                        [(0x1F, 3), (0x3E0, 6), (0x7C00, 9), (0x8000, 16)]
                    };
                    for (k, (m, s)) in fields.into_iter().enumerate() {
                        e.f.get(t).vconst(splat(m)).v(V128_AND).i32c(s).v(if ppac { I32X4_SHR_U } else { I32X4_SHL });
                        if k > 0 {
                            e.f.v(V128_OR);
                        }
                    }
                });
            }
            _ => {}
        }
    }

    /// PADDSW / PSUBSW: signed saturating word add / subtract (no SIMD instruction).
    fn sat_w(&mut self, rs: usize, rt: usize, rd: usize, sub: bool) {
        if rd == 0 {
            return;
        }
        let [a, b, r, ..] = self.ml.v;
        self.v_get(rs);
        self.f.set(a);
        self.v_get(rt);
        self.f.set(b);
        self.f.get(a).get(b).v(if sub { I32X4_SUB } else { I32X4_ADD }).set(r);
        if broken(2) {
            self.f.get(r);
            self.v_set(rd);
            return;
        }
        // Saturated value: MAX for a >= 0, MIN for a < 0.
        self.f.get(a).i32c(31).v(I32X4_SHR_S).vconst(splat(0x7FFF_FFFF)).v(V128_XOR);
        self.f.get(r);
        // Overflow: add (a ^ r) & (b ^ r) < 0; sub (a ^ b) & (a ^ r) < 0.
        if sub {
            self.f.get(a).get(b).v(V128_XOR);
        } else {
            self.f.get(b).get(r).v(V128_XOR);
        }
        self.f.get(a).get(r).v(V128_XOR).v(V128_AND).i32c(31).v(I32X4_SHR_S);
        self.f.v(V128_BITSELECT);
        self.v_set(rd);
    }

    fn mmi1(&mut self, rs: usize, rt: usize, rd: usize, sub: u32) {
        let ext_hi = |bits| sh(bits, &(0..(128 / bits) as u8).map(|i| (i & 1, (64 / bits) as u8 + i / 2)).collect::<Vec<_>>());
        match sub {
            0x01 => self.vun(rt, rd, |e| {
                e.f.v(I32X4_ABS).vconst(splat(0x7FFF_FFFF)).v(I32X4_MIN_U);
            }),
            0x02 => self.vbin(rs, rt, rd, &[I32X4_EQ]),
            0x03 => self.vbin(rs, rt, rd, &[I32X4_MIN_S]),
            0x04 => {
                // PADSBH: low four halfwords subtract, high four add.
                if rd != 0 {
                    let [a, b, ..] = self.ml.v;
                    self.v_get(rs);
                    self.f.set(a);
                    self.v_get(rt);
                    self.f.set(b);
                    self.f.get(a).get(b).v(I16X8_SUB).get(a).get(b).v(I16X8_ADD);
                    self.f.shuffle(sh(16, &[(0, 0), (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6), (1, 7)]));
                    self.v_set(rd);
                }
            }
            0x05 => self.vun(rt, rd, |e| {
                e.f.v(I16X8_ABS).vconst(splat(0x7FFF_7FFF)).v(I16X8_MIN_U);
            }),
            0x06 => self.vbin(rs, rt, rd, &[I16X8_EQ]),
            0x07 => self.vbin(rs, rt, rd, &[I16X8_MIN_S]),
            0x0A => self.vbin(rs, rt, rd, &[I8X16_EQ]),
            0x10 => {
                // PADDUW: min(a, !b) + b saturates at all-ones.
                if rd != 0 {
                    let b = self.ml.v[0];
                    self.v_get(rs);
                    self.v_get(rt);
                    self.f.tee(b).v(V128_NOT).v(I32X4_MIN_U).get(b).v(I32X4_ADD);
                    self.v_set(rd);
                }
            }
            0x11 => {
                // PSUBUW: max(a, b) - b saturates at zero.
                if rd != 0 {
                    let b = self.ml.v[0];
                    self.v_get(rs);
                    self.v_get(rt);
                    self.f.tee(b).v(I32X4_MAX_U).get(b).v(I32X4_SUB);
                    self.v_set(rd);
                }
            }
            0x12 => self.vshuf(rt, rs, rd, ext_hi(32)),
            0x14 => self.vbin(rs, rt, rd, &[I16X8_ADD_SAT_U]),
            0x15 => self.vbin(rs, rt, rd, &[I16X8_SUB_SAT_U]),
            0x16 => self.vshuf(rt, rs, rd, ext_hi(16)),
            0x18 => self.vbin(rs, rt, rd, &[if broken(1) { I8X16_ADD } else { I8X16_ADD_SAT_U }]),
            0x19 => self.vbin(rs, rt, rd, &[I8X16_SUB_SAT_U]),
            0x1A => self.vshuf(rt, rs, rd, ext_hi(8)),
            0x1B => self.qfsrv(rs, rt, rd),
            _ => {}
        }
    }

    /// QFSRV: rd = low 128 bits of (rs:rt) >> (SA & 127), on 64-bit words.
    fn qfsrv(&mut self, rs: usize, rt: usize, rd: usize) {
        if rd == 0 {
            return;
        }
        let [q, r, ..] = self.ml.i;
        let [b0, b1, a0, a1, x0, n] = self.ml.j;
        let (x1, x2) = (self.l_x, self.l_y);
        self.ee();
        self.f.mem(I32_LOAD, off::SA as u32);
        if broken(3) {
            self.f.i32c(8).op(I32_ADD);
        }
        self.f.i32c(0x7F).op(I32_AND).tee(r).i32c(6).op(I32_SHR_U).set(q);
        self.f.get(r).i32c(63).op(I32_AND).tee(r).op(I64_EXTEND_I32_U).set(n);
        self.lo64(rt);
        self.f.set(b0);
        self.hi64(rt);
        self.f.set(b1);
        self.lo64(rs);
        self.f.set(a0);
        self.hi64(rs);
        self.f.set(a1);
        // Words q, q + 1, q + 2 of the 256-bit value (rs:rt).
        self.f.get(b1).get(b0).get(q).op(SELECT).set(x0);
        self.f.get(a0).get(b1).get(q).op(SELECT).set(x1);
        self.f.get(a1).get(a0).get(q).op(SELECT).set(x2);
        for (lo, hi, dst) in [(x0, x1, b0), (x1, x2, b1)] {
            self.f.get(lo).get(n).op(I64_SHR_U).get(hi).i64c(64).get(n).op(I64_SUB).op(I64_SHL).op(I64_OR);
            self.f.get(lo).get(r).op(SELECT).set(dst);
        }
        self.f.get(b0);
        self.w64(rd);
        self.set_hi64(rd, b1);
    }

    fn mmi2(&mut self, rs: usize, rt: usize, rd: usize, sub: u32) {
        match sub {
            0x00 => self.pmulw(rs, rt, rd, 1, true),
            0x04 => self.pmulw(rs, rt, rd, 2, true),
            0x0C => self.pmulw(rs, rt, rd, 0, true),
            0x02 | 0x03 => self.shift_vw(rs, rt, rd, if sub == 2 { I32_SHL } else { I32_SHR_U }),
            0x08 => {
                if rd != 0 {
                    self.v_get(HI);
                    self.v_set(rd);
                }
            }
            0x09 => {
                if rd != 0 {
                    self.v_get(LO);
                    self.v_set(rd);
                }
            }
            // PINTH: halfwords rt.h[i], rs.h[4 + i] interleaved.
            0x0A => self.vshuf(rt, rs, rd, sh(16, &[(0, 0), (1, 4), (0, 1), (1, 5), (0, 2), (1, 6), (0, 3), (1, 7)])),
            0x0D => self.pdivw(rs, rt, true),
            // PCPYLD: rd = rt.d0 | rs.d0 << 64.
            0x0E => self.vshuf(rt, rs, rd, sh(64, &[(0, 0), (1, 0)])),
            0x10 => self.hmul(rs, rt, rd, 1),
            0x11 => self.hmul(rs, rt, rd, 3),
            0x12 => self.vbin(rs, rt, rd, &[V128_AND]),
            0x13 => self.vbin(rs, rt, rd, &[V128_XOR]),
            0x14 => self.hmul(rs, rt, rd, 2),
            0x15 => self.hmul(rs, rt, rd, 4),
            0x1A => self.vperm(rt, rd, perm(16, &[2, 1, 0, 3, 6, 5, 4, 7])),
            0x1B => self.vperm(rt, rd, perm(16, &[3, 2, 1, 0, 7, 6, 5, 4])),
            0x1C => self.hmul(rs, rt, rd, 0),
            0x1D => self.pdivbw(rs, rt),
            0x1E => self.vperm(rt, rd, perm(32, &[2, 1, 0, 3])),
            0x1F => self.vperm(rt, rd, perm(32, &[1, 2, 0, 3])),
            _ => {}
        }
    }

    fn mmi3(&mut self, rs: usize, rt: usize, rd: usize, sub: u32) {
        match sub {
            0x00 => self.pmulw(rs, rt, rd, 1, false),
            0x03 => self.shift_vw(rs, rt, rd, I32_SHR_S),
            0x08 | 0x09 => {
                // PMTHI / PMTLO
                self.v_get(rs);
                self.v_set(if sub == 0x08 { HI } else { LO });
            }
            // PINTEH: halfwords rt.h[2i], rs.h[2i] interleaved.
            0x0A => self.vshuf(rt, rs, rd, sh(16, &[(0, 0), (1, 0), (0, 2), (1, 2), (0, 4), (1, 4), (0, 6), (1, 6)])),
            0x0C => self.pmulw(rs, rt, rd, 0, false),
            0x0D => self.pdivw(rs, rt, false),
            // PCPYUD: rd = rs.d1 | rt.d1 << 64.
            0x0E => self.vshuf(rs, rt, rd, sh(64, &[(0, 1), (1, 1)])),
            0x12 => self.vbin(rs, rt, rd, &[V128_OR]),
            0x13 => self.vbin(rs, rt, rd, &[V128_OR, V128_NOT]),
            0x1A => self.vperm(rt, rd, perm(16, &[0, 2, 1, 3, 4, 6, 5, 7])),
            0x1B => self.vperm(rt, rd, perm(16, &[0, 0, 0, 0, 4, 4, 4, 4])),
            0x1E => self.vperm(rt, rd, perm(32, &[0, 2, 1, 3])),
            _ => {}
        }
    }

    /// PSLLVW / PSRLVW / PSRAVW: word 0 of each half shifted by rs's word (& 31), sign-extended.
    fn shift_vw(&mut self, rs: usize, rt: usize, rd: usize, o: u8) {
        if rd == 0 {
            return;
        }
        let [r0, r1, ..] = self.ml.j;
        for (h, dst) in [(0, r0), (1, r1)] {
            self.word(rt, 2 * h);
            self.word(rs, 2 * h);
            self.f.op(o).op(I64_EXTEND_I32_S).set(dst);
        }
        self.f.get(r0);
        self.w64(rd);
        self.set_hi64(rd, r1);
    }

    /// PMULTW / PMADDW / PMSUBW / PMULTUW / PMADDUW (mode 0 mult, 1 madd, 2 msub).
    fn pmulw(&mut self, rs: usize, rt: usize, rd: usize, mode: u32, signed: bool) {
        let [r0, r1, ..] = self.ml.j;
        for (h, dst) in [(0, r0), (1, r1)] {
            if mode != 0 {
                self.acc(h);
            }
            self.product(rs, rt, h, signed);
            match mode {
                1 => {
                    self.f.op(I64_ADD);
                }
                2 => {
                    self.f.op(I64_SUB);
                }
                _ => {}
            }
            self.f.set(dst);
        }
        for (h, r) in [(0, r0), (1, r1)] {
            self.set_half_sx(LO, h, r, false);
            self.set_half_sx(HI, h, r, true);
        }
        if rd != 0 {
            self.f.get(r0);
            self.w64(rd);
            self.set_hi64(rd, r1);
        }
    }

    /// Halfword multiplies (`mmi::hmul`): 0 PMULTH, 1 PMADDH, 2 PMSUBH, 3 PHMADH, 4 PHMSBH.
    fn hmul(&mut self, rs: usize, rt: usize, rd: usize, mode: u32) {
        let [a, b, l, h, nlo, nhi, d, _] = self.ml.v;
        self.v_get(rs);
        self.f.set(a);
        self.v_get(rt);
        self.f.set(b);
        // Products p0..p3 / p4..p7 as words.
        self.f.get(a).get(b).v(I32X4_EXTMUL_LOW_I16X8_S).set(l);
        self.f.get(a).get(b).v(I32X4_EXTMUL_HIGH_I16X8_S).set(h);
        if mode < 3 {
            // LO = [p0, p1, p4, p5], HI = [p2, p3, p6, p7] (accumulated for madd / msub).
            for (dst, reg, sel) in [(nlo, LO, [(0, 0), (0, 1), (1, 0), (1, 1)]), (nhi, HI, [(0, 2), (0, 3), (1, 2), (1, 3)])] {
                if mode != 0 {
                    self.v_get(reg);
                }
                self.f.get(l).get(h).shuffle(sh(32, &sel));
                match mode {
                    1 => {
                        self.f.v(I32X4_ADD);
                    }
                    2 => {
                        self.f.v(I32X4_SUB);
                    }
                    _ => {}
                }
                self.f.set(dst);
            }
        } else {
            // Even / odd products, pairwise sums (differences) into words 0 and 2.
            self.f.get(l).get(h).shuffle(sh(32, &[(0, 0), (0, 2), (1, 0), (1, 2)])).set(nlo);
            self.f.get(l).get(h).shuffle(sh(32, &[(0, 1), (0, 3), (1, 1), (1, 3)])).set(nhi);
            if mode == 3 {
                self.f.get(nlo).get(nhi).v(I32X4_ADD).set(d);
            } else if broken(7) {
                self.f.get(nlo).get(nhi).v(I32X4_SUB).set(d);
            } else {
                self.f.get(nhi).get(nlo).v(I32X4_SUB).set(d);
            }
            // LO = [d0, p1, d2, p5], HI = [d1, p3, d3, p7].
            self.f.get(d).get(nhi).shuffle(sh(32, &[(0, 0), (1, 0), (0, 2), (1, 2)])).set(nlo);
            self.f.get(d).get(nhi).shuffle(sh(32, &[(0, 1), (1, 1), (0, 3), (1, 3)])).set(nhi);
        }
        self.f.get(nlo);
        self.v_set(LO);
        self.f.get(nhi);
        self.v_set(HI);
        if rd != 0 {
            self.f.get(nlo).get(nhi).shuffle(sh(32, &[(0, 0), (1, 0), (0, 2), (1, 2)]));
            self.v_set(rd);
        }
    }

    /// PDIVW / PDIVUW: word 0 of each half; LO / HI halves = sx(quotient / remainder).
    fn pdivw(&mut self, rs: usize, rt: usize, signed: bool) {
        let [x0, y0, x1, y1, q0, r0, q1, r1, ..] = self.ml.i;
        for (h, x, y) in [(0, x0, y0), (1, x1, y1)] {
            self.word(rs, 2 * h);
            self.f.set(x);
            self.word(rt, 2 * h);
            self.f.set(y);
        }
        self.div32(x0, y0, q0, r0, signed);
        self.div32(x1, y1, q1, r1, signed);
        let t = self.ml.j[0];
        for (h, q, r) in [(0, q0, r0), (1, q1, r1)] {
            self.f.get(q).op(I64_EXTEND_I32_U).set(t);
            self.set_half_sx(LO, h, t, false);
            self.f.get(r).op(I64_EXTEND_I32_U).set(t);
            self.set_half_sx(HI, h, t, false);
        }
    }

    /// PDIVBW: the four words of rs by halfword 0 of rt; LO / HI words = quotients /
    /// remainders.
    fn pdivbw(&mut self, rs: usize, rt: usize) {
        let [x0, x1, x2, x3, d, q, r, ..] = self.ml.i;
        let [vq, vr, ..] = self.ml.v;
        for (k, x) in [x0, x1, x2, x3].into_iter().enumerate() {
            self.word(rs, k as u32);
            self.f.set(x);
        }
        self.word(rt, 0);
        self.f.op(I32_EXTEND16_S).set(d);
        self.f.vconst([0; 4]).set(vq);
        self.f.vconst([0; 4]).set(vr);
        for (k, x) in [x0, x1, x2, x3].into_iter().enumerate() {
            self.div32(x, d, q, r, true);
            self.f.get(vq).get(q).vlane(I32X4_REPLACE_LANE, k as u8).set(vq);
            self.f.get(vr).get(r).vlane(I32X4_REPLACE_LANE, k as u8).set(vr);
        }
        self.f.get(vq);
        self.v_set(LO);
        self.f.get(vr);
        self.v_set(HI);
    }

    /// PMFHL.fmt (`mmi::pmfhl`); formats above 4 write nothing.
    fn pmfhl(&mut self, rd: usize, fmt: u32) {
        if rd == 0 || fmt > 4 {
            return;
        }
        if fmt == 2 {
            // SLW: each half's HI.w : LO.w clamped to the signed 32-bit range.
            let [v0, v1, ..] = self.ml.j;
            for (h, v) in [(0, v0), (1, v1)] {
                self.acc(h);
                self.f.set(v);
                if broken(6) {
                    continue;
                }
                self.f.i64c(0x7FFF_FFFF).get(v).get(v).i64c(0x7FFF_FFFF).op(I64_GE_S).op(SELECT).set(v);
                self.f.i64c(-0x8000_0000).get(v).get(v).i64c(-0x8000_0000).op(I64_LE_S).op(SELECT).set(v);
            }
            self.f.get(v0);
            self.w64(rd);
            self.set_hi64(rd, v1);
            return;
        }
        let [l, h, ..] = self.ml.v;
        self.v_get(LO);
        self.f.set(l);
        self.v_get(HI);
        self.f.set(h);
        match fmt {
            0 => {
                self.f.get(l).get(h).shuffle(sh(32, &[(0, 0), (1, 0), (0, 2), (1, 2)]));
            }
            1 => {
                self.f.get(l).get(h).shuffle(sh(32, &[(0, 1), (1, 1), (0, 3), (1, 3)]));
            }
            3 => {
                self.f.get(l).get(h).shuffle(sh(16, &[(0, 0), (0, 2), (1, 0), (1, 2), (0, 4), (0, 6), (1, 4), (1, 6)]));
            }
            _ => {
                // SH: the eight words saturated to halfwords.
                self.f.get(l).get(h).shuffle(sh(64, &[(0, 0), (1, 0)]));
                self.f.get(l).get(h).shuffle(sh(64, &[(0, 1), (1, 1)]));
                self.f.v(I16X8_NARROW_I32X4_S);
            }
        }
        self.v_set(rd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_selectors() {
        assert_eq!(sh(32, &[(0, 0), (1, 0), (0, 1), (1, 1)]), [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]);
        assert_eq!(perm(16, &[1, 0, 2, 3, 4, 5, 6, 7])[..4], [2, 3, 0, 1]);
        assert_eq!(sh(64, &[(0, 1), (1, 1)]), [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]);
    }

    #[test]
    fn costs_match_interpreter() {
        // Every MMI encoding costs what `mmi::execute` returns.
        let mut ee = crate::ee::Ee::new();
        for f in 0..64u32 {
            for sub in 0..32u32 {
                let op = (0x1C << 26) | (1 << 21) | (2 << 16) | (3 << 11) | (sub << 6) | f;
                assert_eq!(crate::ee::mmi::execute(&mut ee, op) as u64, cost(op), "{op:08x}");
            }
        }
    }
}
