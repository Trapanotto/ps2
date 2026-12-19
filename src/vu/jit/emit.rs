//! Region -> WebAssembly function (see `jit/mod.rs` for the execution contract).
//!
//! Function type: `(vu i32, ctx i32, data i32, bus i32, entry i32) -> i32` (exit code).
//! The body is a dispatch loop (`br_table` on the block index). VU registers stay in memory
//! (`Vu`); the cycle counter and the instruction count live in locals.
//!
//! Per instruction pair the generated code does what `Vu::step` does, with the pipelines
//! handled as follows:
//!
//! * **Stalls**: a read field can only stall if it was written by one of the previous three
//!   pairs (`vf_ready <= cycles + 3` always holds at a pair boundary). Such fields are known
//!   statically inside a block; for the first three pairs of a block the fields not written
//!   in the block are checked against `Vu::vf_ready` too. Q / P stalls compare with the
//!   pending results in `JitCtx`.
//! * **Flag pipeline**: flag results of the block are kept in locals and applied in issue
//!   order: statically four pairs after issue (they are due by then whatever the stalls),
//!   or earlier by a flag-reading / -writing instruction if due at its cycle (run-time check).
//!   Entries still pending at the end of a block go to `JitCtx::ring`, which the next block
//!   applies at its fourth pair (all due by then) or when it reads flags. Applying a due
//!   entry later than the interpreter does is invisible as long as nothing reads the flags
//!   in between, which is what the rules above guarantee.
//! * **Q / P**: `JitCtx` holds the pending result; it is committed when something reads Q,
//!   P or the status flags (if due) and before a new DIV / EFU operation issues.
//! * **VI branch hazard**: the old value of a VI register written by the previous pair is
//!   kept in a local (in `JitCtx::vi_prev_*` across blocks).

use super::super::lower::{efu_latency, lower_reads, special_idx};
use super::super::upper::{dest, upper_reads, ACC};
use super::off;
use super::plan::{branch, Br, Plan, Term, CMASK, IBIT};
use crate::ee::jit::vfloat::{self, bcast, dmask, ClampLocals, MAXF, SIGN};
use crate::ee::jit::wasm::{op::*, simd::*, Func, Label, F64, I32, I64, V128};
use core::sync::atomic::{AtomicU32, Ordering};

pub const EXIT_CONT: i32 = 0;
pub const EXIT_END: i32 = 1;
pub const EXIT_CAP: i32 = 2;

/// Ring entry field value meaning "no MAC / clip result".
pub const NONE: u32 = u32::MAX;

/// Debug knobs for the fuzzer (deliberate mistranslations that must be detected):
/// bit 0 MADD computes MSUB, bit 1 flag latency 3 instead of 4, bit 2 the VI branch hazard
/// is ignored, bit 3 IADD computes ISUB, bit 4 in-block VF stalls are ignored, bit 5 Q is
/// committed one cycle early.
pub static BREAK: AtomicU32 = AtomicU32::new(0);

fn brk(bit: u32) -> bool {
    BREAK.load(Ordering::Relaxed) & bit != 0
}

const P_VU: u32 = 0;
const P_CTX: u32 = 1;
const P_DATA: u32 = 2;
const P_BUS: u32 = 3;
const P_ENTRY: u32 = 4;

/// Imported helpers.
#[derive(Clone, Copy)]
pub struct Imports {
    pub xgkick: u32,
    pub efu: u32,
}

impl Imports {
    pub fn declare(m: &mut crate::ee::jit::wasm::Module) -> Self {
        let t_kick = m.sig(&[I32, I32], &[]);
        let t_efu = m.sig(&[I32, I32, I32, I32], &[I32]);
        Self { xgkick: m.import("ps2vu1_xgkick", t_kick), efu: m.import("ps2vu1_efu", t_efu) }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ar {
    Add,
    Sub,
    Mul,
    Madd,
    Msub,
    Max,
    Min,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Src {
    Bc(u8),
    Q,
    I,
    Vec,
}

/// Upper instruction forms (`Vu::exec_upper`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum U {
    Arith(Ar, Src, usize),
    /// OPMULA (ACC, false) / OPMSUB (fd, true).
    Opm(usize, bool),
    Ftoi(u32),
    Itof(u32),
    Abs,
    Clip,
    Nop,
}

fn udecode(op: u32) -> U {
    use Ar::*;
    use Src::*;
    let fd = ((op >> 6) & 31) as usize;
    let bc = Bc((op & 3) as u8);
    let a = |k, s| U::Arith(k, s, fd);
    let acc = |k, s| U::Arith(k, s, ACC);
    match op & 0x3F {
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
        0x2E => U::Opm(fd, true),
        0x2F => a(Min, Vec),
        0x3C..=0x3F => {
            let idx = ((op >> 4) & 0x7C) | (op & 3);
            let shift = [0, 4, 12, 15][(op & 3) as usize];
            match idx {
                0x00..=0x03 => acc(Add, bc),
                0x04..=0x07 => acc(Sub, bc),
                0x08..=0x0B => acc(Madd, bc),
                0x0C..=0x0F => acc(Msub, bc),
                0x10..=0x13 => U::Itof(shift),
                0x14..=0x17 => U::Ftoi(shift),
                0x18..=0x1B => acc(Mul, bc),
                0x1C => acc(Mul, Q),
                0x1D => U::Abs,
                0x1E => acc(Mul, I),
                0x1F => U::Clip,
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
                0x2C => acc(Sub, Vec),
                0x2D => acc(Msub, Vec),
                0x2E => U::Opm(ACC, false),
                _ => U::Nop,
            }
        }
        _ => U::Nop,
    }
}

/// Result of the upper instruction of the pair being emitted.
#[derive(Clone, Copy, Default)]
struct UpInfo {
    /// Register written (also with an empty dest mask; ACC = 32): suppresses a lower write.
    dst: Option<usize>,
    /// Dest mask (fields whose ready time is set) and blend mask of the value in `ur`.
    d: u8,
    bm: u8,
    mac: bool,
    clip: bool,
}

/// State of a flag result of the current block.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FSt {
    /// Not applied yet.
    Un,
    /// Applied.
    Ap,
    /// Applied iff the entry's flag local is set.
    Maybe,
}

#[derive(Clone, Copy, Debug)]
struct FEnt {
    pos: usize,
    mac: bool,
    clip: bool,
    st: FSt,
}

/// Locals of one flag pipeline slot (indexed by pair position % 4).
#[derive(Clone, Copy)]
struct Slot {
    mac: u32,
    zsuo: u32,
    clip: u32,
    rdy: u32,
    flag: u32,
}

struct Em<'a> {
    f: Func,
    p: &'a Plan,
    im: Imports,
    /// Accurate float mode (`crate::vu::float`).
    fa: bool,
    cyc: u32,
    cnt: u32,
    max: u32,
    idx: u32,
    t: [u32; 6],
    t64: u32,
    lv: [u32; 14],
    ur: u32,
    lr: u32,
    lf: u32,
    taken: u32,
    tgt: u32,
    vio: [u32; 2],
    slots: [Slot; 4],
    ents: Vec<FEnt>,
    wpos: [[Option<usize>; 4]; 32],
    /// VI register written by the previous pair of the block (`Some(0)`: none).
    prev_vi: Option<usize>,
    cur_vi: usize,
    disp: Option<Label>,
}

/// Translate a region; returns the function body.
/// `fa`: accurate float mode (`Vu::float_accurate`).
pub fn emit(p: &Plan, im: Imports, fa: bool) -> Vec<u8> {
    let mut f = Func::new(5);
    let cyc = f.local(I64);
    let t64 = f.local(I64);
    let cnt = f.local(I32);
    let max = f.local(I32);
    let idx = f.local(I32);
    let t = core::array::from_fn(|_| f.local(I32));
    let taken = f.local(I32);
    let tgt = f.local(I32);
    let vio = [f.local(I32), f.local(I32)];
    let slots = core::array::from_fn(|_| Slot { mac: f.local(I32), zsuo: f.local(I32), clip: f.local(I32), rdy: 0, flag: f.local(I32) });
    let mut slots: [Slot; 4] = slots;
    for s in slots.iter_mut() {
        s.rdy = f.local(I64);
    }
    let lv = core::array::from_fn(|_| f.local(V128));
    let ur = f.local(V128);
    let lr = f.local(V128);
    let lf = f.local(F64);
    let mut e = Em {
        f,
        p,
        im,
        fa,
        cyc,
        cnt,
        max,
        idx,
        t,
        t64,
        lv,
        ur,
        lr,
        lf,
        taken,
        tgt,
        vio,
        slots,
        ents: Vec::new(),
        wpos: [[None; 4]; 32],
        prev_vi: None,
        cur_vi: 0,
        disp: None,
    };
    e.body();
    e.f.finish()
}

fn vf(r: usize) -> u32 {
    (off::VF + 16 * r) as u32
}
fn vi(r: usize) -> u32 {
    (off::VI + 2 * r) as u32
}
fn ready(r: usize, i: usize) -> u32 {
    (off::VF_READY + 32 * r + 8 * i) as u32
}

impl Em<'_> {
    // ---- small helpers ---------------------------------------------------------------------

    fn vu(&mut self) {
        self.f.get(P_VU);
    }
    fn ctx(&mut self) {
        self.f.get(P_CTX);
    }
    /// Push a u32 field of `Vu`.
    fn ld_vu(&mut self, o: usize) {
        self.vu();
        self.f.mem(I32_LOAD, o as u32);
    }
    fn ld_ctx(&mut self, o: usize) {
        self.ctx();
        self.f.mem(I32_LOAD, o as u32);
    }
    /// Store the i32 computed by `val` into `Vu` field `o`.
    fn st_vu(&mut self, o: usize, val: impl FnOnce(&mut Self)) {
        self.vu();
        val(self);
        self.f.mem(I32_STORE, o as u32);
    }
    fn st_ctx(&mut self, o: usize, val: impl FnOnce(&mut Self)) {
        self.ctx();
        val(self);
        self.f.mem(I32_STORE, o as u32);
    }
    fn vload(&mut self, r: usize) {
        self.vu();
        self.f.vmem(V128_LOAD, vf(r));
    }
    fn cvv(&mut self) {
        vfloat::cvv(&mut self.f, [self.lv[0], self.lv[1], self.lv[2]]);
    }
    fn vclamp(&mut self, lo: u32, hi: u32, dm: Option<u8>, mac: u32, zsuo: u32) {
        let c = ClampLocals { t: [self.lv[0], self.lv[1]], s: [self.lv[9], self.lv[10], self.lv[11], self.lv[12], self.lv[13]], mac, zsuo };
        vfloat::vclamp(&mut self.f, lo, hi, dm, c, self.fa);
    }
    /// Push VI `r` (u16).
    fn ld_vi(&mut self, r: usize) {
        if r == 0 {
            self.f.i32c(0);
        } else {
            self.vu();
            self.f.mem(I32_LOAD16_U, vi(r));
        }
    }

    // ---- pipeline helpers -----------------------------------------------------------------

    /// `cyc = max(cyc, value on the stack)` (i64).
    fn stall_to(&mut self) {
        let (c, t) = (self.cyc, self.t64);
        self.f.tee(t).get(c).get(t).get(c).op(I64_GT_U).op(SELECT).set(c);
    }

    /// Apply flag entry `e` (its slot locals).
    fn apply(&mut self, e: FEnt) {
        let s = self.slots[e.pos % 4];
        if e.mac {
            self.st_vu(off::MAC, |m| {
                m.f.get(s.mac);
            });
            self.st_vu(off::STATUS, |m| {
                m.ld_vu(off::STATUS);
                m.f.u32c(!0xF).op(I32_AND).get(s.zsuo).op(I32_OR).get(s.zsuo).i32c(6).op(I32_SHL).op(I32_OR);
            });
        }
        if e.clip {
            self.st_vu(off::CLIP, |m| {
                m.ld_vu(off::CLIP);
                m.f.i32c(6).op(I32_SHL).get(s.clip).op(I32_OR).u32c(0xFF_FFFF).op(I32_AND);
            });
        }
    }

    /// Apply entry `k` of `ents` where it is certainly due.
    fn apply_static(&mut self, k: usize) {
        let e = self.ents[k];
        match e.st {
            FSt::Ap => {}
            FSt::Un => self.apply(e),
            FSt::Maybe => {
                self.f.get(self.slots[e.pos % 4].flag).op(I32_EQZ);
                self.f.if_();
                self.apply(e);
                self.f.end();
            }
        }
        self.ents[k].st = FSt::Ap;
    }

    /// Apply the ring entries (all, or those due at `cyc`), oldest first.
    fn ring_apply(&mut self, due: bool) {
        let [a, m, c, ..] = self.t;
        let out = self.f.block();
        let l = self.f.loop_();
        self.ld_ctx(off::RING_LEN);
        self.f.op(I32_EQZ);
        self.f.br_if(out);
        self.ctx();
        self.ld_ctx(off::RING_HEAD);
        self.f.i32c(4).op(I32_SHL).op(I32_ADD).set(a);
        if due {
            self.f.get(a).mem(I64_LOAD, off::RING as u32).get(self.cyc).op(I64_GT_U);
            self.f.br_if(out);
        }
        self.f.get(a).mem(I32_LOAD, off::RING as u32 + 8).tee(m).u32c(NONE).op(I32_NE);
        self.f.if_();
        {
            self.st_vu(off::MAC, |e| {
                e.f.get(m);
            });
            // zsuo from the MAC flags
            let z = c;
            self.f.get(m).i32c(0xF).op(I32_AND).i32c(0).op(I32_NE);
            self.f.get(m).i32c(0xF0).op(I32_AND).i32c(0).op(I32_NE).i32c(1).op(I32_SHL).op(I32_OR);
            self.f.get(m).i32c(0xF00).op(I32_AND).i32c(0).op(I32_NE).i32c(2).op(I32_SHL).op(I32_OR);
            self.f.get(m).i32c(0xF000).op(I32_AND).i32c(0).op(I32_NE).i32c(3).op(I32_SHL).op(I32_OR);
            self.f.set(z);
            self.st_vu(off::STATUS, |e| {
                e.ld_vu(off::STATUS);
                e.f.u32c(!0xF).op(I32_AND).get(z).op(I32_OR).get(z).i32c(6).op(I32_SHL).op(I32_OR);
            });
        }
        self.f.end();
        self.f.get(a).mem(I32_LOAD, off::RING as u32 + 12).tee(c).u32c(NONE).op(I32_NE);
        self.f.if_();
        self.st_vu(off::CLIP, |e| {
            e.ld_vu(off::CLIP);
            e.f.i32c(6).op(I32_SHL).get(c).op(I32_OR).u32c(0xFF_FFFF).op(I32_AND);
        });
        self.f.end();
        self.st_ctx(off::RING_HEAD, |e| {
            e.ld_ctx(off::RING_HEAD);
            e.f.i32c(1).op(I32_ADD).i32c(7).op(I32_AND);
        });
        self.st_ctx(off::RING_LEN, |e| {
            e.ld_ctx(off::RING_LEN);
            e.f.i32c(1).op(I32_SUB);
        });
        self.f.br(l);
        self.f.end();
        self.f.end();
    }

    /// Append entry `e` to the ring.
    fn ring_push(&mut self, e: FEnt) {
        let s = self.slots[e.pos % 4];
        let a = self.t[0];
        self.ctx();
        self.ld_ctx(off::RING_HEAD);
        self.ld_ctx(off::RING_LEN);
        self.f.op(I32_ADD).i32c(7).op(I32_AND).i32c(4).op(I32_SHL).op(I32_ADD).set(a);
        self.f.get(a).get(s.rdy).mem(I64_STORE, off::RING as u32);
        self.f.get(a);
        if e.mac {
            self.f.get(s.mac);
        } else {
            self.f.u32c(NONE);
        }
        self.f.mem(I32_STORE, off::RING as u32 + 8);
        self.f.get(a);
        if e.clip {
            self.f.get(s.clip);
        } else {
            self.f.u32c(NONE);
        }
        self.f.mem(I32_STORE, off::RING as u32 + 12);
        self.st_ctx(off::RING_LEN, |m| {
            m.ld_ctx(off::RING_LEN);
            m.f.i32c(1).op(I32_ADD);
        });
    }

    /// Flags are read or written at pair `pos`: apply everything due at `cyc` first.
    fn flag_observe(&mut self, pos: usize) {
        if pos < 3 {
            self.ring_apply(true);
        }
        let lat = if brk(2) { 3 } else { 4 };
        for k in 0..self.ents.len() {
            let e = self.ents[k];
            if e.st == FSt::Ap || pos - e.pos >= lat {
                continue;
            }
            let s = self.slots[e.pos % 4];
            self.f.get(s.rdy).get(self.cyc).op(I64_LE_U);
            if e.st == FSt::Maybe {
                self.f.get(s.flag).op(I32_EQZ).op(I32_AND);
            }
            self.f.if_();
            self.apply(e);
            self.f.i32c(1).set(s.flag);
            self.f.end();
            self.ents[k].st = FSt::Maybe;
        }
    }

    /// Commit the pending Q result: if due at `cyc` (`check`), or whenever one is pending.
    fn q_commit(&mut self, check: bool) {
        self.ld_ctx(off::Q_VALID);
        if check {
            self.ctx();
            self.f.mem(I64_LOAD, off::Q_T as u32).get(self.cyc);
            if brk(32) {
                self.f.i64c(1).op(I64_ADD);
            }
            self.f.op(I64_LE_U).op(I32_AND);
        }
        self.f.if_();
        self.st_vu(off::Q, |e| e.ld_ctx(off::Q_V));
        let fl = self.t[5];
        self.ld_ctx(off::Q_F);
        self.f.set(fl);
        self.st_vu(off::STATUS, |e| {
            e.ld_vu(off::STATUS);
            e.f.u32c(!0x30).op(I32_AND).get(fl).op(I32_OR).get(fl).i32c(6).op(I32_SHL).op(I32_OR);
        });
        self.st_ctx(off::Q_VALID, |e| {
            e.f.i32c(0);
        });
        self.f.end();
    }

    fn p_commit(&mut self, check: bool) {
        self.ld_ctx(off::P_VALID);
        if check {
            self.ctx();
            self.f.mem(I64_LOAD, off::P_T as u32).get(self.cyc).op(I64_LE_U).op(I32_AND);
        }
        self.f.if_();
        self.st_vu(off::P, |e| e.ld_ctx(off::P_V));
        self.st_ctx(off::P_VALID, |e| {
            e.f.i32c(0);
        });
        self.f.end();
    }

    // ---- structure ---------------------------------------------------------------------------

    fn body(&mut self) {
        self.vu();
        self.f.mem(I64_LOAD, off::CYCLES as u32).set(self.cyc);
        self.ld_ctx(off::COUNT);
        self.f.set(self.cnt);
        self.ld_ctx(off::MAX);
        self.f.set(self.max);
        self.f.get(P_ENTRY).set(self.idx);
        let n = self.p.blocks.len();
        let disp = self.f.loop_();
        self.disp = Some(disp);
        let labels: Vec<Label> = (0..n).map(|_| self.f.block()).collect();
        self.f.get(self.idx);
        let table: Vec<Label> = labels.iter().rev().copied().collect();
        self.f.br_table(&table, table[n - 1]);
        for k in 0..n {
            self.f.end();
            self.emit_block(k);
        }
        self.f.end();
        self.f.op(UNREACHABLE);
    }

    /// Leave with pc / next_pc / end_after (values pushed by the closures) and `code`.
    fn exit(&mut self, pc: &dyn Fn(&mut Self), next: &dyn Fn(&mut Self), end_after: bool, code: i32) {
        self.st_vu(off::PC, |e| pc(e));
        self.st_vu(off::NEXT_PC, |e| next(e));
        self.st_ctx(off::END_AFTER, |e| {
            e.f.i32c(end_after as i32);
        });
        self.vu();
        self.f.get(self.cyc).mem(I64_STORE, off::CYCLES as u32);
        self.st_ctx(off::COUNT, |e| {
            e.f.get(e.cnt);
        });
        self.f.i32c(code).op(RETURN);
    }

    /// Continue at static pc `s` (normal state).
    fn goto(&mut self, s: u32) {
        if let Some(&b) = self.p.index.get(&s) {
            self.f.i32c(b as i32).set(self.idx);
            self.f.br(self.disp.unwrap());
        } else {
            self.exit(&|e| {
                e.f.u32c(s);
            }, &|e| {
                e.f.u32c((s + 8) & CMASK);
            }, false, EXIT_CONT);
        }
    }

    /// Continue at the pc in local `l` (normal state): known BAL return points in the
    /// region are entered directly.
    fn goto_dyn(&mut self, l: u32) {
        let links: Vec<(u32, usize)> = self.p.links.iter().filter_map(|&a| self.p.index.get(&a).map(|&b| (a, b))).collect();
        for (a, b) in links {
            self.f.get(l).u32c(a).op(I32_EQ);
            self.f.if_();
            self.f.i32c(b as i32).set(self.idx);
            self.f.br(self.disp.unwrap());
            self.f.end();
        }
        self.exit(&|e| {
            e.f.get(l);
        }, &|e| {
            e.f.get(l).i32c(8).op(I32_ADD).u32c(CMASK).op(I32_AND);
        }, false, EXIT_CONT);
    }

    /// Push the successor pc of branch `br` (after its delay slot), `fall` if not taken.
    fn succ(&mut self, br: Br, fall: u32) {
        match br {
            Br::Jump { target, .. } => {
                self.f.u32c(target);
            }
            Br::Cond { target, .. } => {
                self.f.u32c(target).u32c(fall).get(self.taken).op(SELECT);
            }
            Br::Reg { .. } => {
                self.f.get(self.tgt);
            }
            Br::None => unreachable!(),
        }
    }

    fn emit_block(&mut self, k: usize) {
        let b = self.p.blocks[k].clone();
        let n = b.pairs.len();
        // Instruction cap: run the block only if all of it fits.
        self.f.get(self.cnt).i32c(n as i32).op(I32_ADD).tee(self.cnt).get(self.max).op(I32_GT_U);
        self.f.if_();
        {
            self.f.get(self.cnt).i32c(n as i32).op(I32_SUB).set(self.cnt);
            let pc = b.pc;
            self.exit(&|e| {
                e.f.u32c(pc);
            }, &|e| {
                e.f.u32c((pc + 8) & CMASK);
            }, false, EXIT_CAP);
        }
        self.f.end();
        self.ents.clear();
        self.wpos = [[None; 4]; 32];
        self.prev_vi = None;
        let mut last_br = Br::None;
        for (pos, &pc) in b.pairs.iter().enumerate() {
            last_br = self.emit_pair(pos, pc, n);
        }
        // Canonical pipeline state for whatever comes next.
        for k in 0..self.ents.len() {
            let e = self.ents[k];
            match e.st {
                FSt::Ap => {}
                FSt::Un => self.ring_push(e),
                FSt::Maybe => {
                    self.f.get(self.slots[e.pos % 4].flag).op(I32_EQZ);
                    self.f.if_();
                    self.ring_push(e);
                    self.f.end();
                }
            }
        }
        if n < 4 {
            self.ring_apply(true);
        }
        let (r, old) = match self.prev_vi {
            Some(r) if r != 0 => (r, Some(self.vio[(n - 1) % 2])),
            _ => (0, None),
        };
        self.st_ctx(off::VI_PREV_REG, |e| {
            e.f.i32c(r as i32);
        });
        self.st_ctx(off::VI_PREV_OLD, |e| match old {
            Some(l) => {
                e.f.get(l);
            }
            None => {
                e.f.i32c(0);
            }
        });
        match b.term {
            Term::Exit { pc, end_after: false } => self.goto(pc),
            Term::Exit { pc, end_after: true } => self.exit(&|e| {
                e.f.u32c(pc);
            }, &|e| {
                e.f.u32c((pc + 8) & CMASK);
            }, true, EXIT_CONT),
            Term::End { pc } => {
                // next_pc as the last pair's branch (if any) left it.
                let br = last_br;
                let fall = (pc + 8) & CMASK;
                self.exit(&|e| {
                    e.f.u32c(pc);
                }, &|e| {
                    if br == Br::None {
                        e.f.u32c(fall);
                    } else {
                        e.succ(br, fall);
                    }
                }, false, EXIT_END);
            }
            Term::Branch { br, fall } => match br {
                Br::Jump { target, .. } => self.goto(target),
                Br::Cond { target, .. } => {
                    self.f.get(self.taken);
                    self.f.if_();
                    self.goto(target);
                    self.f.else_();
                    self.goto(fall);
                    self.f.end();
                }
                Br::Reg { .. } => {
                    let l = self.tgt;
                    self.goto_dyn(l);
                }
                Br::None => unreachable!(),
            },
            Term::EndBranch { br, fall } => {
                let t = self.t[4];
                self.succ(br, fall);
                self.f.set(t);
                self.exit(&|e| {
                    e.f.get(t);
                }, &|e| {
                    e.f.get(t).i32c(8).op(I32_ADD).u32c(CMASK).op(I32_AND);
                }, false, EXIT_END);
            }
            Term::AfterBranch { br, delay, fall, end_after } => {
                self.exit(&|e| {
                    e.f.u32c(delay);
                }, &|e| {
                    e.succ(br, fall);
                }, end_after, EXIT_CONT);
            }
        }
    }

    /// Emit one pair; returns its control transfer.
    fn emit_pair(&mut self, pos: usize, pc: u32, _n: usize) -> Br {
        let (lo, hi) = {
            let w = self.p.words.binary_search_by_key(&pc, |x| x.0).expect("planned pair");
            (self.p.words[w].1, self.p.words[w].2)
        };
        let ibit = hi & IBIT != 0;
        let lat = if brk(2) { 3 } else { 4 };
        // 1. flag results that are certainly due now
        if pos == 3 {
            self.ring_apply(true);
        }
        if pos >= lat {
            for k in 0..self.ents.len() {
                if self.ents[k].pos == pos - lat {
                    self.apply_static(k);
                }
            }
        }
        // 2. stalls
        let mut reads: Vec<(usize, u8)> = upper_reads(hi).to_vec();
        if !ibit {
            reads.extend_from_slice(&lower_reads(lo));
        }
        let mut fields = [[false; 4]; 32];
        for (r, m) in reads {
            if r == 0 || m == 0 {
                continue;
            }
            for i in 0..4 {
                if m & (8 >> i) != 0 {
                    fields[r][i] = true;
                }
            }
        }
        for r in 1..32 {
            for i in 0..4 {
                if !fields[r][i] {
                    continue;
                }
                let check = match self.wpos[r][i] {
                    Some(k) => pos - k < 4 && !brk(16),
                    None => pos < 3,
                };
                if check {
                    self.vu();
                    self.f.mem(I64_LOAD, ready(r, i));
                    self.stall_to();
                }
            }
        }
        let sidx = if ibit { None } else { special_idx(lo) };
        if let Some(idx) = sidx {
            if matches!(idx, 0x38..=0x3B) {
                self.ld_ctx(off::Q_VALID);
                self.f.if_();
                self.ctx();
                self.f.mem(I64_LOAD, off::Q_T as u32);
                self.stall_to();
                self.f.end();
            }
            if idx == 0x7B || efu_latency(idx).is_some() {
                self.ld_ctx(off::P_VALID);
                self.f.if_();
                self.ctx();
                self.f.mem(I64_LOAD, off::P_T as u32);
                self.stall_to();
                self.f.end();
            }
        }
        // 3. I bit
        if ibit {
            self.st_vu(off::I, |e| {
                e.f.u32c(lo);
            });
        }
        // 4. upper (into `ur` / slot locals)
        let up = self.emit_upper(hi, pos);
        // 5. lower
        self.cur_vi = 0;
        let pc_after = (pc + 8) & CMASK;
        let mut lw = None;
        let br = branch(hi, lo, pc_after);
        if !ibit {
            lw = self.emit_lower(lo, pos, pc_after, br);
        }
        // 6. upper write-back and flag result
        if let Some(dst) = up.dst {
            self.write_back(dst, up.d, up.bm, self.ur, pos);
        }
        if up.mac || up.clip {
            let s = self.slots[pos % 4];
            self.f.get(self.cyc).i64c(lat as i64).op(I64_ADD).set(s.rdy);
            self.f.i32c(0).set(s.flag);
            self.ents.push(FEnt { pos, mac: up.mac, clip: up.clip, st: FSt::Un });
        }
        // 7. lower write-back (the upper result wins on the same register)
        if let Some((r, d)) = lw {
            if up.dst != Some(r) {
                self.write_back(r, d, d, self.lr, pos);
            }
        }
        // 8.
        self.f.get(self.cyc).i64c(1).op(I64_ADD).set(self.cyc);
        self.prev_vi = Some(self.cur_vi);
        br
    }

    /// Blend v128 local `v` into register `r` (ACC = 32) under `bm`; ready times for `d`.
    fn write_back(&mut self, r: usize, d: u8, bm: u8, v: u32, pos: usize) {
        if r == 0 || d == 0 {
            return;
        }
        let o = if r == ACC { off::ACC as u32 } else { vf(r) };
        self.vu();
        self.f.get(v);
        if bm != 0xF {
            self.vu();
            self.f.vmem(V128_LOAD, o).vconst(dmask(bm)).v(V128_BITSELECT);
        }
        self.f.vmem(V128_STORE, o);
        if r == ACC {
            return;
        }
        for i in 0..4 {
            if d & (8 >> i) != 0 {
                self.vu();
                self.f.get(self.cyc).i64c(4).op(I64_ADD).mem(I64_STORE, ready(r, i));
                self.wpos[r][i] = Some(pos);
            }
        }
    }

    // ---- upper -------------------------------------------------------------------------------

    fn emit_upper(&mut self, op: u32, pos: usize) -> UpInfo {
        let d = dest(op);
        let ft = ((op >> 16) & 31) as usize;
        let fs = ((op >> 11) & 31) as usize;
        let [a, b, c, lo, hi] = [self.lv[3], self.lv[4], self.lv[5], self.lv[6], self.lv[7]];
        let s = self.slots[pos % 4];
        let ur = self.ur;
        match udecode(op) {
            U::Nop => UpInfo::default(),
            U::Arith(k, src, dst) => {
                // MAX / MINI work on the raw words, everything else on `cv` values.
                let raw = matches!(k, Ar::Max | Ar::Min);
                self.vload(fs);
                if !raw {
                    self.cvv();
                }
                self.f.set(a);
                match src {
                    Src::Vec => {
                        self.vload(ft);
                        if !raw {
                            self.cvv();
                        }
                    }
                    Src::Bc(l) => {
                        self.vload(ft);
                        if !raw {
                            self.cvv();
                        }
                        self.f.tee(b).get(b).shuffle(bcast(l));
                    }
                    Src::Q | Src::I => {
                        if src == Src::Q {
                            self.q_commit(true);
                        }
                        let o = if src == Src::Q { off::Q } else { off::I };
                        self.ld_vu(o);
                        self.f.v(I32X4_SPLAT);
                        if !raw {
                            self.cvv();
                        }
                    }
                }
                self.f.set(b);
                let k = if k == Ar::Madd && brk(1) { Ar::Msub } else { k };
                let tmp = [self.lv[0], self.lv[1], self.lv[2], self.lv[9]];
                match k {
                    Ar::Max | Ar::Min => {
                        vfloat::vminmax(&mut self.f, a, b, k == Ar::Max);
                        self.f.set(ur);
                        return UpInfo { dst: Some(dst), d, bm: d, mac: false, clip: false };
                    }
                    Ar::Add | Ar::Sub => vfloat::vadd(&mut self.f, a, b, k == Ar::Sub, lo, hi, tmp, self.fa),
                    Ar::Mul => self.f2(a, b, F64X2_MUL, lo, hi),
                    Ar::Madd | Ar::Msub => {
                        self.f2(a, b, F64X2_MUL, lo, hi);
                        self.vclamp(lo, hi, None, s.mac, s.zsuo);
                        self.f.set(c);
                        self.vu();
                        self.f.vmem(V128_LOAD, off::ACC as u32);
                        self.cvv();
                        self.f.set(a);
                        vfloat::vadd(&mut self.f, a, c, k == Ar::Msub, lo, hi, tmp, self.fa);
                    }
                }
                self.vclamp(lo, hi, Some(d), s.mac, s.zsuo);
                self.f.set(ur);
                UpInfo { dst: Some(dst), d, bm: d, mac: true, clip: false }
            }
            U::Opm(dst, sub) => {
                // x = fs.y * ft.z, y = fs.z * ft.x, z = fs.x * ft.y; w untouched.
                const YZX: [u8; 16] = [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15];
                const ZXY: [u8; 16] = [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15];
                let dm = d & 0xE;
                self.vload(fs);
                self.cvv();
                self.f.tee(a).get(a).shuffle(YZX).set(a);
                self.vload(ft);
                self.cvv();
                self.f.tee(b).get(b).shuffle(ZXY).set(b);
                self.f2(a, b, F64X2_MUL, lo, hi);
                if sub {
                    self.vclamp(lo, hi, None, s.mac, s.zsuo);
                    self.f.set(c);
                    self.vu();
                    self.f.vmem(V128_LOAD, off::ACC as u32);
                    self.cvv();
                    self.f.set(a);
                    let tmp = [self.lv[0], self.lv[1], self.lv[2], self.lv[9]];
                    vfloat::vadd(&mut self.f, a, c, true, lo, hi, tmp, self.fa);
                }
                self.vclamp(lo, hi, Some(dm), s.mac, s.zsuo);
                self.f.set(ur);
                UpInfo { dst: Some(dst), d, bm: dm, mac: true, clip: false }
            }
            U::Ftoi(sh) => {
                self.vload(fs);
                self.cvv();
                if sh != 0 {
                    self.f.vconst([(127 + sh) << 23; 4]).v(F32X4_MUL);
                }
                self.f.v(I32X4_TRUNC_SAT_F32X4_S).set(ur);
                UpInfo { dst: Some(ft), d, bm: d, mac: false, clip: false }
            }
            U::Itof(sh) => {
                self.vload(fs);
                vfloat::itof(&mut self.f, self.lv[0], self.fa);
                if sh != 0 {
                    self.f.vconst([(127 - sh) << 23; 4]).v(F32X4_MUL);
                }
                self.f.set(ur);
                UpInfo { dst: Some(ft), d, bm: d, mac: false, clip: false }
            }
            U::Abs => {
                self.vload(fs);
                self.cvv();
                self.f.vconst([!SIGN; 4]).v(V128_AND).set(ur);
                UpInfo { dst: Some(ft), d, bm: d, mac: false, clip: false }
            }
            U::Clip => {
                let (g, l) = (self.t[0], self.t[1]);
                self.vload(fs);
                self.cvv();
                self.f.set(a);
                self.vload(ft);
                self.cvv();
                self.f.tee(b).get(b).shuffle(bcast(3)).v(F32X4_ABS).set(b);
                self.f.get(a).get(b).v(F32X4_GT).v(I32X4_BITMASK).set(g);
                self.f.get(a).get(b).v(F32X4_NEG).v(F32X4_LT).v(I32X4_BITMASK).set(l);
                self.f.i32c(0);
                for (x, bit, sh) in [(g, 1, 0), (g, 2, 1), (g, 4, 2), (l, 1, 1), (l, 2, 2), (l, 4, 3)] {
                    self.f.get(x).i32c(bit).op(I32_AND);
                    if sh != 0 {
                        self.f.i32c(sh).op(I32_SHL);
                    }
                    self.f.op(I32_OR);
                }
                self.f.set(s.clip);
                UpInfo { dst: None, d: 0, bm: 0, mac: false, clip: true }
            }
        }
    }

    /// f64x2 halves of `a <o> b` into `lo` / `hi`.
    fn f2(&mut self, a: u32, b: u32, o: u32, lo: u32, hi: u32) {
        vfloat::lo(&mut self.f, a);
        vfloat::lo(&mut self.f, b);
        self.f.v(o).set(lo);
        vfloat::hi(&mut self.f, a);
        vfloat::hi(&mut self.f, b);
        self.f.v(o).set(hi);
    }

    // ---- lower -------------------------------------------------------------------------------

    /// `set_vi(r, value on the stack)`.
    fn set_vi(&mut self, r: usize, pos: usize) {
        if r == 0 {
            self.f.op(DROP);
            return;
        }
        let v = self.t[3];
        self.f.set(v);
        if self.cur_vi == 0 {
            self.cur_vi = r;
            self.ld_vi(r);
            self.f.set(self.vio[pos % 2]);
        }
        self.vu();
        self.f.get(v).mem(I32_STORE16, vi(r));
    }

    /// `set_vi` for flag-reading instructions: no branch VI delay (`Vu::set_vi_flag`).
    fn set_vi_flag(&mut self, r: usize) {
        if r == 0 {
            self.f.op(DROP);
            return;
        }
        let v = self.t[3];
        self.f.set(v);
        self.vu();
        self.f.get(v).mem(I32_STORE16, vi(r));
    }

    /// Push VI `r` as a branch reads it (old value if the previous pair wrote it).
    fn vi_br(&mut self, r: usize, pos: usize) {
        if r == 0 {
            self.f.i32c(0);
            return;
        }
        if brk(4) {
            self.ld_vi(r);
            return;
        }
        if pos == 0 {
            self.ld_ctx(off::VI_PREV_OLD);
            self.ld_vi(r);
            self.ld_ctx(off::VI_PREV_REG);
            self.f.i32c(r as i32).op(I32_EQ).op(SELECT);
        } else if self.prev_vi == Some(r) {
            self.f.get(self.vio[(pos - 1) % 2]);
        } else {
            self.ld_vi(r);
        }
    }

    /// Push the data memory address of quadword index (i32 on the stack).
    fn qaddr(&mut self) {
        self.f.u32c(0x3FF).op(I32_AND).i32c(4).op(I32_SHL).get(P_DATA).op(I32_ADD);
    }

    /// Store v128 local `v` at the address in local `a` under dest mask `d`.
    fn store_qw(&mut self, a: u32, v: u32, d: u8) {
        if d == 0xF {
            self.f.get(a).get(v).vmem(V128_STORE, 0);
            return;
        }
        for i in 0..4 {
            if d & (8 >> i) != 0 {
                self.f.get(a).get(v).v(I32X4_EXTRACT_LANE);
                self.f.code.push(i as u8);
                self.f.mem(I32_STORE, 4 * i as u32);
            }
        }
    }

    /// Lane `l` (0..3) of VF `r`, raw bits.
    fn lane(&mut self, r: usize, l: u32) {
        self.vu();
        self.f.mem(I32_LOAD, vf(r) + 4 * l);
    }

    /// Emit the lower instruction; returns its VF write (register, dest), value in `lr`.
    fn emit_lower(&mut self, op: u32, pos: usize, pc_after: u32, br: Br) -> Option<(usize, u8)> {
        let d = dest(op);
        let it = ((op >> 16) & 15) as usize;
        let is = ((op >> 11) & 15) as usize;
        let ft = ((op >> 16) & 31) as usize;
        let fs = ((op >> 11) & 31) as usize;
        let imm11 = super::plan::imm11(op) as i32;
        let imm15 = ((((op >> 10) & 0x7800) | (op & 0x7FF)) as u16) as i32;
        let imm12 = ((op >> 10) & 0x800) | (op & 0x7FF);
        let a = self.t[2];
        let lr = self.lr;
        let vfw = |r: usize, d: u8| if r == 0 || d == 0 { None } else { Some((r, d)) };
        match op >> 25 {
            0x00 => {
                // LQ
                self.ld_vi(is);
                self.f.i32c(imm11).op(I32_ADD);
                self.qaddr();
                self.f.vmem(V128_LOAD, 0).set(lr);
                return vfw(ft, d);
            }
            0x01 => {
                // SQ
                self.ld_vi(it);
                self.f.i32c(imm11).op(I32_ADD);
                self.qaddr();
                self.f.set(a);
                self.vload(fs);
                self.f.set(lr);
                self.store_qw(a, lr, d);
            }
            0x04 => {
                // ILW
                self.ld_vi(is);
                self.f.i32c(imm11).op(I32_ADD);
                self.qaddr();
                self.f.mem(I32_LOAD16_U, 4 * first(d));
                self.set_vi(it, pos);
            }
            0x05 => {
                // ISW
                self.ld_vi(is);
                self.f.i32c(imm11).op(I32_ADD);
                self.qaddr();
                self.f.set(a);
                self.ld_vi(it);
                self.f.v(I32X4_SPLAT).set(lr);
                self.store_qw(a, lr, d);
            }
            0x08 => {
                self.ld_vi(is);
                self.f.i32c(imm15).op(I32_ADD);
                self.set_vi(it, pos);
            }
            0x09 => {
                self.ld_vi(is);
                self.f.i32c(imm15).op(I32_SUB);
                self.set_vi(it, pos);
            }
            0x10 | 0x12 | 0x13 | 0x14 | 0x16 | 0x17 | 0x18 | 0x1A | 0x1B | 0x1C | 0x11 | 0x15 => {
                self.flag_observe(pos);
                let opc = op >> 25;
                if matches!(opc, 0x14 | 0x15 | 0x16 | 0x17) {
                    self.q_commit(true);
                }
                match opc {
                    0x10 => {
                        self.ld_vu(off::CLIP);
                        self.f.u32c(0xFF_FFFF).op(I32_AND).u32c(op & 0xFF_FFFF).op(I32_EQ);
                        self.set_vi_flag(1);
                    }
                    0x11 => self.st_vu(off::CLIP, |e| {
                        e.f.u32c(op & 0xFF_FFFF);
                    }),
                    0x12 => {
                        self.ld_vu(off::CLIP);
                        self.f.u32c(op & 0xFF_FFFF).op(I32_AND).i32c(0).op(I32_NE);
                        self.set_vi_flag(1);
                    }
                    0x13 => {
                        self.ld_vu(off::CLIP);
                        self.f.u32c(op).op(I32_OR).u32c(0xFF_FFFF).op(I32_AND).u32c(0xFF_FFFF).op(I32_EQ);
                        self.set_vi_flag(1);
                    }
                    0x14 => {
                        self.ld_vu(off::STATUS);
                        self.f.u32c(0xFFF).op(I32_AND).u32c(imm12).op(I32_EQ);
                        self.set_vi_flag(it);
                    }
                    0x15 => self.st_vu(off::STATUS, |e| {
                        e.ld_vu(off::STATUS);
                        e.f.i32c(0x3F).op(I32_AND).u32c(imm12 & 0xFC0).op(I32_OR);
                    }),
                    0x16 => {
                        self.ld_vu(off::STATUS);
                        self.f.u32c(imm12).op(I32_AND);
                        self.set_vi_flag(it);
                    }
                    0x17 => {
                        self.ld_vu(off::STATUS);
                        self.f.u32c(0xFFF).op(I32_AND).u32c(imm12).op(I32_OR);
                        self.set_vi_flag(it);
                    }
                    0x18 => {
                        self.ld_vi(is);
                        self.ld_vu(off::MAC);
                        self.f.u32c(0xFFFF).op(I32_AND).op(I32_EQ);
                        self.set_vi_flag(it);
                    }
                    0x1A => {
                        self.ld_vi(is);
                        self.ld_vu(off::MAC);
                        self.f.op(I32_AND);
                        self.set_vi_flag(it);
                    }
                    0x1B => {
                        self.ld_vi(is);
                        self.ld_vu(off::MAC);
                        self.f.op(I32_OR);
                        self.set_vi_flag(it);
                    }
                    _ => {
                        // FCGET
                        self.ld_vu(off::CLIP);
                        self.f.u32c(0xFFF).op(I32_AND);
                        self.set_vi_flag(it);
                    }
                }
            }
            0x20..=0x2F => self.emit_branch(op, br, pos, pc_after),
            0x40 => return self.lower_special(op, pos),
            _ => {}
        }
        None
    }

    fn emit_branch(&mut self, op: u32, br: Br, pos: usize, pc_after: u32) {
        let link = ((pc_after + 8) & CMASK) / 8;
        match br {
            Br::None => {
                // IB with an undefined condition (0x2A / 0x2B): no effect.
                let _ = op;
            }
            Br::Jump { link: l, .. } => {
                if l != 0 {
                    self.f.u32c(link);
                    self.set_vi(l, pos);
                }
            }
            Br::Reg { is, link: l } => {
                self.vi_br(is, pos);
                self.f.i32c(8).op(I32_MUL).u32c(CMASK).op(I32_AND).set(self.tgt);
                if l != 0 {
                    self.f.u32c(link);
                    self.set_vi(l, pos);
                }
            }
            Br::Cond { opc, is, it, .. } => {
                self.vi_br(is, pos);
                self.f.op(I32_EXTEND16_S);
                match opc {
                    0x28 | 0x29 => {
                        self.vi_br(it, pos);
                        self.f.op(I32_EXTEND16_S);
                        self.f.op(if opc == 0x28 { I32_EQ } else { I32_NE });
                    }
                    0x2C => {
                        self.f.i32c(0).op(I32_LT_S);
                    }
                    0x2D => {
                        self.f.i32c(0).op(I32_GT_S);
                    }
                    0x2E => {
                        self.f.i32c(0).op(I32_LE_S);
                    }
                    _ => {
                        self.f.i32c(0).op(I32_GE_S);
                    }
                }
                self.f.set(self.taken);
            }
        }
    }

    fn lower_special(&mut self, op: u32, pos: usize) -> Option<(usize, u8)> {
        let d = dest(op);
        let it = ((op >> 16) & 15) as usize;
        let is = ((op >> 11) & 15) as usize;
        let id = ((op >> 6) & 15) as usize;
        let ft = ((op >> 16) & 31) as usize;
        let fs = ((op >> 11) & 31) as usize;
        let fsf = (op >> 21) & 3;
        let ftf = (op >> 23) & 3;
        let lr = self.lr;
        let a = self.t[2];
        let vfw = |r: usize, d: u8| if r == 0 || d == 0 { None } else { Some((r, d)) };
        match op & 0x3F {
            0x30 | 0x31 | 0x34 | 0x35 => {
                self.ld_vi(is);
                self.ld_vi(it);
                let o = match op & 0x3F {
                    0x30 if brk(8) => I32_SUB,
                    0x30 => I32_ADD,
                    0x31 => I32_SUB,
                    0x34 => I32_AND,
                    _ => I32_OR,
                };
                self.f.op(o);
                self.set_vi(id, pos);
            }
            0x32 => {
                let imm5 = ((((op >> 6) & 0x1F) << 27) as i32) >> 27;
                self.ld_vi(is);
                self.f.i32c(imm5).op(I32_ADD);
                self.set_vi(it, pos);
            }
            0x3C..=0x3F => {
                let idx = ((op >> 4) & 0x7C) | (op & 3);
                match idx {
                    0x30 => {
                        self.vload(fs);
                        self.f.set(lr);
                        return vfw(ft, d);
                    }
                    0x31 => {
                        self.vload(fs);
                        self.f.tee(lr).get(lr).shuffle([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3]).set(lr);
                        return vfw(ft, d);
                    }
                    0x34 => {
                        // LQI
                        self.ld_vi(is);
                        self.qaddr();
                        self.f.vmem(V128_LOAD, 0).set(lr);
                        self.ld_vi(is);
                        self.f.i32c(1).op(I32_ADD);
                        self.set_vi(is, pos);
                        return vfw(ft, d);
                    }
                    0x35 => {
                        // SQI
                        self.ld_vi(it);
                        self.qaddr();
                        self.f.set(a);
                        self.vload(fs);
                        self.f.set(lr);
                        self.store_qw(a, lr, d);
                        self.ld_vi(it);
                        self.f.i32c(1).op(I32_ADD);
                        self.set_vi(it, pos);
                    }
                    0x36 => {
                        // LQD
                        self.ld_vi(is);
                        self.f.i32c(1).op(I32_SUB);
                        self.set_vi(is, pos);
                        self.ld_vi(is);
                        self.qaddr();
                        self.f.vmem(V128_LOAD, 0).set(lr);
                        return vfw(ft, d);
                    }
                    0x37 => {
                        // SQD
                        self.ld_vi(it);
                        self.f.i32c(1).op(I32_SUB);
                        self.set_vi(it, pos);
                        self.ld_vi(it);
                        self.qaddr();
                        self.f.set(a);
                        self.vload(fs);
                        self.f.set(lr);
                        self.store_qw(a, lr, d);
                    }
                    0x38..=0x3A => self.fdiv(idx, fs, fsf, ft, ftf),
                    0x3B => {} // WAITQ
                    0x3C => {
                        // MTIR
                        self.vu();
                        self.f.mem(I32_LOAD16_U, vf(fs) + 4 * fsf);
                        self.set_vi(it, pos);
                    }
                    0x3D => {
                        // MFIR
                        self.ld_vi(is);
                        self.f.op(I32_EXTEND16_S).v(I32X4_SPLAT).set(lr);
                        return vfw(ft, d);
                    }
                    0x3E => {
                        // ILWR
                        self.ld_vi(is);
                        self.qaddr();
                        self.f.mem(I32_LOAD16_U, 4 * first(d));
                        self.set_vi(it, pos);
                    }
                    0x3F => {
                        // ISWR
                        self.ld_vi(is);
                        self.qaddr();
                        self.f.set(a);
                        self.ld_vi(it);
                        self.f.v(I32X4_SPLAT).set(lr);
                        self.store_qw(a, lr, d);
                    }
                    0x40 => {
                        // RNEXT
                        let r = self.t[4];
                        self.ld_vu(off::R);
                        self.f.set(r);
                        self.st_vu(off::R, |e| {
                            e.f.get(r).i32c(1).op(I32_SHL);
                            e.f.get(r).i32c(4).op(I32_SHR_U).i32c(1).op(I32_AND).op(I32_XOR);
                            e.f.get(r).i32c(22).op(I32_SHR_U).i32c(1).op(I32_AND).op(I32_XOR);
                            e.f.u32c(0x7F_FFFF).op(I32_AND).u32c(0x3F80_0000).op(I32_OR);
                        });
                        self.ld_vu(off::R);
                        self.f.v(I32X4_SPLAT).set(lr);
                        return vfw(ft, d);
                    }
                    0x41 => {
                        self.ld_vu(off::R);
                        self.f.v(I32X4_SPLAT).set(lr);
                        return vfw(ft, d);
                    }
                    0x42 => self.st_vu(off::R, |e| {
                        e.lane(fs, fsf);
                        e.f.u32c(0x7F_FFFF).op(I32_AND).u32c(0x3F80_0000).op(I32_OR);
                    }),
                    0x43 => self.st_vu(off::R, |e| {
                        e.ld_vu(off::R);
                        e.lane(fs, fsf);
                        e.f.op(I32_XOR).u32c(0x7F_FFFF).op(I32_AND).u32c(0x3F80_0000).op(I32_OR);
                    }),
                    0x64 => {
                        // MFP
                        self.p_commit(true);
                        self.ld_vu(off::P);
                        self.f.v(I32X4_SPLAT).set(lr);
                        return vfw(ft, d);
                    }
                    0x68 | 0x69 => {
                        self.vu();
                        self.f.mem(I32_LOAD16_U, if idx == 0x68 { off::TOP } else { off::ITOP } as u32);
                        self.f.u32c(0x3FF).op(I32_AND);
                        self.set_vi(it, pos);
                    }
                    0x6C => {
                        // XGKICK
                        self.f.get(P_BUS);
                        self.ld_vi(is);
                        self.f.call(self.im.xgkick);
                    }
                    0x7B => {} // WAITP
                    _ => {
                        if let Some(lat) = efu_latency(idx) {
                            self.p_commit(false);
                            let v = self.t[4];
                            self.f.get(P_VU).u32c(idx).i32c(fs as i32).u32c(fsf).call(self.im.efu).set(v);
                            self.st_ctx(off::P_V, |e| {
                                e.f.get(v);
                            });
                            self.ctx();
                            self.f.get(self.cyc).i64c(lat as i64).op(I64_ADD).mem(I64_STORE, off::P_T as u32);
                            self.st_ctx(off::P_VALID, |e| {
                                e.f.i32c(1);
                            });
                        }
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// DIV / SQRT / RSQRT: issue a Q result (`lower.rs` semantics).
    fn fdiv(&mut self, idx: u32, fs: usize, fsf: u32, ft: usize, ftf: u32) {
        use super::super::lower::{LAT_DIV, LAT_RSQRT, LAT_SQRT};
        self.q_commit(false);
        let [ua, ub, q, fl, t] = [self.t[0], self.t[1], self.t[2], self.t[3], self.t[4]];
        let lat = match idx {
            0x38 => LAT_DIV,
            0x39 => LAT_SQRT,
            _ => LAT_RSQRT,
        };
        if idx == 0x39 {
            self.lane(ft, ftf);
            vfloat::cvs(&mut self.f, t);
            self.f.set(ub);
            self.f.get(ub).i32c(31).op(I32_SHR_U).get(ub).u32c(!SIGN).op(I32_AND).i32c(0).op(I32_NE).op(I32_AND);
            self.f.i32c(4).op(I32_SHL).set(fl);
            self.f.get(ub).u32c(!SIGN).op(I32_AND).op(F32_REINTERPRET_I32).op(F32_SQRT).op(I32_REINTERPRET_F32).set(q);
        } else {
            self.lane(fs, fsf);
            vfloat::cvs(&mut self.f, t);
            self.f.set(ua);
            self.lane(ft, ftf);
            vfloat::cvs(&mut self.f, t);
            self.f.set(ub);
            self.f.get(ub).u32c(!SIGN).op(I32_AND).op(I32_EQZ);
            self.f.if_();
            {
                if idx == 0x38 {
                    self.f.get(ua).get(ub).op(I32_XOR);
                } else {
                    self.f.get(ua);
                }
                self.f.u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR).set(q);
                self.f.i32c(0x10).i32c(0x20).get(ua).u32c(!SIGN).op(I32_AND).op(I32_EQZ).op(SELECT).set(fl);
            }
            self.f.else_();
            {
                self.f.get(ua).op(F32_REINTERPRET_I32).op(F64_PROMOTE_F32);
                self.f.get(ub).op(F32_REINTERPRET_I32).op(F64_PROMOTE_F32);
                if idx == 0x3A {
                    self.f.op(F64_ABS).op(F64_SQRT);
                }
                self.f.op(F64_DIV);
                vfloat::clamp64s(&mut self.f, self.lf, t);
                self.f.set(q);
                if idx == 0x38 {
                    self.f.i32c(0).set(fl);
                } else {
                    self.f.get(ub).i32c(31).op(I32_SHR_U).i32c(4).op(I32_SHL).set(fl);
                }
            }
            self.f.end();
        }
        self.st_ctx(off::Q_V, |e| {
            e.f.get(q);
        });
        self.st_ctx(off::Q_F, |e| {
            e.f.get(fl);
        });
        self.ctx();
        self.f.get(self.cyc).i64c(lat as i64).op(I64_ADD).mem(I64_STORE, off::Q_T as u32);
        self.st_ctx(off::Q_VALID, |e| {
            e.f.i32c(1);
        });
    }
}

/// First component selected by `d` (x first), as `lower.rs`.
fn first(d: u8) -> u32 {
    (0..4).find(|&i| d & (8 >> i) != 0).unwrap_or(0)
}

/// Coverage tooling (`crate::coverage`): the upper instruction is translated as a no-op.
pub(crate) fn coverage_upper_nop(op: u32) -> bool {
    matches!(udecode(op), U::Nop)
}
