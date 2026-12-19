//! Region -> WebAssembly function translation (see `jit/mod.rs` for the execution contract).
//!
//! Function type: `(ee i32, bus i32, now i64, lim i64, stop i64, entry i32, flags i32) -> i64`.
//! The body is a dispatch loop (`br_table` on the block index) around the blocks' code in
//! layout order, so a transition to the next block in layout falls through. Guest GPRs
//! (low 64 bits) and HI/LO live in locals; the upper halves stay in memory.

use super::super::block::{Ins, H, F_BRANCH, F_DELAY, F_EXIT, F_MEM, IDLE_GIVE_UP, MAP_MASK, PARK_MAX, PROBE_GIVE_UP};
use super::super::cop0::exc;
use super::wasm::{op::*, Func, Label, F64, I32, I64, V128};
use super::{off, PBlock, Plan};

mod cop2;
mod mmi;
pub use cop2::BREAK_COP2;
pub(crate) use mmi::is_sa_op;
pub use mmi::{BREAK_MMI, INLINE as MMI_INLINE};

/// Exit kinds written to `Ee::jio.kind`.
pub const K_PLAIN: u32 = 0;
pub const K_BRANCH: u32 = 1;
pub const K_DELAY: u32 = 2;
pub const K_LIKELY: u32 = 3;
pub const K_HARD: u32 = 4;
pub const K_RESUME: u32 = 5;

/// Bits of the `flags` parameter.
/// `JitIo::reason` for a static exit (target outside the region).
pub const R_NO_TARGET: u32 = 31;

/// Nested region-to-region calls before the chain returns to `Ee::run`.
pub const MAX_HOPS: u32 = 48;

/// Slots of a region's pc -> block hash (dynamic jumps).
pub const DYN_HASH: usize = 256;

pub const FL_PARK: i32 = 1;
pub const FL_IDLE: i32 = 2;
/// Not in kernel mode: kseg0/1 and kseg3 targets are left to the interpreter (which raises
/// the address error).
pub const FL_USER: i32 = 4;

/// Function indices of the imported helpers (see `Imports::declare`).
#[derive(Clone, Copy)]
pub struct Imports {
    pub call: u32,
    pub rd8: u32,
    pub rd16: u32,
    pub rd32: u32,
    pub rd64: u32,
    pub rd128: u32,
    pub wr8: u32,
    pub wr16: u32,
    pub wr32: u32,
    pub wr64: u32,
    pub wr128: u32,
    pub code: u32,
    pub exc: u32,
    pub aerr: u32,
    pub fpu: u32,
    pub mmi: u32,
    /// `ps2jit_fault`: raise the TLB / address exception a slow access reported.
    pub fault: u32,
    /// Type index of region functions (`call_indirect` between regions).
    pub region: u32,
}

impl Imports {
    pub fn declare(m: &mut super::wasm::Module) -> Self {
        let t_call = m.sig(&[I32, I32, I32, I64], &[I64]);
        let t_rd = m.sig(&[I32, I32, I32, I64], &[I32]);
        let t_rd64 = m.sig(&[I32, I32, I32, I64], &[I64]);
        let t_rd128 = m.sig(&[I32, I32, I32, I64, I32], &[]);
        let t_wr = m.sig(&[I32, I32, I32, I32, I64], &[I32]);
        let t_wr64 = m.sig(&[I32, I32, I32, I64, I64], &[I32]);
        let t_wr128 = m.sig(&[I32, I32, I32, I64, I64, I64], &[I32]);
        let t_code = m.sig(&[I32, I32, I32], &[]);
        let t_exc = m.sig(&[I32, I32, I32, I32, I64], &[I64]);
        let t_aerr = m.sig(&[I32, I32, I32, I32, I32, I64], &[I64]);
        let t_op = m.sig(&[I32, I32], &[I32]);
        let t_fault = m.sig(&[I32, I32, I32, I64], &[I64]);
        Self {
            call: m.import("ps2jit_call", t_call),
            rd8: m.import("ps2jit_rd8", t_rd),
            rd16: m.import("ps2jit_rd16", t_rd),
            rd32: m.import("ps2jit_rd32", t_rd),
            rd64: m.import("ps2jit_rd64", t_rd64),
            rd128: m.import("ps2jit_rd128", t_rd128),
            wr8: m.import("ps2jit_wr8", t_wr),
            wr16: m.import("ps2jit_wr16", t_wr),
            wr32: m.import("ps2jit_wr32", t_wr),
            wr64: m.import("ps2jit_wr64", t_wr64),
            wr128: m.import("ps2jit_wr128", t_wr128),
            code: m.import("ps2jit_code", t_code),
            exc: m.import("ps2jit_exc", t_exc),
            aerr: m.import("ps2jit_aerr", t_aerr),
            fpu: m.import("ps2jit_fpu", t_op),
            mmi: m.import("ps2jit_mmi", t_op),
            fault: m.import("ps2jit_fault", t_fault),
            region: m.sig(&[I32, I32, I64, I64, I64, I32, I32], &[I64]),
        }
    }
}

/// Addresses (in linear memory) the generated code uses as constants.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Addrs {
    pub ram: u32,
    pub spr: u32,
    pub flags: u32,
    pub gen: u32,
    pub map: u32,
    /// `JitState::emap` (entry table, `EEnt` slots).
    pub emap: u32,
    /// Region-owned: the instruction array and the per-block generations.
    pub ins: u32,
    pub jgen: u32,
    /// Float mode the code is generated for (`Ee::float_accurate`; not an address).
    pub float_accurate: bool,
}

/// Debug knob for the fuzzer: deliberately mistranslate one instruction kind.
pub static BREAK_XOR: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Diagnostics knob: generated code records why chains end (`JitIo::reason`).
pub static REASONS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Profiling knob: generated code counts events in `COUNTERS` (0 static transitions,
/// 1 spins, 2 dynamic transitions, 3 far transitions, 4 region entries).
pub static COUNT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
pub static COUNTERS: [core::sync::atomic::AtomicU64; 8] = [const { core::sync::atomic::AtomicU64::new(0) }; 8];

const HI: usize = 32;
const LO: usize = 33;

/// How an instruction is translated.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Inline,
    /// `ps2jit_fpu`: FPU state only.
    Fpu,
    /// `ps2jit_mmi`: GPRs rs/rt/rd and HI/LO.
    Mmi,
    /// `ps2jit_call` with the given register effects.
    Call,
}

fn kind(i: &Ins) -> Kind {
    match i.h {
        H::h_generic => {
            if i.flags & F_MEM != 0 && matches!(i.op >> 26, 0x1A | 0x1B | 0x22 | 0x26 | 0x2A | 0x2C | 0x2D | 0x2E) {
                Kind::Inline
            } else if is_bc1(i.op) || (mmi::enabled() && (mmi::is_sa_op(i.op) || mmi::is_mtc0_plain(i.op))) {
                Kind::Inline
            } else {
                Kind::Call
            }
        }
        H::h_cop1 => match (i.op >> 21) & 31 {
            0x00 | 0x02 | 0x04 | 0x06 => Kind::Inline,
            _ if fpu_inline(i.op).is_some() => Kind::Inline,
            _ => Kind::Fpu,
        },
        H::h_mmi if mmi::enabled() => Kind::Inline,
        H::h_mmi => Kind::Mmi,
        H::h_cop2 if cop2::decode(i.op).is_some() => Kind::Inline,
        H::h_lqc2 | H::h_sqc2 => Kind::Inline,
        H::h_mfc0 if mmi::enabled() && mmi::is_mfc0_plain(i.op) => Kind::Inline,
        H::h_cop2 | H::h_mfc0 => Kind::Call,
        _ => Kind::Inline,
    }
}

fn is_bc1(op: u32) -> bool {
    op >> 26 == 0x11 && (op >> 21) & 31 == 0x08
}

/// Cycle cost of an inline instruction.
/// COP1 arithmetic generated inline (`fpu::execute` semantics): its cycle cost.
fn fpu_inline(op: u32) -> Option<u64> {
    match ((op >> 21) & 31, op & 0x3F) {
        (0x10, 0x00..=0x02) => Some(4),
        (0x10, 0x05..=0x07) => Some(1),
        (0x14, 0x20) => Some(1),
        _ => None,
    }
}

fn cost(i: &Ins) -> u64 {
    if i.h == H::h_cop1 {
        if let Some(c) = fpu_inline(i.op) {
            return c;
        }
    }
    if i.h == H::h_cop2 {
        if let Some(v) = cop2::decode(i.op) {
            return cop2::cost(v);
        }
    }
    if i.h == H::h_mmi {
        return mmi::cost(i.op);
    }
    match i.h {
        H::h_nop2 => 2,
        H::h_mfc0 => 2,
        H::h_generic if mmi::is_mtc0_plain(i.op) => 2,
        H::h_mult | H::h_multu => 4,
        H::h_div | H::h_divu => 37,
        H::h_lb | H::h_lbu | H::h_lh | H::h_lhu | H::h_lw | H::h_lwu | H::h_ld | H::h_lq | H::h_lwc1 => 2,
        H::h_sb | H::h_sh | H::h_sw | H::h_sd | H::h_sq | H::h_swc1 => 2,
        H::h_generic if i.flags & F_MEM != 0 => 2,
        _ => 1,
    }
}

/// An idle candidate (`block::idle_candidate`) whose prefix ends in JR / JALR and is all
/// inline code: the generated code keeps the prefix's inputs and, should the jump go back
/// to the block start while the interpreter would check for an idle loop, undoes the
/// prefix and lets `exec` run it (a resume at instruction 0).
pub fn idle_handled(plen: usize, ins: &[Ins]) -> bool {
    plen >= 2 && plen <= ins.len() && matches!(ins[plen - 2].h, H::h_jr | H::h_jalr) && ins[..plen].iter().all(|i| kind(i) == Kind::Inline)
}

/// Registers the prefix of an `idle_handled` block writes.
fn prefix_writes(plen: usize, ins: &[Ins]) -> Vec<usize> {
    let mut v: Vec<usize> = ins[..plen].iter().flat_map(writes).filter(|&r| r != 0).collect();
    if let Some(i) = ins[..plen].iter().find(|i| i.h == H::h_jalr) {
        v.push(i.rd as usize & 31);
    }
    v.retain(|&r| r != 0);
    v.sort_unstable();
    v.dedup();
    v
}

/// Can block `ins` be translated at all? (Generic branches other than BC1x are not.)
pub fn translatable(ins: &[Ins]) -> bool {
    ins.iter().all(|i| !(i.h == H::h_generic && i.flags & F_BRANCH != 0 && !is_bc1(i.op)))
}

fn is_cond(h: H) -> bool {
    matches!(h, H::h_beq | H::h_bne | H::h_blez | H::h_bgtz | H::h_bltz | H::h_bgez | H::h_bltzal | H::h_bgezal)
}
fn is_likely(i: &Ins) -> bool {
    matches!(i.h, H::h_beql | H::h_bnel | H::h_blezl | H::h_bgtzl | H::h_bltzl | H::h_bgezl | H::h_bltzall | H::h_bgezall)
        || (is_bc1(i.op) && (i.op >> 16) & 2 != 0)
}

struct Em<'a> {
    f: Func,
    p: &'a Plan,
    a: Addrs,
    im: Imports,
    /// Local holding each cached register (0 = not cached; r0 never is).
    reg: [u32; 34],
    /// Registers written by inline code (written back on exit).
    wset: [bool; 34],
    l_state: u32,
    l_tgt: u32,
    l_pend: u32,
    l_a: u32,
    l_p: u32,
    l_kind: u32,
    l_xpc: u32,
    l_xend: u32,
    l_c: u32,
    l_t: u32,
    /// Scratch for inline FPU code.
    l_u: u32,
    l_w: u32,
    /// Active virtual-page read / write tables (`tlb::Mmu`), loaded on entry.
    l_rt: u32,
    l_wt: u32,
    l_x: u32,
    l_y: u32,
    l_z: u32,
    /// Cycles executed since `now` was last updated.
    off: u64,
    exit: Option<Label>,
    disp: Option<Label>,
    /// Locals keeping the prefix inputs of `idle_handled` blocks, and their start time.
    stash: Vec<u32>,
    l_t0: u32,
    /// Loop label at the start of the block being emitted.
    cur_loop: Option<Label>,
    /// SIMD / float scratch for inline COP2 code (allocated only when used).
    lv: [u32; 14],
    lf: u32,
    l_q: u32,
    /// Scratch for inline MMI code (allocated only when used).
    ml: mmi::MmiLocals,
}

const L_EE: u32 = 0;
const L_BUS: u32 = 1;
const L_NOW: u32 = 2;
const L_LIM: u32 = 3;
const L_STOP: u32 = 4;
const L_ENTRY: u32 = 5;
const L_FLAGS: u32 = 6;

/// Translate a region; returns the function body.
pub fn emit(p: &Plan, a: Addrs, im: Imports) -> Vec<u8> {
    let mut f = Func::new(7);
    // Register usage.
    let mut used = [false; 34];
    let mut wset = [false; 34];
    for i in &p.ins {
        for r in [i.rs, i.rt, i.rd] {
            used[(r & 31) as usize] = true;
        }
        let k = kind(i);
        if matches!(i.h, H::h_mult | H::h_multu | H::h_div | H::h_divu | H::h_mfhi | H::h_mflo | H::h_mthi | H::h_mtlo | H::h_mmi) {
            used[HI] = true;
            used[LO] = true;
        }
        if k == Kind::Inline {
            for r in writes(i) {
                wset[r] = true;
            }
        }
        if matches!(i.h, H::h_jal | H::h_bltzal | H::h_bgezal | H::h_bltzall | H::h_bgezall) {
            used[31] = true;
        }
    }
    used[0] = false;
    wset[0] = false;
    let mut reg = [0u32; 34];
    for r in 1..34 {
        if used[r] {
            reg[r] = f.local(I64);
        } else {
            wset[r] = false;
        }
    }
    let l_x = f.local(I64);
    let l_y = f.local(I64);
    let l_z = f.local(I64);
    let l_state = f.local(I32);
    let l_tgt = f.local(I32);
    let l_pend = f.local(I32);
    let l_a = f.local(I32);
    let l_p = f.local(I32);
    let l_kind = f.local(I32);
    let l_xpc = f.local(I32);
    let l_xend = f.local(I32);
    let l_c = f.local(I32);
    let l_t = f.local(I32);
    let l_u = f.local(I32);
    let l_w = f.local(I32);
    let l_rt = f.local(I32);
    let l_wt = f.local(I32);
    let mut nstash = 0;
    for b in &p.blocks {
        if b.idle_jr {
            nstash = nstash.max(prefix_writes(b.plen, &p.ins[b.start..b.start + b.len]).len());
        }
    }
    let stash: Vec<u32> = (0..nstash).map(|_| f.local(I64)).collect();
    let l_t0 = f.local(I64);
    let vu = p.ins.iter().any(|i| matches!(i.h, H::h_lqc2 | H::h_sqc2) || (i.h == H::h_cop2 && kind(i) == Kind::Inline));
    let (lv, lf, l_q) = if vu {
        (core::array::from_fn(|_| f.local(V128)), f.local(F64), f.local(I32))
    } else {
        ([0; 14], 0, 0)
    };
    let ml = if p.ins.iter().any(|i| i.h == H::h_mmi) { mmi::MmiLocals::alloc(&mut f) } else { mmi::MmiLocals::default() };
    let mut e = Em {
        f,
        p,
        a,
        im,
        reg,
        wset,
        l_state,
        l_tgt,
        l_pend,
        l_a,
        l_p,
        l_kind,
        l_xpc,
        l_xend,
        l_c,
        l_t,
        l_u,
        l_w,
        l_rt,
        l_wt,
        l_x,
        l_y,
        l_z,
        off: 0,
        exit: None,
        disp: None,
        stash,
        l_t0,
        cur_loop: None,
        lv,
        lf,
        l_q,
        ml,
    };
    e.body();
    e.f.finish()
}

/// GPRs (and HI/LO) an inline instruction writes.
fn writes(i: &Ins) -> Vec<usize> {
    let rd = i.rd as usize & 31;
    let rt = i.rt as usize & 31;
    match i.h {
        H::h_nop1 | H::h_nop2 => vec![],
        H::h_addiu | H::h_daddiu | H::h_slti | H::h_sltiu | H::h_andi | H::h_ori | H::h_xori | H::h_lui | H::h_addi | H::h_daddi => vec![rt],
        H::h_lb | H::h_lbu | H::h_lh | H::h_lhu | H::h_lw | H::h_lwu | H::h_ld | H::h_lq => vec![rt],
        H::h_mult | H::h_multu => vec![rd, HI, LO],
        H::h_div | H::h_divu => vec![HI, LO],
        H::h_mthi => vec![HI],
        H::h_mtlo => vec![LO],
        H::h_bltzal | H::h_bgezal | H::h_bltzall | H::h_bgezall | H::h_jal => vec![31],
        H::h_jalr => vec![rd],
        H::h_beq | H::h_bne | H::h_blez | H::h_bgtz | H::h_bltz | H::h_bgez | H::h_beql | H::h_bnel | H::h_blezl | H::h_bgtzl | H::h_bltzl | H::h_bgezl | H::h_j | H::h_jr => vec![],
        H::h_sb | H::h_sh | H::h_sw | H::h_sd | H::h_sq | H::h_swc1 | H::h_lwc1 => vec![],
        H::h_cop1 => match (i.op >> 21) & 31 {
            0x00 | 0x02 => vec![rt],
            _ => vec![],
        },
        H::h_cop2 => cop2::gpr_write(i.op).into_iter().collect(),
        H::h_mmi => vec![rd, HI, LO],
        H::h_mfc0 => vec![rt],
        H::h_lqc2 | H::h_sqc2 => vec![],
        H::h_generic => match i.op >> 26 {
            0x1A | 0x1B | 0x22 | 0x26 => vec![rt],
            0x00 if i.op & 0x3F == 0x28 => vec![rd], // MFSA
            _ => vec![],
        },
        _ => vec![rd],
    }
}

impl Em<'_> {
    // ---- small code helpers -------------------------------------------------------------

    fn r64(&mut self, r: u8) {
        let r = (r & 31) as usize;
        if r == 0 {
            self.f.i64c(0);
        } else {
            self.f.get(self.reg[r]);
        }
    }
    fn r32(&mut self, r: u8) {
        let r = (r & 31) as usize;
        if r == 0 {
            self.f.i32c(0);
        } else {
            self.f.get(self.reg[r]).op(I32_WRAP_I64);
        }
    }
    /// Pop an i64 into register `r`.
    fn w64(&mut self, r: usize) {
        if r == 0 {
            self.f.op(DROP);
        } else {
            self.f.set(self.reg[r]);
        }
    }
    /// Pop an i32 and write it sign-extended.
    fn w32(&mut self, r: usize) {
        self.f.op(I64_EXTEND_I32_S);
        self.w64(r);
    }
    fn ee(&mut self) {
        self.f.get(L_EE);
    }
    fn now_off(&mut self, extra: u64) {
        self.f.get(L_NOW);
        if self.off + extra != 0 {
            self.f.i64c((self.off + extra) as i64).op(I64_ADD);
        }
    }
    /// Emit `now += off` (without changing the compile-time `off`).
    fn sync_now_code(&mut self, extra: u64) {
        if self.off + extra != 0 {
            self.now_off(extra);
            self.f.set(L_NOW);
        }
    }
    fn mem_gpr_lo(&self, r: usize) -> u32 {
        match r {
            HI => off::HI as u32,
            LO => off::LO as u32,
            _ => (off::GPR + 16 * r) as u32,
        }
    }
    fn store_reg(&mut self, r: usize) {
        if self.reg[r] != 0 {
            self.ee();
            self.f.get(self.reg[r]);
            let o = self.mem_gpr_lo(r);
            self.f.mem(I64_STORE, o);
        }
    }
    fn load_reg(&mut self, r: usize) {
        if self.reg[r] != 0 {
            self.ee();
            let o = self.mem_gpr_lo(r);
            self.f.mem(I64_LOAD, o);
            self.f.set(self.reg[r]);
        }
    }
    fn flush(&mut self, rs: &[usize]) {
        for &r in rs {
            if r != 0 && self.wset[r] {
                self.store_reg(r);
            }
        }
    }
    fn reload(&mut self, rs: &[usize]) {
        for &r in rs {
            if r != 0 {
                self.load_reg(r);
            }
        }
    }
    fn ins_ptr(&self, k: usize) -> u32 {
        self.a.ins + (k * core::mem::size_of::<Ins>()) as u32
    }
    /// Delay-slot instructions calling into Rust: `setup_state` reads `blk_target`.
    fn store_target(&mut self, i: &Ins) {
        if i.flags & F_DELAY != 0 {
            self.ee();
            self.f.get(self.l_tgt);
            self.f.mem(I32_STORE, off::BLK_TARGET as u32);
        }
    }

    // ---- exits --------------------------------------------------------------------------

    /// Leave with the state "after instruction `i`" (kind from its flags) or at a block
    /// boundary, `extra` cycles beyond `off`.
    fn stub(&mut self, kind: u32, xpc: u32, xend: u32, extra: u64) {
        self.sync_now_code(extra);
        self.f.u32c(kind).set(self.l_kind);
        self.f.u32c(xpc).set(self.l_xpc);
        self.f.u32c(xend).set(self.l_xend);
        let x = self.exit.unwrap();
        self.f.br(x);
    }
    fn stop_after(&mut self, i: &Ins, extra: u64) {
        self.note_reason(29);
        let k = if i.flags & F_DELAY != 0 {
            K_DELAY
        } else if i.flags & F_BRANCH != 0 {
            K_BRANCH
        } else {
            K_PLAIN
        };
        self.stub(k, i.pc, 0, extra);
    }
    fn stub_hard(&mut self) {
        self.f.u32c(K_HARD).set(self.l_kind);
        let x = self.exit.unwrap();
        self.f.br(x);
    }
    fn stub_resume(&mut self, b: usize, k: usize) {
        self.sync_now_code(0);
        self.ee();
        self.f.u32c(self.p.blocks[b].pc).mem(I32_STORE, off::JIO_RES_PC as u32);
        self.ee();
        self.f.u32c(k as u32).mem(I32_STORE, off::JIO_RES_K as u32);
        self.f.u32c(K_RESUME).set(self.l_kind);
        let x = self.exit.unwrap();
        self.f.br(x);
    }
    /// After `ps2jit_call`: stop if the handler ended the block, note pending chain exits.
    fn after_call_status(&mut self, i: &Ins) {
        self.ee();
        self.f.mem(I32_LOAD, off::JIO_ST as u32).tee(self.l_t);
        self.f.i32c(1).op(I32_AND);
        self.f.if_();
        {
            self.f.get(self.l_t).i32c(4).op(I32_AND);
            self.f.if_();
            self.stub_hard();
            self.f.end();
            self.stop_after(i, 0);
        }
        self.f.end();
        self.f.get(self.l_t).get(self.l_pend).op(I32_OR).set(self.l_pend);
    }
    /// After an instruction with a run-time cost: stop if the limit was reached.
    fn after_dynamic_cost(&mut self, i: &Ins) {
        self.f.get(L_NOW).get(L_LIM).op(I64_GE_U);
        self.f.if_();
        self.stop_after(i, 0);
        self.f.end();
    }

    // ---- structure ----------------------------------------------------------------------

    fn body(&mut self) {
        // Prologue: load cached registers.
        for r in 1..34 {
            if self.reg[r] != 0 {
                self.load_reg(r);
            }
        }
        // MMU tables (mode changes always end a region).
        self.f.get(L_BUS).mem(I32_LOAD, off::BUS_MMU_RT as u32).set(self.l_rt);
        self.f.get(L_BUS).mem(I32_LOAD, off::BUS_MMU_WT as u32).set(self.l_wt);
        self.f.get(L_ENTRY).set(self.l_state);
        self.count(4);
        // Chain exits already pending (`run` does not require iop_sync / halted clear).
        self.ee();
        self.f.mem(I32_LOAD8_U, off::IOP_SYNC as u32);
        self.ee();
        self.f.mem(I32_LOAD8_U, off::HALTED as u32).op(I32_OR).set(self.l_pend);
        let exit = self.f.block();
        self.exit = Some(exit);
        let disp = self.f.loop_();
        self.disp = Some(disp);
        let n = self.p.blocks.len();
        let mut labels = Vec::with_capacity(n + 2);
        for _ in 0..n + 2 {
            labels.push(self.f.block());
        }
        // Innermost: the dispatch itself.
        self.f.get(self.l_state);
        let ls: Vec<Label> = labels.iter().rev().copied().collect();
        self.f.br_table(&ls, exit);
        for b in 0..n {
            self.f.end(); // closes the label of block b: its code follows
            // Self-loops ("spin") branch straight back here, not through the dispatch.
            let l = self.f.loop_();
            self.cur_loop = Some(l);
            self.block(b);
            self.f.end(); // (unreachable: every path through a block branches)
        }
        self.f.end(); // state n: the dynamic transition
        self.dyn_transition();
        self.f.end(); // state n + 1: chaining to another region
        self.far_transition();
        self.f.end(); // loop
        self.f.end(); // exit block
        self.epilogue();
    }

    fn epilogue(&mut self) {
        for r in 1..34 {
            if self.wset[r] {
                self.store_reg(r);
            }
        }
        let (ee, k, xpc) = (L_EE, self.l_kind, self.l_xpc);
        self.f.get(k).i32c(K_HARD as i32).op(I32_LT_U);
        self.f.if_();
        {
            // cur_pc = xpc; pc / next_pc / branch_pending / in_delay_slot by kind.
            self.f.get(ee).get(xpc).mem(I32_STORE, off::CUR_PC as u32);
            // pc = DELAY ? tgt : LIKELY ? xpc + 8 : xpc + 4
            self.f.get(ee);
            self.f.get(self.l_tgt);
            self.f.get(xpc).i32c(8).op(I32_ADD);
            self.f.get(xpc).i32c(4).op(I32_ADD);
            self.f.get(k).i32c(K_LIKELY as i32).op(I32_EQ).op(SELECT);
            self.f.get(k).i32c(K_DELAY as i32).op(I32_EQ).op(SELECT);
            self.f.mem(I32_STORE, off::PC as u32);
            // next_pc = BRANCH ? tgt : DELAY ? tgt + 4 : LIKELY ? xpc + 12 : xpc + 8
            self.f.get(ee);
            self.f.get(self.l_tgt);
            self.f.get(self.l_tgt).i32c(4).op(I32_ADD);
            self.f.get(xpc).i32c(12).op(I32_ADD);
            self.f.get(xpc).i32c(8).op(I32_ADD);
            self.f.get(k).i32c(K_LIKELY as i32).op(I32_EQ).op(SELECT);
            self.f.get(k).i32c(K_DELAY as i32).op(I32_EQ).op(SELECT);
            self.f.get(k).i32c(K_BRANCH as i32).op(I32_EQ).op(SELECT);
            self.f.mem(I32_STORE, off::NEXT_PC as u32);
            self.f.get(ee).get(k).i32c(K_BRANCH as i32).op(I32_EQ).mem(I32_STORE8, off::BRANCH_PENDING as u32);
            self.f.get(ee).get(k).i32c(K_DELAY as i32).op(I32_EQ).mem(I32_STORE8, off::IN_DELAY_SLOT as u32);
        }
        self.f.end();
        self.f.get(ee).get(k).mem(I32_STORE, off::JIO_KIND as u32);
        self.f.get(ee).get(self.l_xend).mem(I32_STORE, off::JIO_PREV_END as u32);
        self.f.get(L_NOW);
    }

    /// Indices where segments start (see the limit check in `block`).
    fn segment_starts(&self, b: usize) -> Vec<usize> {
        let bl = &self.p.blocks[b];
        let ins = &self.p.ins[bl.start..bl.start + bl.len];
        let n = ins.len();
        let mut s = vec![0];
        for k in 0..n {
            let helper = kind(&ins[k]) != Kind::Inline;
            let sb_delay = ins[k].flags & F_DELAY != 0 && k > 0 && is_cond(ins[k - 1].h);
            if (helper || sb_delay) && k + 1 < n {
                s.push(k + 1);
            }
        }
        s.dedup();
        s
    }

    /// Cycles from segment start `a` up to the boundary after instruction n-2 (or the next
    /// segment), excluding a helper at the segment end.
    fn segment_cost(&self, b: usize, a: usize, next: usize) -> u64 {
        let bl = &self.p.blocks[b];
        let ins = &self.p.ins[bl.start..bl.start + bl.len];
        let n = ins.len();
        let last = (next - 1).min(n.saturating_sub(2));
        let mut c = 0;
        if n < 2 {
            return 0;
        }
        for i in &ins[a..=last.max(a).min(n - 1)] {
            if kind(i) != Kind::Inline {
                break;
            }
            c += cost(i);
        }
        if a > n - 2 {
            0
        } else {
            c
        }
    }

    fn lim_check(&mut self, b: usize, a: usize, next: usize) {
        let c = self.segment_cost(b, a, next);
        if c == 0 {
            return;
        }
        self.now_off(c);
        self.f.get(L_LIM).op(I64_GE_U);
        self.f.if_();
        self.stub_resume(b, a);
        self.f.end();
    }

    fn block(&mut self, b: usize) {
        self.off = 0;
        let bl = self.p.blocks[b].clone();
        let ins: Vec<Ins> = self.p.ins[bl.start..bl.start + bl.len].to_vec();
        let n = ins.len();
        let segs = self.segment_starts(b);
        let end = bl.pc.wrapping_add(4 * (n as u32 - 1));
        let stash = if bl.idle_jr { prefix_writes(bl.plen, &ins) } else { vec![] };
        let mut k = 0;
        while k < n {
            if k == 0 && bl.idle_jr {
                for (j, &r) in stash.iter().enumerate() {
                    self.f.get(self.reg[r]).set(self.stash[j]);
                }
                self.f.get(L_NOW).set(self.l_t0);
            }
            if let Some(si) = segs.iter().position(|&s| s == k) {
                let next = segs.get(si + 1).copied().unwrap_or(n);
                self.lim_check(b, k, next);
            }
            let i = ins[k];
            let gk = bl.start + k;
            if i.flags & F_BRANCH != 0 {
                // Branch + delay slot.
                let ds = ins[k + 1];
                self.branch(&i);
                if is_likely(&i) {
                    // Not taken: the delay slot is skipped.
                    self.f.get(self.l_c).op(I32_EQZ);
                    self.f.if_();
                    {
                        let save = self.off;
                        self.off += 1;
                        if is_bc1(i.op) {
                            // Generic likely branch: hard exit with the post-skip state.
                            self.ee();
                            self.f.i64c(0).mem(I64_STORE, off::BLK_LIMIT as u32);
                            self.ee();
                            self.f.i32c(1).mem(I32_STORE8, off::BLK_HARD as u32);
                            self.stub(K_LIKELY, i.pc, end, 0);
                        } else {
                            self.transition(b, K_LIKELY, i.pc, k, Some(i.pc.wrapping_add(8)));
                        }
                        self.off = save;
                    }
                    self.f.end();
                }
                self.off += 1;
                self.ins(&ds, gk + 1);
                let target = if is_bc1(i.op) { i.pc.wrapping_add(4).wrapping_add((i.imm as i32 as u32) << 2) } else { i.imm };
                let last = k + 1 == n - 1;
                match i.h {
                    H::h_jr | H::h_jalr => {
                        // Dynamic target. `exec`'s spin first (back to the block start at the
                        // end of its prefix), else the region's shared dynamic transition.
                        if k + 2 == bl.plen {
                            self.f.get(self.l_tgt).u32c(bl.pc).op(I32_EQ);
                            self.f.if_();
                            let save = self.off;
                            if bl.idle_jr {
                                // The interpreter would check for an idle loop: undo, resume.
                                let ent = self.a.map + (super::map_index(bl.pc) * off::ENTRY_SIZE) as u32;
                                self.f.get(L_FLAGS).i32c(FL_IDLE).op(I32_AND).i32c(0).op(I32_NE);
                                self.f.i32c(0).mem(I32_LOAD8_U, ent + off::ENTRY_FAILS as u32);
                                self.f.i32c(IDLE_GIVE_UP as i32).op(I32_LT_U).op(I32_AND);
                                self.f.if_();
                                for (j, &r) in stash.iter().enumerate() {
                                    self.f.get(self.stash[j]).set(self.reg[r]);
                                }
                                self.f.get(self.l_t0).set(L_NOW);
                                self.off = 0;
                                self.stub_resume(b, 0);
                                self.f.end();
                                self.off = save;
                            }
                            self.transition(b, K_DELAY, ds.pc, k + 1, Some(bl.pc));
                            self.off = save;
                            self.f.end();
                        }
                        self.sync_now_code(0);
                        self.f.u32c(ds.pc).set(self.l_xpc);
                        self.f.u32c(end).set(self.l_xend);
                        self.f.u32c(self.p.blocks.len() as u32).set(self.l_state);
                        let d = self.disp.unwrap();
                        self.f.br(d);
                    }
                    H::h_j | H::h_jal => self.transition(b, K_DELAY, ds.pc, k + 1, Some(target)),
                    _ if is_likely(&i) => self.transition(b, K_DELAY, ds.pc, k + 1, Some(target)),
                    _ => {
                        // Conditional (superblock or generic BC1x): taken leaves the block.
                        let t = target;
                        if t != ds.pc.wrapping_add(4) {
                            self.f.get(self.l_c);
                            self.f.if_();
                            let save = self.off;
                            self.transition(b, K_DELAY, ds.pc, k + 1, Some(t));
                            self.off = save;
                            self.f.end();
                        }
                        if last || is_bc1(i.op) {
                            self.transition(b, K_DELAY, ds.pc, k + 1, Some(ds.pc.wrapping_add(4)));
                        }
                    }
                }
                k += 2;
                continue;
            }
            self.ins(&i, gk);
            if k == n - 1 {
                if i.flags & F_EXIT != 0 {
                    self.stub(K_PLAIN, i.pc, end, 0);
                } else {
                    self.transition(b, K_PLAIN, i.pc, k, Some(i.pc.wrapping_add(4)));
                }
            }
            k += 1;
        }
    }

    /// Leave block `b` after its instruction `xk` (exit kind `xkind`, pc `xpc`) towards
    /// `target`, emulating the chain loop of `Ee::run` between blocks.
    fn transition(&mut self, b: usize, xkind: u32, xpc: u32, xk: usize, target: Option<u32>) {
        let src = self.p.blocks[b].clone();
        let end = src.pc.wrapping_add(4 * (src.len as u32 - 1));
        let Some(t) = target else {
            self.note_reason(R_NO_TARGET);
            self.stub(xkind, xpc, end, 0);
            return;
        };
        let Some(&h) = self.p.index.get(&t) else {
            // Another region may hold it: shared code chains there.
            self.sync_now_code(0);
            self.f.u32c(xkind).set(self.l_kind);
            self.f.u32c(xpc).set(self.l_xpc);
            self.f.u32c(end).set(self.l_xend);
            self.f.u32c(t).set(self.l_tgt);
            self.f.u32c(self.p.blocks.len() as u32 + 1).set(self.l_state);
            let d = self.disp.unwrap();
            self.f.br(d);
            return;
        };
        let hb = self.p.blocks[h].clone();
        // `exec` keeps iterating a self-loop that branches back at the end of its prefix.
        let spin = xkind == K_DELAY && xk + 1 == src.plen && t == src.pc;
        self.sync_now_code(0);
        let saved = self.off;
        self.off = 0;
        let bad = self.f.block();
        // Chain-level exits: iop_sync / halted, budget.
        self.f.get(self.l_pend);
        self.bail(bad, 1);
        self.f.get(L_NOW).get(L_STOP).op(I64_GE_U);
        self.bail(bad, 2);
        if t >= 0x8000_0000 {
            self.f.get(L_FLAGS).i32c(FL_USER).op(I32_AND);
            self.bail(bad, 14);
        }
        if !spin {
            self.chain_checks(t, &hb, h, end, bad);
        } else {
            // `exec` spins only when no probe is running; else the chain loop runs.
            self.ee();
            self.f.mem(I32_LOAD8_U, off::PROBING as u32);
            self.f.if_();
            self.chain_checks(t, &hb, h, end, bad);
            self.f.end();
        }
        if spin {
            self.count(1);
            let l = self.cur_loop.unwrap();
            self.f.br(l);
        } else {
            self.count(0);
            self.f.u32c(h as u32).set(self.l_state);
            let d = self.disp.unwrap();
            self.f.br(d);
        }
        self.f.end();
        self.stub(xkind, xpc, end, 0);
        self.off = saved;
    }

    /// Transition to the dynamic target `l_tgt` (jr / jalr) of the delay slot `l_xpc` ending
    /// a block at `l_xend`: `chain_checks` with run-time addresses. Per-block data and a
    /// small hash from pc to block are in the region's `jgen` array (see `Region`).
    fn dyn_transition(&mut self) {
        let nb = self.p.blocks.len() as u32;
        let info = self.a.jgen;
        let table = info + 16 * nb;
        let (t, ip, ep) = (self.l_tgt, self.l_p, self.l_a);
        self.off = 0;
        let bad = self.f.block();
        self.f.get(self.l_pend);
        self.bail(bad, 1);
        self.f.get(L_NOW).get(L_STOP).op(I64_GE_U);
        self.bail(bad, 2);
        self.user_check(bad);
        // Block of the region at this pc?
        self.f.get(t).i32c(2).op(I32_SHR_U).i32c(DYN_HASH as i32 - 1).op(I32_AND).i32c(2).op(I32_SHL);
        self.f.mem(I32_LOAD, table).tee(self.l_c).op(I32_EQZ);
        self.far(bad);
        self.f.get(self.l_c).i32c(1).op(I32_SUB).tee(self.l_c).i32c(4).op(I32_SHL).set(ip);
        self.f.get(ip).mem(I32_LOAD, info + 8).get(t).op(I32_NE);
        self.far(bad);
        // Its interpreter map entry.
        self.f.get(t).i32c(2).op(I32_SHR_U).u32c(MAP_MASK as u32).op(I32_AND);
        self.f.u32c(off::ENTRY_SIZE as u32).op(I32_MUL).u32c(self.a.map).op(I32_ADD).set(ep);
        self.f.get(ip).mem(I32_LOAD, info + 12).i32c(1).op(I32_AND);
        self.f.if_();
        {
            self.f.get(ip).mem(I32_LOAD, info + 12).i32c(12).op(I32_SHR_U); // physical page
            self.f.i32c(2).op(I32_SHL).mem(I32_LOAD, self.a.gen);
            self.f.get(ip).mem(I32_LOAD, info).op(I32_NE);
            self.bail(bad, 3);
            self.f.get(ep).mem(I32_LOAD, off::ENTRY_START as u32);
            self.f.get(ip).mem(I32_LOAD, info + 4).op(I32_NE);
            self.bail(bad, 4);
        }
        self.f.end();
        self.f.get(ep).mem(I32_LOAD, off::ENTRY_PC as u32).get(t).op(I32_NE);
        self.bail(bad, 5);
        self.f.get(ip).mem(I32_LOAD, info + 12).i32c(2).op(I32_AND);
        self.f.get(L_FLAGS).i32c(FL_IDLE).op(I32_AND).op(I32_AND).i32c(0).op(I32_NE);
        self.f.get(ep).mem(I32_LOAD8_U, off::ENTRY_FAILS as u32);
        self.f.i32c(IDLE_GIVE_UP as i32).op(I32_LT_U).op(I32_AND);
        self.bail(bad, 6);
        self.f.get(L_FLAGS).i32c(FL_PARK).op(I32_AND);
        self.f.if_();
        {
            self.ee();
            self.f.mem(I32_LOAD8_U, off::PROBING as u32);
            self.f.if_();
            {
                self.ee();
                self.f.mem(I32_LOAD, off::JIO_PROBE_PC as u32).get(t).op(I32_EQ);
                self.bail(bad, 7);
                self.f.get(L_BUS).mem(I32_LOAD8_U, off::BUS_PROBE_EXT as u32);
                self.bail(bad, 8);
                self.f.get(L_BUS).mem(I64_LOAD, off::BUS_IOP_EPOCH as u32);
                self.ee();
                self.f.mem(I64_LOAD, off::JIO_PROBE_EPOCH as u32).op(I64_NE);
                self.bail(bad, 9);
                self.f.get(L_NOW);
                self.ee();
                self.f.mem(I64_LOAD, off::JIO_PROBE_START as u32).op(I64_SUB);
                self.f.i64c(PARK_MAX as i64).op(I64_GT_U);
                self.bail(bad, 10);
            }
            self.f.else_();
            {
                self.f.get(t).get(self.l_xend).op(I32_LE_U);
                self.f.if_();
                self.f.get(ep).mem(I32_LOAD8_U, off::ENTRY_PFAILS as u32).tee(self.l_t);
                self.f.i32c(PROBE_GIVE_UP as i32).op(I32_LT_U);
                self.bail(bad, 11);
                self.f.get(ep).get(self.l_t).i32c(1).op(I32_ADD).mem(I32_STORE8, off::ENTRY_PFAILS as u32);
                self.f.end();
            }
            self.f.end();
        }
        self.f.end();
        self.count(2);
        self.f.get(self.l_c).set(self.l_state);
        let d = self.disp.unwrap();
        self.f.br(d);
        self.f.end();
        self.f.u32c(K_DELAY).set(self.l_kind);
        let x = self.exit.unwrap();
        self.f.br(x);
    }

    /// If the i32 on the stack is non-zero: continue in `far_transition` (state n + 1) with
    /// kind K_DELAY (`l_tgt`, `l_xpc`, `l_xend` are set).
    fn far(&mut self, _bad: Label) {
        self.f.if_();
        self.f.u32c(K_DELAY).set(self.l_kind);
        self.f.u32c(self.p.blocks.len() as u32 + 1).set(self.l_state);
        let d = self.disp.unwrap();
        self.f.br(d);
        self.f.end();
    }

    /// Chain to block `l_tgt` of another region (exit kind `l_kind` at `l_xpc`, block end
    /// `l_xend`): the chain loop's checks with run-time addresses (the target's data from its
    /// region via `EEnt`), then registers are written back and the target region is called;
    /// its result is returned as is (its exit wrote the state). Nesting is bounded by
    /// `MAX_HOPS` (`JitIo::depth`), beyond which the chain returns to `Ee::run`.
    fn far_transition(&mut self) {
        let (t, ip, ep, xp) = (self.l_tgt, self.l_p, self.l_a, self.l_c);
        self.off = 0;
        let bad = self.f.block();
        self.f.get(self.l_pend);
        self.bail(bad, 1);
        self.f.get(L_NOW).get(L_STOP).op(I64_GE_U);
        self.bail(bad, 2);
        self.user_check(bad);
        self.ee();
        self.f.mem(I32_LOAD, off::JIO_DEPTH as u32).u32c(MAX_HOPS).op(I32_GE_U);
        self.bail(bad, 13);
        // Entry table: some region holds the target.
        self.f.get(t).i32c(2).op(I32_SHR_U).u32c(MAP_MASK as u32).op(I32_AND);
        self.f.i32c(20).op(I32_MUL).u32c(self.a.emap).op(I32_ADD).tee(xp);
        self.f.mem(I32_LOAD, 0).get(t).op(I32_NE);
        self.bail(bad, R_NO_TARGET);
        self.f.get(xp).mem(I32_LOAD, 4).op(I32_EQZ);
        self.bail(bad, R_NO_TARGET);
        // Its per-block data.
        self.f.get(xp).mem(I32_LOAD, 16).get(xp).mem(I32_LOAD, 8).i32c(4).op(I32_SHL).op(I32_ADD).set(ip);
        // The interpreter's map entry.
        self.f.get(t).i32c(2).op(I32_SHR_U).u32c(MAP_MASK as u32).op(I32_AND);
        self.f.u32c(off::ENTRY_SIZE as u32).op(I32_MUL).u32c(self.a.map).op(I32_ADD).set(ep);
        self.f.get(ip).mem(I32_LOAD, 12).i32c(1).op(I32_AND);
        self.f.if_();
        {
            self.f.get(ip).mem(I32_LOAD, 12).i32c(12).op(I32_SHR_U); // physical page
            self.f.i32c(2).op(I32_SHL).mem(I32_LOAD, self.a.gen);
            self.f.get(ip).mem(I32_LOAD, 0).op(I32_NE);
            self.bail(bad, 3);
            self.f.get(ep).mem(I32_LOAD, off::ENTRY_START as u32);
            self.f.get(ip).mem(I32_LOAD, 4).op(I32_NE);
            self.bail(bad, 4);
        }
        self.f.end();
        self.f.get(ep).mem(I32_LOAD, off::ENTRY_PC as u32).get(t).op(I32_NE);
        self.bail(bad, 5);
        self.f.get(ip).mem(I32_LOAD, 12).i32c(2).op(I32_AND);
        self.f.get(L_FLAGS).i32c(FL_IDLE).op(I32_AND).op(I32_AND).i32c(0).op(I32_NE);
        self.f.get(ep).mem(I32_LOAD8_U, off::ENTRY_FAILS as u32);
        self.f.i32c(IDLE_GIVE_UP as i32).op(I32_LT_U).op(I32_AND);
        self.bail(bad, 6);
        self.f.get(L_FLAGS).i32c(FL_PARK).op(I32_AND);
        self.f.if_();
        {
            self.ee();
            self.f.mem(I32_LOAD8_U, off::PROBING as u32);
            self.f.if_();
            {
                self.ee();
                self.f.mem(I32_LOAD, off::JIO_PROBE_PC as u32).get(t).op(I32_EQ);
                self.bail(bad, 7);
                self.f.get(L_BUS).mem(I32_LOAD8_U, off::BUS_PROBE_EXT as u32);
                self.bail(bad, 8);
                self.f.get(L_BUS).mem(I64_LOAD, off::BUS_IOP_EPOCH as u32);
                self.ee();
                self.f.mem(I64_LOAD, off::JIO_PROBE_EPOCH as u32).op(I64_NE);
                self.bail(bad, 9);
                self.f.get(L_NOW);
                self.ee();
                self.f.mem(I64_LOAD, off::JIO_PROBE_START as u32).op(I64_SUB);
                self.f.i64c(PARK_MAX as i64).op(I64_GT_U);
                self.bail(bad, 10);
            }
            self.f.else_();
            {
                self.f.get(t).get(self.l_xend).op(I32_LE_U);
                self.f.if_();
                self.f.get(ep).mem(I32_LOAD8_U, off::ENTRY_PFAILS as u32).tee(self.l_t);
                self.f.i32c(PROBE_GIVE_UP as i32).op(I32_LT_U);
                self.bail(bad, 11);
                self.f.get(ep).get(self.l_t).i32c(1).op(I32_ADD).mem(I32_STORE8, off::ENTRY_PFAILS as u32);
                self.f.end();
            }
            self.f.end();
        }
        self.f.end();
        // Go: registers back to memory, then the target region continues the chain.
        for r in 1..34 {
            if self.wset[r] {
                self.store_reg(r);
            }
        }
        self.ee();
        self.f.get(L_EE).mem(I32_LOAD, off::JIO_DEPTH as u32).i32c(1).op(I32_ADD).mem(I32_STORE, off::JIO_DEPTH as u32);
        self.f.get(L_EE).get(L_BUS).get(L_NOW).get(L_LIM).get(L_STOP);
        self.f.get(xp).mem(I32_LOAD, 8).get(L_FLAGS);
        self.f.get(xp).mem(I32_LOAD, 12);
        self.count(3);
        self.f.call_indirect(self.im.region);
        self.f.op(RETURN);
        self.f.end();
        let x = self.exit.unwrap();
        self.f.br(x);
    }

    /// The chain loop's checks before it would run block `h` (pc `t`) after a block ending at
    /// `end`: lookup, idle candidate, polling-loop probe.
    fn chain_checks(&mut self, t: u32, hb: &PBlock, h: usize, end: u32, bad: Label) {
        let idx = super::map_index(t);
        let ent = self.a.map + (idx * super::off::ENTRY_SIZE) as u32;
        if hb.ram {
            // Interpreter lookup: page generation unchanged since validation.
            let page = hb.ppage;
            self.f.i32c(0).mem(I32_LOAD, self.a.gen + 4 * page);
            self.f.i32c(0).mem(I32_LOAD, self.a.jgen + 16 * h as u32);
            self.f.op(I32_NE);
            self.bail(bad, 3);
            // ... and the map still holds the interpreter block known to equal this one.
            self.f.i32c(0).mem(I32_LOAD, ent + off::ENTRY_START as u32);
            self.f.i32c(0).mem(I32_LOAD, self.a.jgen + 16 * h as u32 + 4);
            self.f.op(I32_NE);
            self.bail(bad, 4);
        }
        // ... and the block map still holds this block (else it would be rebuilt).
        self.f.i32c(0).mem(I32_LOAD, ent + off::ENTRY_PC as u32);
        self.f.u32c(t).op(I32_NE);
        self.bail(bad, 5);
        if hb.idle_cand {
            // Idle-loop candidate: the interpreter checks it.
            self.f.get(L_FLAGS).i32c(FL_IDLE).op(I32_AND).i32c(0).op(I32_NE);
            self.f.i32c(0).mem(I32_LOAD8_U, ent + off::ENTRY_FAILS as u32);
            self.f.i32c(IDLE_GIVE_UP as i32).op(I32_LT_U).op(I32_AND);
            self.bail(bad, 6);
        }
        // Polling-loop probe (only with parking allowed).
        self.f.get(L_FLAGS).i32c(FL_PARK).op(I32_AND);
        self.f.if_();
        {
            self.ee();
            self.f.mem(I32_LOAD8_U, off::PROBING as u32);
            self.f.if_();
            {
                // Probing: the chain loop ends or checks the probe at its head, after
                // outside changes and after PARK_MAX cycles.
                self.ee();
                self.f.mem(I32_LOAD, off::JIO_PROBE_PC as u32).u32c(t).op(I32_EQ);
                self.bail(bad, 7);
                self.f.get(L_BUS).mem(I32_LOAD8_U, off::BUS_PROBE_EXT as u32);
                self.bail(bad, 8);
                self.f.get(L_BUS).mem(I64_LOAD, off::BUS_IOP_EPOCH as u32);
                self.ee();
                self.f.mem(I64_LOAD, off::JIO_PROBE_EPOCH as u32).op(I64_NE);
                self.bail(bad, 9);
                self.f.get(L_NOW);
                self.ee();
                self.f.mem(I64_LOAD, off::JIO_PROBE_START as u32).op(I64_SUB);
                self.f.i64c(PARK_MAX as i64).op(I64_GT_U);
                self.bail(bad, 10);
            }
            if t <= end {
                // Backward entry while not probing: probe bookkeeping.
                self.f.else_();
                self.f.i32c(0).mem(I32_LOAD8_U, ent + off::ENTRY_PFAILS as u32).tee(self.l_t);
                self.f.i32c(PROBE_GIVE_UP as i32).op(I32_LT_U);
                self.bail(bad, 11);
                self.f.i32c(0).get(self.l_t).i32c(1).op(I32_ADD).mem(I32_STORE8, ent + off::ENTRY_PFAILS as u32);
            }
            self.f.end();
        }
        self.f.end();
    }

    /// Not in kernel mode (`FL_USER`) and the run-time target `l_tgt` is in kseg0..kseg3:
    /// leave (the interpreter raises the address error or checks the segment).
    fn user_check(&mut self, bad: Label) {
        self.f.get(self.l_tgt).i32c(31).op(I32_SHR_U);
        self.f.get(L_FLAGS).i32c(2).op(I32_SHR_U).op(I32_AND);
        self.bail(bad, 14);
    }

    /// Leave through `bad` if the i32 on the stack is non-zero, noting `reason` in
    /// `JitIo::reason` (diagnostics: why a chain transition failed).
    fn bail(&mut self, bad: Label, reason: u32) {
        self.f.if_();
        self.note_reason(reason);
        self.f.br(bad);
        self.f.end();
    }
    /// Profiling: `COUNTERS[k] += 1` (only with `COUNT` set at compile time).
    /// Profiling: increment `COUNTERS[k]` (when `COUNT` is set at compile time).
    fn count(&mut self, k: usize) {
        if COUNT.load(core::sync::atomic::Ordering::Relaxed) {
            let a = COUNTERS[k].as_ptr() as usize as u32;
            self.f.i32c(0).i32c(0).mem(I64_LOAD, a).i64c(1).op(I64_ADD).mem(I64_STORE, a);
        }
    }
    fn note_reason(&mut self, reason: u32) {
        if !REASONS.load(core::sync::atomic::Ordering::Relaxed) {
            return;
        }
        self.ee();
        self.f.u32c(reason).mem(I32_STORE, off::JIO_REASON as u32);
    }

    /// Evaluate a branch: sets `l_c` (taken) and `l_tgt` (the target `blk_target` would get).
    fn branch(&mut self, i: &Ins) {
        let pc8 = i.pc.wrapping_add(8);
        let cond = |e: &mut Self| match i.h {
            H::h_beq | H::h_beql => {
                e.r64(i.rs);
                e.r64(i.rt);
                e.f.op(I64_EQ);
            }
            H::h_bne | H::h_bnel => {
                e.r64(i.rs);
                e.r64(i.rt);
                e.f.op(I64_NE);
            }
            H::h_blez | H::h_blezl => {
                e.r64(i.rs);
                e.f.i64c(0).op(I64_LE_S);
            }
            H::h_bgtz | H::h_bgtzl => {
                e.r64(i.rs);
                e.f.i64c(0).op(I64_GT_S);
            }
            H::h_bltz | H::h_bltzl | H::h_bltzal | H::h_bltzall => {
                e.r64(i.rs);
                e.f.i64c(0).op(I64_LT_S);
            }
            H::h_bgez | H::h_bgezl | H::h_bgezal | H::h_bgezall => {
                e.r64(i.rs);
                e.f.i64c(0).op(I64_GE_S);
            }
            _ => unreachable!(),
        };
        match i.h {
            H::h_j | H::h_jal => {
                if i.h == H::h_jal {
                    self.f.i64c(pc8 as i32 as i64);
                    self.w64(31);
                }
                self.f.u32c(i.imm).set(self.l_tgt);
                self.f.i32c(1).set(self.l_c);
            }
            H::h_jr | H::h_jalr => {
                self.r32(i.rs);
                self.f.set(self.l_tgt);
                if i.h == H::h_jalr {
                    self.f.i64c(pc8 as i32 as i64);
                    self.w64(i.rd as usize & 31);
                }
                self.f.i32c(1).set(self.l_c);
            }
            H::h_generic => {
                // BC1F / BC1T / BC1FL / BC1TL on FCR31.C.
                self.ee();
                self.f.mem(I32_LOAD, off::FCR31 as u32).i32c(23).op(I32_SHR_U).i32c(1).op(I32_AND);
                if (i.op >> 16) & 1 == 0 {
                    self.f.op(I32_EQZ);
                }
                self.f.set(self.l_c);
                let t = i.pc.wrapping_add(4).wrapping_add((i.imm as i32 as u32) << 2);
                self.f.u32c(t).u32c(pc8).get(self.l_c).op(SELECT).set(self.l_tgt);
            }
            _ => {
                cond(self);
                self.f.set(self.l_c);
                if matches!(i.h, H::h_bltzal | H::h_bgezal | H::h_bltzall | H::h_bgezall) {
                    self.f.i64c(pc8 as i32 as i64);
                    self.w64(31);
                }
                if is_likely(i) {
                    self.f.u32c(i.imm).set(self.l_tgt);
                } else {
                    self.f.u32c(i.imm).u32c(pc8).get(self.l_c).op(SELECT).set(self.l_tgt);
                }
            }
        }
    }

    // ---- instructions -------------------------------------------------------------------

    /// Translate one non-branch instruction (`gk`: index in the region's instruction array).
    fn ins(&mut self, i: &Ins, gk: usize) {
        match kind(i) {
            Kind::Inline => {}
            Kind::Fpu => {
                self.ee();
                self.f.u32c(i.op).call(self.im.fpu).op(I64_EXTEND_I32_U);
                self.now_off(0);
                self.f.op(I64_ADD).set(L_NOW);
                self.off = 0;
                self.after_dynamic_cost(i);
                return;
            }
            Kind::Mmi => {
                let rs = [i.rs as usize & 31, i.rt as usize & 31, i.rd as usize & 31, HI, LO];
                self.flush(&rs);
                self.ee();
                self.f.u32c(i.op).call(self.im.mmi).op(I64_EXTEND_I32_U);
                self.now_off(0);
                self.f.op(I64_ADD).set(L_NOW);
                self.off = 0;
                self.reload(&[i.rd as usize & 31, HI, LO]);
                self.after_dynamic_cost(i);
                return;
            }
            Kind::Call => {
                let all: Vec<usize> = (1..34).collect();
                let regs: Vec<usize> = match i.h {
                    H::h_generic => all,
                    _ => vec![i.rs as usize & 31, i.rt as usize & 31],
                };
                self.flush(&regs);
                self.store_target(i);
                self.ee();
                let ip = self.ins_ptr(gk);
                self.f.get(L_BUS).u32c(ip);
                self.now_off(0);
                self.f.call(self.im.call).set(L_NOW);
                self.off = 0;
                self.reload(&regs);
                self.after_call_status(i);
                self.after_dynamic_cost(i);
                return;
            }
        }
        let c = cost(i);
        let (rs, rt, rd) = (i.rs, i.rt, i.rd as usize & 31);
        let rtw = rt as usize & 31;
        let sa = i.sa as i64;
        macro_rules! alu64 {
            ($a:expr, $o:expr) => {{
                self.r64(rs);
                self.r64(rt);
                self.f.op($o);
                self.w64($a);
            }};
        }
        macro_rules! alu32 {
            ($o:expr) => {{
                self.r32(rs);
                self.r32(rt);
                self.f.op($o);
                self.w32(rd);
            }};
        }
        match i.h {
            H::h_nop1 | H::h_nop2 => {}
            H::h_addiu => {
                self.r32(rs);
                self.f.u32c(i.imm).op(I32_ADD);
                self.w32(rtw);
            }
            H::h_daddiu => {
                self.r64(rs);
                self.f.i64c(i.imm as i32 as i64).op(I64_ADD);
                self.w64(rtw);
            }
            H::h_slti => {
                self.r64(rs);
                self.f.i64c(i.imm as i32 as i64).op(I64_LT_S).op(I64_EXTEND_I32_U);
                self.w64(rtw);
            }
            H::h_sltiu => {
                self.r64(rs);
                self.f.i64c(i.imm as i32 as i64).op(I64_LT_U).op(I64_EXTEND_I32_U);
                self.w64(rtw);
            }
            H::h_andi | H::h_ori | H::h_xori => {
                self.r64(rs);
                self.f.i64c(i.imm as i64);
                let o = match i.h {
                    H::h_andi => I64_AND,
                    H::h_ori => I64_OR,
                    _ => I64_XOR,
                };
                self.f.op(o);
                self.w64(rtw);
            }
            H::h_lui => {
                self.f.i64c(i.imm as i32 as i64);
                self.w64(rtw);
            }
            H::h_sll | H::h_srl | H::h_sra => {
                self.r32(rt);
                self.f.i32c(sa as i32 & 31);
                self.f.op(match i.h {
                    H::h_sll => I32_SHL,
                    H::h_srl => I32_SHR_U,
                    _ => I32_SHR_S,
                });
                self.w32(rd);
            }
            H::h_sllv | H::h_srlv | H::h_srav => {
                self.r32(rt);
                self.r32(rs);
                self.f.op(match i.h {
                    H::h_sllv => I32_SHL,
                    H::h_srlv => I32_SHR_U,
                    _ => I32_SHR_S,
                });
                self.w32(rd);
            }
            H::h_dsllv | H::h_dsrlv | H::h_dsrav => {
                self.r64(rt);
                self.r64(rs);
                self.f.op(match i.h {
                    H::h_dsllv => I64_SHL,
                    H::h_dsrlv => I64_SHR_U,
                    _ => I64_SHR_S,
                });
                self.w64(rd);
            }
            H::h_dsll | H::h_dsrl | H::h_dsra => {
                self.r64(rt);
                self.f.i64c(sa & 63);
                self.f.op(match i.h {
                    H::h_dsll => I64_SHL,
                    H::h_dsrl => I64_SHR_U,
                    _ => I64_SHR_S,
                });
                self.w64(rd);
            }
            H::h_movz | H::h_movn => {
                self.r64(rs);
                self.r64(rd as u8);
                self.r64(rt);
                if i.h == H::h_movz {
                    self.f.op(I64_EQZ);
                } else {
                    self.f.i64c(0).op(I64_NE);
                }
                self.f.op(SELECT);
                self.w64(rd);
            }
            H::h_mfhi => {
                self.f.get(self.reg[HI]);
                self.w64(rd);
            }
            H::h_mflo => {
                self.f.get(self.reg[LO]);
                self.w64(rd);
            }
            H::h_mthi => {
                self.r64(rs);
                self.f.set(self.reg[HI]);
            }
            H::h_mtlo => {
                self.r64(rs);
                self.f.set(self.reg[LO]);
            }
            H::h_addu => alu32!(I32_ADD),
            H::h_subu => alu32!(I32_SUB),
            H::h_daddu => alu64!(rd, I64_ADD),
            H::h_dsubu => alu64!(rd, I64_SUB),
            H::h_and => alu64!(rd, I64_AND),
            H::h_or => alu64!(rd, I64_OR),
            H::h_xor => {
                let o = if BREAK_XOR.load(core::sync::atomic::Ordering::Relaxed) { I64_OR } else { I64_XOR };
                alu64!(rd, o)
            }
            H::h_nor => {
                self.r64(rs);
                self.r64(rt);
                self.f.op(I64_OR).i64c(-1).op(I64_XOR);
                self.w64(rd);
            }
            H::h_slt => {
                self.r64(rs);
                self.r64(rt);
                self.f.op(I64_LT_S).op(I64_EXTEND_I32_U);
                self.w64(rd);
            }
            H::h_sltu => {
                self.r64(rs);
                self.r64(rt);
                self.f.op(I64_LT_U).op(I64_EXTEND_I32_U);
                self.w64(rd);
            }
            H::h_mult | H::h_multu => {
                let ext = if i.h == H::h_mult { I64_EXTEND_I32_S } else { I64_EXTEND_I32_U };
                self.r32(rs);
                self.f.op(ext);
                self.r32(rt);
                self.f.op(ext).op(I64_MUL).set(self.l_x);
                self.f.get(self.l_x).op(I32_WRAP_I64).op(I64_EXTEND_I32_S).set(self.reg[LO]);
                self.f.get(self.l_x).i64c(32).op(I64_SHR_U).op(I32_WRAP_I64).op(I64_EXTEND_I32_S).set(self.reg[HI]);
                if rd != 0 {
                    self.f.get(self.reg[LO]);
                    self.w64(rd);
                }
            }
            H::h_div => {
                // q, r with MIPS semantics for /0 and MIN / -1.
                self.r32(rs);
                self.f.set(self.l_a);
                self.r32(rt);
                self.f.set(self.l_p);
                self.f.get(self.l_p).op(I32_EQZ);
                self.f.if_();
                {
                    self.f.i32c(1).i32c(-1).get(self.l_a).i32c(0).op(I32_LT_S).op(SELECT);
                    self.f.op(I64_EXTEND_I32_S).set(self.reg[LO]);
                    self.f.get(self.l_a).op(I64_EXTEND_I32_S).set(self.reg[HI]);
                }
                self.f.else_();
                {
                    self.f.get(self.l_a).i32c(i32::MIN).op(I32_EQ);
                    self.f.get(self.l_p).i32c(-1).op(I32_EQ).op(I32_AND);
                    self.f.if_();
                    self.f.i64c(i32::MIN as i64).set(self.reg[LO]);
                    self.f.i64c(0).set(self.reg[HI]);
                    self.f.else_();
                    self.f.get(self.l_a).get(self.l_p).op(I32_DIV_S).op(I64_EXTEND_I32_S).set(self.reg[LO]);
                    self.f.get(self.l_a).get(self.l_p).op(I32_REM_S).op(I64_EXTEND_I32_S).set(self.reg[HI]);
                    self.f.end();
                }
                self.f.end();
            }
            H::h_divu => {
                self.r32(rs);
                self.f.set(self.l_a);
                self.r32(rt);
                self.f.set(self.l_p);
                self.f.get(self.l_p).op(I32_EQZ);
                self.f.if_();
                self.f.i64c(-1).set(self.reg[LO]);
                self.f.get(self.l_a).op(I64_EXTEND_I32_S).set(self.reg[HI]);
                self.f.else_();
                self.f.get(self.l_a).get(self.l_p).op(I32_DIV_U).op(I64_EXTEND_I32_S).set(self.reg[LO]);
                self.f.get(self.l_a).get(self.l_p).op(I32_REM_U).op(I64_EXTEND_I32_S).set(self.reg[HI]);
                self.f.end();
            }
            H::h_add | H::h_sub | H::h_addi => {
                // 32-bit trapping: compute in 64 bits and compare with the 32-bit result.
                self.r32(rs);
                self.f.op(I64_EXTEND_I32_S);
                if i.h == H::h_addi {
                    self.f.i64c(i.imm as i32 as i64);
                } else {
                    self.r32(rt);
                    self.f.op(I64_EXTEND_I32_S);
                }
                self.f.op(if i.h == H::h_sub { I64_SUB } else { I64_ADD }).set(self.l_x);
                self.f.get(self.l_x).get(self.l_x).op(I32_WRAP_I64).op(I64_EXTEND_I32_S).op(I64_NE);
                self.trap(i, gk);
                self.f.get(self.l_x);
                self.w64(if i.h == H::h_addi { rtw } else { rd });
            }
            H::h_dadd | H::h_dsub | H::h_daddi => {
                self.r64(rs);
                self.f.set(self.l_x);
                if i.h == H::h_daddi {
                    self.f.i64c(i.imm as i32 as i64);
                } else {
                    self.r64(rt);
                }
                self.f.set(self.l_y);
                let sub = i.h == H::h_dsub;
                self.f.get(self.l_x).get(self.l_y).op(if sub { I64_SUB } else { I64_ADD }).set(self.l_z);
                if sub {
                    self.f.get(self.l_x).get(self.l_y).op(I64_XOR);
                } else {
                    self.f.get(self.l_y).get(self.l_z).op(I64_XOR);
                }
                self.f.get(self.l_x).get(self.l_z).op(I64_XOR).op(I64_AND).i64c(0).op(I64_LT_S);
                self.trap(i, gk);
                self.f.get(self.l_z);
                self.w64(if i.h == H::h_daddi { rtw } else { rd });
            }
            H::h_j | H::h_jal | H::h_jr | H::h_jalr => unreachable!(),
            H::h_lb | H::h_lbu | H::h_lh | H::h_lhu | H::h_lw | H::h_lwu | H::h_ld | H::h_lq | H::h_lwc1 => self.load(i, gk),
            H::h_sb | H::h_sh | H::h_sw | H::h_sd | H::h_sq | H::h_swc1 => self.store(i, gk),
            H::h_cop1 if fpu_inline(i.op).is_some() => self.fpu_arith(i),
            H::h_cop2 => self.cop2(i),
            H::h_lqc2 | H::h_sqc2 => self.lsqc2(i, gk),
            H::h_cop1 => self.cop1_move(i),
            H::h_mmi => self.mmi(i),
            H::h_mfc0 => self.mfc0_plain(i),
            H::h_generic => {
                if is_bc1(i.op) {
                    unreachable!()
                }
                if mmi::is_sa_op(i.op) {
                    self.sa_op(i);
                } else if mmi::is_mtc0_plain(i.op) {
                    self.mtc0_plain(i);
                } else {
                    self.unaligned(i, gk);
                }
            }
            _ => unreachable!("handler {:?}", i.h),
        }
        self.off += c;
    }

    /// Trapping instruction: overflow condition (i32) on the stack.
    fn trap(&mut self, i: &Ins, gk: usize) {
        self.f.if_();
        self.store_target(i);
        self.ee();
        let ip = self.ins_ptr(gk);
        self.f.get(L_BUS).u32c(ip).u32c(exc::OV);
        self.now_off(0);
        self.f.call(self.im.exc).set(L_NOW);
        self.stub_hard();
        self.f.end();
    }

    /// Effective address into `l_a`; address error check for `mask`.
    fn addr(&mut self, i: &Ins, gk: usize, mask: u32, store: bool) {
        self.r32(i.rs);
        self.f.u32c(i.imm).op(I32_ADD).set(self.l_a);
        if mask != 0 {
            self.f.get(self.l_a).u32c(mask).op(I32_AND);
            self.f.if_();
            self.store_target(i);
            self.ee();
            let ip = self.ins_ptr(gk);
            self.f.get(L_BUS).u32c(ip).i32c(store as i32).get(self.l_a);
            self.now_off(0);
            self.f.call(self.im.aerr).set(L_NOW);
            self.stub_hard();
            self.f.end();
        }
    }

    /// Virtual-page table word of `l_a` (read or write table) into `l_p`, also pushed:
    /// non-zero = plain RAM / scratchpad page, `l_a + l_p` is the host address.
    fn tlb_test(&mut self, write: bool) {
        self.f.get(self.l_a).i32c(12).op(I32_SHR_U).i32c(2).op(I32_SHL);
        self.f.get(if write { self.l_wt } else { self.l_rt }).op(I32_ADD);
        self.f.mem(I32_LOAD, 0).tee(self.l_p);
    }
    /// `l_p = l_a + l_p` (host address after a successful `tlb_test`).
    fn tlb_host(&mut self) {
        self.f.get(self.l_p).get(self.l_a).op(I32_ADD).set(self.l_p);
    }
    /// After a slow-path access helper: if it reported a fault, raise the exception.
    fn fault_check(&mut self, i: &Ins, gk: usize) {
        self.ee();
        self.f.mem(I32_LOAD8_U, off::JIO_FAULT as u32);
        self.f.if_();
        self.store_target(i);
        self.ee();
        let ip = self.ins_ptr(gk);
        self.f.get(L_BUS).u32c(ip);
        self.now_off(0);
        self.f.call(self.im.fault).set(L_NOW);
        self.stub_hard();
        self.f.end();
    }

    fn load(&mut self, i: &Ins, gk: usize) {
        let rt = i.rt as usize & 31;
        let (mask, fast, slow, ext): (u32, u8, u32, &[u8]) = match i.h {
            H::h_lb => (0, I64_LOAD8_S, self.im.rd8, &[I32_EXTEND8_S, I64_EXTEND_I32_S]),
            H::h_lbu => (0, I64_LOAD8_U, self.im.rd8, &[I64_EXTEND_I32_U]),
            H::h_lh => (1, I64_LOAD16_S, self.im.rd16, &[I32_EXTEND16_S, I64_EXTEND_I32_S]),
            H::h_lhu => (1, I64_LOAD16_U, self.im.rd16, &[I64_EXTEND_I32_U]),
            H::h_lw => (3, I64_LOAD32_S, self.im.rd32, &[I64_EXTEND_I32_S]),
            H::h_lwu => (3, I64_LOAD32_U, self.im.rd32, &[I64_EXTEND_I32_U]),
            H::h_ld => (7, I64_LOAD, self.im.rd64, &[]),
            H::h_lwc1 => (3, I32_LOAD, self.im.rd32, &[]),
            _ => (0, I64_LOAD, self.im.rd128, &[]), // lq
        };
        self.addr(i, gk, mask, false);
        let lq = i.h == H::h_lq;
        if lq {
            self.f.get(self.l_a).i32c(-16).op(I32_AND).set(self.l_a);
        }
        let lwc1 = i.h == H::h_lwc1;
        let rty = if lwc1 { I32 } else { I64 };
        let hi_off = (off::GPR + 16 * rt + 8) as u32;
        self.tlb_test(false);
        self.f.if_t(rty);
        {
            self.tlb_host();
            if lq {
                self.ee();
                self.f.get(self.l_p).mem(I64_LOAD, 8).mem(I64_STORE, hi_off);
            }
            self.f.get(self.l_p).mem(fast, 0);
        }
        self.f.else_();
        {
            self.ee();
            self.f.get(L_BUS).get(self.l_a);
            self.now_off(0);
            if lq {
                self.f.u32c(rt as u32).call(slow);
                self.fault_check(i, gk);
                self.ee();
                self.f.mem(I64_LOAD, (off::GPR + 16 * rt) as u32);
            } else {
                self.f.call(slow);
                for &o in ext {
                    self.f.op(o);
                }
                self.fault_check(i, gk);
            }
            self.ee();
            self.f.mem(I32_LOAD8_U, off::IOP_SYNC as u32).get(self.l_pend).op(I32_OR).set(self.l_pend);
        }
        self.f.end();
        if lwc1 {
            self.f.set(self.l_t);
            self.ee();
            self.f.get(self.l_t).mem(I32_STORE, (off::FPR + 4 * rt) as u32);
        } else {
            self.w64(rt);
        }
    }

    /// Push the store value of `i`.
    fn store_value(&mut self, i: &Ins) {
        let rt = i.rt;
        match i.h {
            H::h_sb | H::h_sh | H::h_sw => self.r32(rt),
            H::h_swc1 => {
                self.ee();
                self.f.mem(I32_LOAD, (off::FPR + 4 * (rt as usize & 31)) as u32);
            }
            _ => self.r64(rt),
        }
    }

    /// After a store to host address `l_p`: end the block if it hit a RAM page holding
    /// decoded code (the flag array covers every `host - RAM base` page; only RAM pages are
    /// ever flagged).
    fn code_check(&mut self, i: &Ins) {
        self.f.get(self.l_p).u32c(self.a.ram).op(I32_SUB).i32c(12).op(I32_SHR_U).mem(I32_LOAD8_U, self.a.flags);
        self.f.if_();
        self.ee();
        self.f.get(L_BUS).get(self.l_p).u32c(self.a.ram).op(I32_SUB).call(self.im.code);
        self.stop_after(i, cost(i));
        self.f.end();
    }

    fn store(&mut self, i: &Ins, gk: usize) {
        let rt = i.rt as usize & 31;
        let (mask, op_, slow) = match i.h {
            H::h_sb => (0, I32_STORE8, self.im.wr8),
            H::h_sh => (1, I32_STORE16, self.im.wr16),
            H::h_sw => (3, I32_STORE, self.im.wr32),
            H::h_swc1 => (3, I32_STORE, self.im.wr32),
            H::h_sd => (7, I64_STORE, self.im.wr64),
            _ => (0, I64_STORE, self.im.wr128), // sq
        };
        self.addr(i, gk, mask, true);
        let sq = i.h == H::h_sq;
        if sq {
            self.f.get(self.l_a).i32c(-16).op(I32_AND).set(self.l_a);
        }
        let hi_off = (off::GPR + 16 * rt + 8) as u32;
        let push_hi = |e: &mut Self| {
            if rt == 0 {
                e.f.i64c(0);
            } else {
                e.ee();
                e.f.mem(I64_LOAD, hi_off);
            }
        };
        self.tlb_test(true);
        self.f.if_();
        {
            self.tlb_host();
            self.probe_check(i);
            self.f.get(self.l_p);
            self.store_value(i);
            self.f.mem(op_, 0);
            if sq {
                self.f.get(self.l_p);
                push_hi(self);
                self.f.mem(I64_STORE, 8);
            }
            self.code_check(i);
        }
        self.f.else_();
        {
            self.ee();
            self.f.get(L_BUS).get(self.l_a);
            self.store_value(i);
            if sq {
                push_hi(self);
            }
            self.now_off(0);
            self.f.call(slow).tee(self.l_t);
            self.f.i32c(8).op(I32_AND);
            self.f.if_();
            {
                self.store_target(i);
                self.ee();
                let ip = self.ins_ptr(gk);
                self.f.get(L_BUS).u32c(ip);
                self.now_off(0);
                self.f.call(self.im.fault).set(L_NOW);
                self.stub_hard();
            }
            self.f.end();
            self.f.get(self.l_t).i32c(1).op(I32_AND);
            self.f.if_();
            self.stop_after(i, cost(i));
            self.f.end();
            self.f.get(self.l_t).get(self.l_pend).op(I32_OR).set(self.l_pend);
        }
        self.f.end();
    }

    /// While a polling-loop probe runs (`Bus::code.probe`), a store that changes RAM or
    /// scratchpad marks the probe dirty (as `mem::wr*` / `Bus::probe_store` do). Host
    /// address in `l_p`.
    fn probe_check(&mut self, i: &Ins) {
        let rt = i.rt as usize & 31;
        self.f.get(L_BUS).mem(I32_LOAD8_U, off::BUS_PROBE as u32);
        self.f.if_();
        let p = self.l_p;
        self.f.get(p);
        match i.h {
            H::h_sb => {
                self.f.mem(I32_LOAD8_U, 0);
                self.store_value(i);
                self.f.u32c(0xFF).op(I32_AND).op(I32_NE);
            }
            H::h_sh => {
                self.f.mem(I32_LOAD16_U, 0);
                self.store_value(i);
                self.f.u32c(0xFFFF).op(I32_AND).op(I32_NE);
            }
            H::h_sw | H::h_swc1 => {
                self.f.mem(I32_LOAD, 0);
                self.store_value(i);
                self.f.op(I32_NE);
            }
            H::h_sd => {
                self.f.mem(I64_LOAD, 0);
                self.store_value(i);
                self.f.op(I64_NE);
            }
            _ => {
                // sq: both halves
                self.f.mem(I64_LOAD, 0);
                self.store_value(i);
                self.f.op(I64_NE);
                self.f.get(p);
                self.f.mem(I64_LOAD, 8);
                if rt == 0 {
                    self.f.i64c(0);
                } else {
                    self.ee();
                    self.f.mem(I64_LOAD, (off::GPR + 16 * rt + 8) as u32);
                }
                self.f.op(I64_NE).op(I32_OR);
            }
        }
        self.f.if_();
        self.f.get(L_BUS).i32c(1).mem(I32_STORE8, off::BUS_PROBE_DIRTY as u32);
        self.f.end();
        self.f.end();
    }

    /// Push 1 when no polling-loop probe is running (`Bus::code.probe` clear).
    fn probe_off(&mut self) {
        self.f.get(L_BUS).mem(I32_LOAD8_U, off::BUS_PROBE as u32).op(I32_EQZ);
    }

    /// Push `fpu::cv` of FPR `r` (PS2 single -> host f32: no Inf/NaN, no denormals).
    fn fpu_cv(&mut self, r: usize) {
        let o = (off::FPR + 4 * r) as u32;
        self.ee();
        self.f.mem(I32_LOAD, o).tee(self.l_u).u32c(0x8000_0000).op(I32_AND).u32c(0x7F7F_FFFF).op(I32_OR);
        self.f.get(self.l_u).u32c(0x8000_0000).op(I32_AND);
        self.f.get(self.l_u);
        self.f.get(self.l_u).i32c(23).op(I32_SHR_U).u32c(0xFF).op(I32_AND).op(I32_EQZ).op(SELECT);
        self.f.get(self.l_u).i32c(23).op(I32_SHR_U).u32c(0xFF).op(I32_AND).u32c(0xFF).op(I32_EQ).op(SELECT);
        self.f.op(F32_REINTERPRET_I32);
    }
    fn fcr31_or(&mut self, bits: u32) {
        self.ee();
        self.ee();
        self.f.mem(I32_LOAD, off::FCR31 as u32).u32c(bits).op(I32_OR).mem(I32_STORE, off::FCR31 as u32);
    }

    /// Inline COP1 arithmetic (see `fpu_inline`), bit-exact with `fpu::execute`.
    fn fpu_arith(&mut self, i: &Ins) {
        const O: u32 = 1 << 15;
        const U: u32 = 1 << 14;
        const SO: u32 = 1 << 4;
        const SU: u32 = 1 << 3;
        let ft = (i.op >> 16) as usize & 31;
        let fs = (i.op >> 11) as usize & 31;
        let fd = (i.op >> 6) as usize & 31;
        let fpr = |r: usize| (off::FPR + 4 * r) as u32;
        let clear_ou = |e: &mut Self| {
            e.ee();
            e.ee();
            e.f.mem(I32_LOAD, off::FCR31 as u32).u32c(!(O | U)).op(I32_AND).mem(I32_STORE, off::FCR31 as u32);
        };
        let fmt = (i.op >> 21) & 31;
        if fmt == 0x14 {
            // CVT.S.W: accurate: exact in f64, truncated to f32 precision (round toward zero);
            // fast: rounded to nearest.
            self.ee();
            self.ee();
            if self.a.float_accurate {
                self.f.mem(I32_LOAD, fpr(fs)).op(F64_CONVERT_I32_S).op(I64_REINTERPRET_F64);
                self.f.i64c(super::vfloat::RZ64).op(I64_AND).op(F64_REINTERPRET_I64);
                self.f.op(F32_DEMOTE_F64).op(I32_REINTERPRET_F32);
            } else {
                self.f.mem(I32_LOAD, fpr(fs)).op(F32_CONVERT_I32_S).op(I32_REINTERPRET_F32);
            }
            self.f.mem(I32_STORE, fpr(fd));
            return;
        }
        match i.op & 0x3F {
            0x05 | 0x07 => {
                clear_ou(self);
                self.ee();
                self.ee();
                self.f.mem(I32_LOAD, fpr(fs));
                if i.op & 0x3F == 0x05 {
                    self.f.u32c(0x7FFF_FFFF).op(I32_AND);
                } else {
                    self.f.u32c(0x8000_0000).op(I32_XOR);
                }
                self.f.mem(I32_STORE, fpr(fd));
            }
            0x06 => {
                self.ee();
                self.ee();
                self.f.mem(I32_LOAD, fpr(fs)).mem(I32_STORE, fpr(fd));
            }
            f if !self.a.float_accurate => {
                // Fast float mode (`fpu::mk_fast`): f32 arithmetic rounded to nearest.
                clear_ou(self);
                let (la, lb) = (self.l_a, self.l_p);
                self.fpu_cv(fs);
                if f == 2 {
                    self.f.op(I32_REINTERPRET_F32).tee(la).op(F32_REINTERPRET_I32);
                }
                self.fpu_cv(ft);
                if f == 2 {
                    self.f.op(I32_REINTERPRET_F32).tee(lb).op(F32_REINTERPRET_I32);
                }
                self.f.op(match f {
                    0 => F32_ADD,
                    1 => F32_SUB,
                    _ => F32_MUL,
                });
                self.f.op(I32_REINTERPRET_F32).tee(self.l_u);
                // overflow -> +-MAX (O, SO); zero / denormal -> +-0, U / SU if the exact
                // result is not zero (a denormal sum; a product of two non-zero operands)
                self.f.i32c(23).op(I32_SHR_U).u32c(0xFF).op(I32_AND).tee(self.l_w);
                self.f.u32c(0xFF).op(I32_EQ);
                self.f.if_();
                self.fcr31_or(O | SO);
                self.f.get(self.l_u).u32c(0x8000_0000).op(I32_AND).u32c(0x7F7F_FFFF).op(I32_OR).set(self.l_u);
                self.f.else_();
                self.f.get(self.l_w).op(I32_EQZ);
                self.f.if_();
                if f == 2 {
                    // cv operands are zero or normal: both non-zero <=> (x << 1) != 0
                    self.f.get(la).i32c(1).op(I32_SHL).op(I32_EQZ);
                    self.f.get(lb).i32c(1).op(I32_SHL).op(I32_EQZ);
                    self.f.op(I32_OR).op(I32_EQZ);
                } else {
                    self.f.get(self.l_u).u32c(0x007F_FFFF).op(I32_AND);
                }
                self.f.if_();
                self.fcr31_or(U | SU);
                self.f.end();
                self.f.get(self.l_u).u32c(0x8000_0000).op(I32_AND).set(self.l_u);
                self.f.end();
                self.f.end();
                self.ee();
                self.f.get(self.l_u).mem(I32_STORE, fpr(fd));
            }
            f => {
                clear_ou(self);
                // a -> l_a, b -> l_p (cv bits)
                let (la, lb, d) = (self.l_a, self.l_p, self.l_t);
                self.fpu_cv(fs);
                self.f.op(I32_REINTERPRET_F32).set(la);
                self.fpu_cv(ft);
                self.f.op(I32_REINTERPRET_F32).set(lb);
                if f != 2 {
                    // float::align: the operand with the smaller exponent keeps one guard bit.
                    let exp = |e: &mut Self, x: u32| {
                        e.f.get(x).i32c(23).op(I32_SHR_U).u32c(0xFF).op(I32_AND);
                    };
                    exp(self, la);
                    exp(self, lb);
                    self.f.op(I32_SUB).set(d);
                    // x &= d < 25 ? -1 << (d - 1) : SIGN, only for d >= 2 (d = 1 keeps every
                    // bit). Branches: a branch-free version is slower on dependent FPU chains.
                    let cut = |e: &mut Self, x: u32| {
                        e.f.get(x).i32c(-1).get(d).i32c(1).op(I32_SUB).op(I32_SHL).op(I32_AND);
                        e.f.get(x).u32c(0x8000_0000).op(I32_AND);
                        e.f.get(d).i32c(25).op(I32_LT_S).op(SELECT).set(x);
                    };
                    self.f.get(d).i32c(1).op(I32_GT_S);
                    self.f.if_();
                    cut(self, lb);
                    self.f.else_();
                    self.f.get(d).i32c(-1).op(I32_LT_S);
                    self.f.if_();
                    self.f.i32c(0).get(d).op(I32_SUB).set(d);
                    cut(self, la);
                    self.f.end();
                    self.f.end();
                }
                // exact in f64
                self.f.get(la).op(F32_REINTERPRET_I32).op(F64_PROMOTE_F32);
                self.f.get(lb).op(F32_REINTERPRET_I32).op(F64_PROMOTE_F32);
                self.f.op(match f {
                    0 => F64_ADD,
                    1 => F64_SUB,
                    _ => F64_MUL,
                });
                // fpu::mk: truncate to f32 precision; 0 < |r| < 2^-126 -> +-0 (U, SU);
                // |r| >= 2^128 -> +-MAX (O, SO).
                let r = self.l_x;
                self.f.op(I64_REINTERPRET_F64).i64c(super::vfloat::RZ64).op(I64_AND).set(r);
                self.f.get(r).i64c(i64::MAX).op(I64_AND).i64c(1).op(I64_SUB);
                self.f.i64c(0x3810_0000_0000_0000 - 1).op(I64_LT_U);
                self.f.if_();
                self.fcr31_or(U | SU);
                self.f.get(r).i64c(32).op(I64_SHR_U).op(I32_WRAP_I64).u32c(0x8000_0000).op(I32_AND).set(self.l_u);
                self.f.else_();
                self.f.get(r).op(F64_REINTERPRET_I64).op(F32_DEMOTE_F64).op(I32_REINTERPRET_F32).tee(self.l_u);
                self.f.i32c(23).op(I32_SHR_U).u32c(0xFF).op(I32_AND).u32c(0xFF).op(I32_EQ);
                self.f.if_();
                self.fcr31_or(O | SO);
                self.f.get(self.l_u).u32c(0x8000_0000).op(I32_AND).u32c(0x7F7F_FFFF).op(I32_OR).set(self.l_u);
                self.f.end();
                self.f.end();
                self.ee();
                self.f.get(self.l_u).mem(I32_STORE, fpr(fd));
            }
        }
    }

    /// MFC1 / CFC1 / MTC1 / CTC1.
    fn cop1_move(&mut self, i: &Ins) {
        let rt = i.rt as usize & 31;
        let fs = i.rd as usize & 31;
        match (i.op >> 21) & 31 {
            0x00 => {
                if rt != 0 {
                    self.ee();
                    self.f.mem(I64_LOAD32_S, (off::FPR + 4 * fs) as u32);
                    self.w64(rt);
                }
            }
            0x02 => {
                if rt != 0 {
                    match fs {
                        0 => {
                            self.f.i64c(0x2E00);
                        }
                        31 => {
                            self.ee();
                            self.f.mem(I64_LOAD32_S, off::FCR31 as u32);
                        }
                        _ => {
                            self.f.i64c(0);
                        }
                    }
                    self.w64(rt);
                }
            }
            0x04 => {
                self.ee();
                self.r32(i.rt);
                self.f.mem(I32_STORE, (off::FPR + 4 * fs) as u32);
            }
            _ => {
                if fs == 31 {
                    self.ee();
                    self.r32(i.rt);
                    self.f.u32c(0x0183_FFFF).op(I32_AND).mem(I32_STORE, off::FCR31 as u32);
                }
            }
        }
    }

    /// LWL / LWR / LDL / LDR / SWL / SWR / SDL / SDR: RAM inline, anything else through the
    /// generic handler.
    fn unaligned(&mut self, i: &Ins, gk: usize) {
        let o = i.op >> 26;
        let rt = i.rt as usize & 31;
        let dbl = matches!(o, 0x1A | 0x1B | 0x2C | 0x2D);
        let store = matches!(o, 0x2A | 0x2C | 0x2D | 0x2E);
        self.r32(i.rs);
        self.f.u32c(i.imm).op(I32_ADD).set(self.l_a);
        // shift = (a & 3|7) * 8
        self.f.get(self.l_a).i32c(if dbl { 7 } else { 3 }).op(I32_AND).i32c(3).op(I32_SHL).set(self.l_t);
        // aligned address (`l_w`), its table word
        self.f.get(self.l_a).i32c(if dbl { -8 } else { -4 }).op(I32_AND).tee(self.l_w);
        self.f.i32c(12).op(I32_SHR_U).i32c(2).op(I32_SHL);
        self.f.get(if store { self.l_wt } else { self.l_rt }).op(I32_ADD);
        self.f.mem(I32_LOAD, 0).tee(self.l_p);
        self.f.i32c(0).op(I32_NE);
        if store {
            self.probe_off();
            self.f.op(I32_AND);
        }
        self.f.if_();
        {
            self.f.get(self.l_p).get(self.l_w).op(I32_ADD).set(self.l_p);
            let (t, p) = (self.l_t, self.l_p);
            match o {
                0x22 => {
                    // LWL: (rt & (0x00FFFFFF >> s)) | (w << (24 - s))
                    if rt != 0 {
                        self.r32(i.rt);
                        self.f.u32c(0x00FF_FFFF).get(t).op(I32_SHR_U).op(I32_AND);
                        self.f.get(p).mem(I32_LOAD, 0).i32c(24).get(t).op(I32_SUB).op(I32_SHL);
                        self.f.op(I32_OR);
                        self.w32(rt);
                    }
                }
                0x26 => {
                    // LWR: s == 0 ? sext(w) : (rt & ~0xFFFFFFFF) | ((rt32 & (0xFFFFFF00 << (24 - s))) | (w >> s))
                    if rt != 0 {
                        self.f.get(p).mem(I64_LOAD32_S, 0);
                        self.r64(i.rt);
                        self.f.i64c(0xFFFF_FFFF_0000_0000u64 as i64).op(I64_AND);
                        self.r32(i.rt);
                        self.f.u32c(0xFFFF_FF00).i32c(24).get(t).op(I32_SUB).op(I32_SHL).op(I32_AND);
                        self.f.get(p).mem(I32_LOAD, 0).get(t).op(I32_SHR_U).op(I32_OR);
                        self.f.op(I64_EXTEND_I32_U).op(I64_OR);
                        self.f.get(t).op(I32_EQZ).op(SELECT);
                        self.w64(rt);
                    }
                }
                0x1A => {
                    // LDL: (rt & (0x00FF..FF >> s)) | (d << (56 - s))
                    if rt != 0 {
                        self.r64(i.rt);
                        self.f.i64c(0x00FF_FFFF_FFFF_FFFF).get(t).op(I64_EXTEND_I32_U).op(I64_SHR_U).op(I64_AND);
                        self.f.get(p).mem(I64_LOAD, 0).i64c(56).get(t).op(I64_EXTEND_I32_U).op(I64_SUB).op(I64_SHL);
                        self.f.op(I64_OR);
                        self.w64(rt);
                    }
                }
                0x1B => {
                    // LDR: (rt & (s == 0 ? 0 : MAX << (64 - s))) | (d >> s)
                    if rt != 0 {
                        self.r64(i.rt);
                        self.f.i64c(-1).i64c(64).get(t).op(I64_EXTEND_I32_U).op(I64_SUB).op(I64_SHL);
                        self.f.i64c(0).get(t).op(SELECT).op(I64_AND);
                        self.f.get(p).mem(I64_LOAD, 0).get(t).op(I64_EXTEND_I32_U).op(I64_SHR_U);
                        self.f.op(I64_OR);
                        self.w64(rt);
                    }
                }
                0x2A => {
                    // SWL: (rt32 >> (24 - s)) | (m & (0xFFFFFF00 << s))
                    self.f.get(p);
                    self.r32(i.rt);
                    self.f.i32c(24).get(t).op(I32_SUB).op(I32_SHR_U);
                    self.f.get(p).mem(I32_LOAD, 0).u32c(0xFFFF_FF00).get(t).op(I32_SHL).op(I32_AND);
                    self.f.op(I32_OR).mem(I32_STORE, 0);
                }
                0x2E => {
                    // SWR: (rt32 << s) | (m & (0x00FFFFFF >> (24 - s)))
                    self.f.get(p);
                    self.r32(i.rt);
                    self.f.get(t).op(I32_SHL);
                    self.f.get(p).mem(I32_LOAD, 0).u32c(0x00FF_FFFF).i32c(24).get(t).op(I32_SUB).op(I32_SHR_U).op(I32_AND);
                    self.f.op(I32_OR).mem(I32_STORE, 0);
                }
                0x2C => {
                    // SDL: (rt >> (56 - s)) | (m & (s == 56 ? 0 : MAX << (s + 8)))
                    self.f.get(p);
                    self.r64(i.rt);
                    self.f.i64c(56).get(t).op(I64_EXTEND_I32_U).op(I64_SUB).op(I64_SHR_U);
                    self.f.get(p).mem(I64_LOAD, 0);
                    self.f.i64c(-1).get(t).i32c(8).op(I32_ADD).op(I64_EXTEND_I32_U).op(I64_SHL);
                    self.f.i64c(0).get(t).i32c(56).op(I32_NE).op(SELECT);
                    self.f.op(I64_AND).op(I64_OR).mem(I64_STORE, 0);
                }
                _ => {
                    // SDR: (rt << s) | (m & (s == 0 ? 0 : MAX >> (64 - s)))
                    self.f.get(p);
                    self.r64(i.rt);
                    self.f.get(t).op(I64_EXTEND_I32_U).op(I64_SHL);
                    self.f.get(p).mem(I64_LOAD, 0);
                    self.f.i64c(-1).i64c(64).get(t).op(I64_EXTEND_I32_U).op(I64_SUB).op(I64_SHR_U);
                    self.f.i64c(0).get(t).op(SELECT);
                    self.f.op(I64_AND).op(I64_OR).mem(I64_STORE, 0);
                }
            }
            if store {
                self.code_check(i);
            }
        }
        self.f.else_();
        {
            // Not RAM (or a probe watching stores): the generic handler.
            let all: Vec<usize> = (1..34).collect();
            self.call_handler(i, gk, &all, &all);
        }
        self.f.end();
    }

    /// Run `i` through its interpreter handler (`ps2jit_call`): registers in `flush` are
    /// written back before, those in `reload` re-read after; stops like the handler did.
    fn call_handler(&mut self, i: &Ins, gk: usize, flush: &[usize], reload: &[usize]) {
        {
            self.flush(flush);
            self.store_target(i);
            self.ee();
            let ip = self.ins_ptr(gk);
            self.f.get(L_BUS).u32c(ip);
            self.now_off(0);
            self.f.call(self.im.call).set(self.l_x);
            self.reload(reload);
            self.ee();
            self.f.mem(I32_LOAD, off::JIO_ST as u32).tee(self.l_t);
            self.f.i32c(1).op(I32_AND);
            self.f.if_();
            {
                let save = self.off;
                self.f.get(self.l_x).set(L_NOW);
                self.off = 0;
                self.f.get(self.l_t).i32c(4).op(I32_AND);
                self.f.if_();
                self.stub_hard();
                self.f.end();
                self.stop_after(i, 0);
                self.off = save;
            }
            self.f.end();
            self.f.get(self.l_t).get(self.l_pend).op(I32_OR).set(self.l_pend);
            // Keep `now + off + cost` correct on both paths.
            self.f.get(self.l_x).i64c((self.off + cost(i)) as i64).op(I64_SUB).set(L_NOW);
        }
    }
}

/// Coverage tooling (`crate::coverage`): how the translator handles an instruction.
pub(crate) fn coverage_kind(i: &Ins) -> &'static str {
    match kind(i) {
        Kind::Inline => "inline",
        Kind::Fpu => "helper:fpu",
        Kind::Mmi => "helper:mmi",
        Kind::Call => "helper:generic-call",
    }
}

/// Coverage tooling: can a block containing `i` be translated at all?
pub(crate) fn coverage_translatable(i: &Ins) -> bool {
    translatable(std::slice::from_ref(i))
}
