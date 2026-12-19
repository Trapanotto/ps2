//! Predecoded basic blocks for the EE (see the run-loop contract at the top of `system.rs`).
//!
//! A block is a straight-line run of instructions starting at a virtual PC. It ends after
//! the delay slot of the first branch/jump, after SYSCALL/BREAK/any COP0 instruction, at a
//! 4 KiB page boundary or after `Ee::block_max` instructions (a branch may take its delay
//! slot one past that). Blocks never start in a delay slot (`run` falls back to `step` while
//! `branch_pending` is set) and never span pages; a branch whose delay slot would be in the
//! next page or is itself a branch/terminator ends the block *before* the branch (`step`
//! executes it).
//!
//! Each instruction is stored as a handler index (`H`, dispatched by one `match`) plus
//! pre-extracted operands; instructions without a specialised handler (COP0/1/2, MMI,
//! unaligned and r0-destination loads, traps, ...) run through the reference interpreter
//! (`h_generic`) with the exact `step` state set up around them. Handlers
//! take the current cycle counter `now` (the value `sched.now()` would have *before* the
//! instruction under `step`) and return it advanced by the instruction's cost, so the clock is
//! exact at every instruction boundary. Before any access that leaves plain memory the
//! handler stores `now` into the scheduler, so device registers see the exact cycle. COP0
//! Count is brought up to date before every instruction that falls back to the generic
//! interpreter (MFC0 Count, MTC0 Compare, ...) and at the end of the block.
//!
//! Exactness w.r.t. `step`: `run` checks interrupts before each block exactly like `step`
//! does before each instruction. Inside a block nothing can raise an interrupt line or move
//! the next event: device writes, COP0 instructions, stores into decoded code and CTC2 /
//! VCALLMS end the block right after the instruction ("soft exit"), and the block stops at
//! the first instruction boundary where the clock reaches the next scheduler event or the
//! cycle at which Count reaches Compare (`limit`). Exceptions, not-taken likely branches and
//! generic instructions that redirect control flow (ERET, HLE syscalls) leave the CPU in the
//! exact post-instruction state and end the block ("hard exit"). Hence, with the IOP not
//! running, block execution is cycle- and state-identical to stepping (the HLE demo state
//! hash must not change); the only timing difference in BIOS mode is the batched IOP.
//!
//! Invalidation: blocks are keyed by virtual PC in a direct-mapped table and validated on
//! entry against the generation of the physical page they were decoded from
//! (`CodePages`). Any write into a page holding decoded code bumps the generation (CPU
//! stores, DMA into RAM incl. SIF0 and fromSPR, ELF loading via `invalidate_all`). A block
//! whose page changed is first re-checked word by word against memory (cheap when code and
//! data share a page) and only re-decoded if an instruction really changed. BIOS ROM blocks
//! never change.

use super::cop0::{exc, CAUSE, COMPARE, COUNT, ST_EIE, ST_ERL, ST_EXL, ST_IE, ST_IM7, STATUS};
use super::{mem, Ee};
use crate::bus::{Bus, BIOS_BASE, RAM_SIZE};

/// Page size of the decoded-code tracking (4 KiB).
pub const PAGE_SHIFT: u32 = 12;
pub(crate) const NPAGES: usize = RAM_SIZE >> PAGE_SHIFT;
/// Size of the code-flag array: indexable by any 32-bit host offset >> 12 (JIT-compiled
/// stores index it with `host address - RAM base`, which is outside RAM for the scratchpad;
/// those flags are never set).
pub(crate) const FLAG_PAGES: usize = 1 << 20;

/// Default maximum block length (instructions, excluding a trailing delay slot).
pub const DEFAULT_BLOCK_MAX: usize = 64;
/// Block map slots (direct-mapped by pc): 512K, so that hot blocks of a big game (several MiB of
/// code) rarely share a slot - a shared slot also makes the JIT entry table (same index) thrash.
const MAP_BITS: u32 = 19;
pub(crate) const MAP_MASK: usize = (1 << MAP_BITS) - 1;
/// Decoded-instruction arena capacity; when full it is compacted (`compact_blocks`), or the whole
/// cache is flushed if the live blocks still fill most of it. Large enough for the
/// per-frame working set of big games (GTA III decodes ~130K instructions every frame or two;
/// a smaller arena flushes the block cache and all JIT code over and over).
pub(crate) const ARENA_CAP: usize = 1 << 19;
/// Idle detection compares at most this many registers written by the loop body.
const MAX_WREGS: usize = 8;
/// Upper bound for one idle fast-forward (keeps `run`'s u32 cycle result in range).
const MAX_SKIP: u64 = 1 << 28;
const INVALID_PC: u32 = 1;

// ---- decoded-code page tracking -----------------------------------------------------------

/// Per-4-KiB-page tracking of decoded code in EE RAM. `flags[p] != 0` means blocks were
/// decoded from page `p` since its generation last changed; any write to such a page bumps
/// `gen[p]`, which invalidates (lazily, on block entry) every block decoded from it.
pub struct CodePages {
    flags: Box<[u8]>,
    gen: Box<[u32; NPAGES]>,
    /// A polling-loop probe is running (`Ee::run`): stores must report value changes.
    pub probe: bool,
    /// Since the probe started: a store changed memory, a device register was written or
    /// read with side effects, VU0 state was used or Count was read.
    pub probe_dirty: bool,
    /// Since the probe started, DMA or a bulk load wrote EE RAM (an external change: the
    /// probe restarts without counting a failure).
    pub probe_ext: bool,
}

impl Default for CodePages {
    fn default() -> Self {
        Self::new()
    }
}

impl CodePages {
    pub fn new() -> Self {
        Self { flags: vec![0; FLAG_PAGES].into_boxed_slice(), gen: Box::new([0; NPAGES]), probe: false, probe_dirty: false, probe_ext: false }
    }

    /// A store hit physical RAM address `p` (< RAM_SIZE). Returns true if the page held
    /// decoded code (now invalidated).
    #[inline(always)]
    pub fn note_write(&mut self, p: u32) -> bool {
        let pg = (p >> PAGE_SHIFT) as usize & (NPAGES - 1);
        if self.flags[pg] != 0 {
            self.invalidate_page(pg);
            true
        } else {
            false
        }
    }

    #[cold]
    #[inline(never)]
    fn invalidate_page(&mut self, pg: usize) {
        self.flags[pg] = 0;
        self.gen[pg] = self.gen[pg].wrapping_add(1);
    }

    /// A write of `len` bytes starting at RAM address `p` (wrapping at the end of RAM, as
    /// DMA does).
    pub fn note_write_range(&mut self, p: u32, len: usize) {
        self.probe_ext |= self.probe;
        if len == 0 {
            return;
        }
        let first = (p as usize & (RAM_SIZE - 1)) >> PAGE_SHIFT;
        let n = ((p as usize & ((1 << PAGE_SHIFT) - 1)) + len - 1) / (1 << PAGE_SHIFT) + 1;
        for k in 0..n.min(NPAGES) {
            let pg = (first + k) & (NPAGES - 1);
            if self.flags[pg] != 0 {
                self.invalidate_page(pg);
            }
        }
    }

    /// Invalidate every page (ELF loading, cache flushes).
    pub fn invalidate_all(&mut self) {
        for pg in 0..NPAGES {
            if self.flags[pg] != 0 {
                self.invalidate_page(pg);
            }
        }
    }

    /// Mark the page holding `p` as containing decoded code; returns its generation.
    #[inline]
    pub(crate) fn mark(&mut self, p: u32) -> u32 {
        let pg = (p >> PAGE_SHIFT) as usize & (NPAGES - 1);
        self.flags[pg] = 1;
        self.gen[pg]
    }

    /// Base addresses of the flag / generation arrays (read by JIT-compiled code).
    pub(crate) fn flags_ptr(&self) -> *const u8 {
        self.flags.as_ptr()
    }
    pub(crate) fn gen_ptr(&self) -> *const u32 {
        self.gen.as_ptr()
    }

    #[inline(always)]
    pub(crate) fn gen(&self, p: u32) -> u32 {
        self.gen[(p >> PAGE_SHIFT) as usize & (NPAGES - 1)]
    }

    #[inline(always)]
    pub fn has_code(&self, p: u32) -> bool {
        self.flags[(p >> PAGE_SHIFT) as usize & (NPAGES - 1)] != 0
    }
}

// ---- block cache --------------------------------------------------------------------------

// Handlers (`H`, see `dispatch`) execute one decoded instruction. `now` is the cycle counter
// before the instruction; the result is the counter after it.

pub(crate) const F_DELAY: u8 = 1; // instruction sits in a delay slot
pub(crate) const F_BRANCH: u8 = 2; // branch/jump: the next instruction in the block is its delay slot
pub(crate) const F_EXIT: u8 = 4; // generic: end the block after it
pub(crate) const F_MEM: u8 = 8; // generic memory access (address = rs + simm)
pub(crate) const F_STORE: u8 = 16; // generic store

#[derive(Clone, Copy)]
pub(crate) struct Ins {
    pub(crate) h: H,
    pub(crate) op: u32,
    pub(crate) pc: u32,
    /// Immediate: sign- or zero-extended per opcode, LUI value, or branch/jump target.
    pub(crate) imm: u32,
    pub(crate) rs: u8,
    pub(crate) rt: u8,
    pub(crate) rd: u8,
    pub(crate) sa: u8,
    pub(crate) flags: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub(crate) pc: u32,
    pub(crate) gen: u32,
    pub(crate) start: u32,
    pub(crate) len: u16,
    /// Length of the prefix through the first branch's delay slot (idle-loop candidate).
    pub(crate) plen: u16,
    /// Loop body candidate for idle detection (the prefix): only ALU ops, loads, branches.
    pub(crate) pure_: bool,
    /// GPRs written by the block (only meaningful when `pure_`).
    wmask: u32,
    /// Consecutive iterations of a pure self-loop that changed a register (counting loops):
    /// after `IDLE_GIVE_UP` the idle check is skipped for this block.
    pub(crate) fails: u8,
    /// Counting delay loop pattern of the prefix (`c == 0`: none).
    pub(crate) cnt: CountLoop,
    /// Count polling wait pattern of the prefix (`x == 0`: none).
    pub(crate) cw: CountWait,
    /// Failed polling-loop probes with this block as the loop head.
    pub(crate) pfails: u8,
}

const EMPTY: Entry = Entry { pc: INVALID_PC, gen: 0, start: 0, len: 0, plen: 0, pure_: false, wmask: 0, fails: 0, cnt: CountLoop { c: 0, cond: 0, t: 0, pre: 0, d: 0 }, cw: CountWait { x: 0, y: 0, z: 0, s: 0, b: 0 }, pfails: 0 };
pub(crate) const IDLE_GIVE_UP: u8 = 8;

/// Counting delay loop (see `count_loop`): the block's prefix is a self-loop whose only
/// effect is `addiu c, c, d` and whose branch tests `c` (`bne c, t` / `bne t, c` with
/// d = +-1, or `bgtz` / `bgez` / `bltz` / `blez c`).
#[derive(Clone, Copy, Default)]
pub(crate) struct CountLoop {
    /// Counter register (0 = not a counting loop).
    pub(crate) c: u8,
    /// 1 bne, 2 bgtz, 3 bgez, 4 bltz, 5 blez.
    cond: u8,
    /// Comparison register for `bne`.
    t: u8,
    /// 1 if the increment precedes the branch, 0 if it sits in the delay slot.
    pre: u8,
    d: i16,
}

fn count_pattern(ins: &[Ins], pc: u32) -> CountLoop {
    let none = CountLoop::default();
    let n = ins.len();
    if n < 2 || ins[n - 2].flags & F_BRANCH == 0 || ins[n - 2].imm != pc {
        return none;
    }
    let br = &ins[n - 2];
    let mut inc: Option<(usize, u8, i16)> = None;
    for (k, i) in ins.iter().enumerate() {
        if k == n - 2 {
            continue;
        }
        match i.h {
            H::h_nop1 => {}
            H::h_addiu if i.rs == i.rt && inc.is_none() => inc = Some((k, i.rt, i.imm as i32 as i16)),
            _ => return none,
        }
    }
    let Some((k, c, d)) = inc else { return none };
    if d == 0 {
        return none;
    }
    let pre = (k < n - 2) as u8;
    let (cond, t) = match br.h {
        H::h_bne if br.rs == c && br.rt != c => (1, br.rt),
        H::h_bne if br.rt == c && br.rs != c => (1, br.rs),
        H::h_bgtz if br.rs == c => (2, 0),
        H::h_bgez if br.rs == c => (3, 0),
        H::h_bltz if br.rs == c => (4, 0),
        H::h_blez if br.rs == c => (5, 0),
        _ => return none,
    };
    if cond == 1 && d.unsigned_abs() != 1 {
        return none;
    }
    CountLoop { c, cond, t, pre, d }
}


/// Count polling wait (`mfc0 x, Count; subu y, x, s; sltu z, y, b; nop...; bne z, zero,
/// head; nop`): loops while `Count - s < b`; see `Ee::run`.
#[derive(Clone, Copy, Default)]
pub(crate) struct CountWait {
    pub(crate) x: u8,
    y: u8,
    z: u8,
    s: u8,
    b: u8,
}

fn count_wait_pattern(ins: &[Ins], pc: u32) -> CountWait {
    let none = CountWait::default();
    let n = ins.len();
    if n < 5 || ins[n - 2].flags & F_BRANCH == 0 || ins[n - 2].imm != pc {
        return none;
    }
    let (m, su, sl, br) = (&ins[0], &ins[1], &ins[2], &ins[n - 2]);
    if m.h != H::h_mfc0 || m.rd as usize != COUNT || su.h != H::h_subu || sl.h != H::h_sltu || br.h != H::h_bne {
        return none;
    }
    let (x, y, z, s, b) = (m.rt, su.rd, sl.rd, su.rt, sl.rt);
    let written = [x, y, z];
    if x == 0 || su.rs != x || sl.rs != y || br.rs != z || br.rt != 0 || written.contains(&s) || written.contains(&b) {
        return none;
    }
    if !ins[3..n - 2].iter().chain(std::iter::once(&ins[n - 1])).all(|i| i.h == H::h_nop1) {
        return none;
    }
    CountWait { x, y, z, s, b }
}
/// Further iterations of counting loop `l` that will branch back to its head, given the
/// counter value `c` and comparison value `t` at the head (`u64::MAX`: unbounded).
fn count_loop_remaining(l: CountLoop, c: u64, t: u64) -> u64 {
    // Values are sign-extended 32-bit (addiu); anything else: be conservative.
    if c != sx(c as u32) {
        return 0;
    }
    let d = l.d as i64;
    let pre = l.pre as i64;
    // Value tested by the branch in the next iteration.
    let v1 = (c as u32 as i32 as i64) + pre * d;
    let v1 = v1 as i32 as i64; // wraps like addiu
    match l.cond {
        1 => {
            if t != sx(t as u32) {
                return u64::MAX; // never equal: loops until something else happens
            }
            // Iteration j (1-based) tests c + (j - 1 + pre) * d; first j where it equals t.
            let s = (t as u32).wrapping_sub(c as u32).wrapping_mul(l.d as i32 as u32); // (t - c) / d
            let k = s.wrapping_sub(l.pre as u32); // j - 1
            k as u64
        }
        2 | 3 => {
            // Taken while v > lo.
            let lo = if l.cond == 2 { 0 } else { -1 };
            if v1 <= lo {
                0
            } else if d < 0 {
                ((v1 - lo - 1) / -d + 1) as u64
            } else {
                ((i32::MAX as i64 - v1) / d + 1) as u64
            }
        }
        _ => {
            // Taken while v < hi.
            let hi = if l.cond == 4 { 0 } else { 1 };
            if v1 >= hi {
                0
            } else if d > 0 {
                ((hi - 1 - v1) / d + 1) as u64
            } else {
                ((v1 - i32::MIN as i64) / -d + 1) as u64
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct BlockCache {
    pub(crate) map: Vec<Entry>,
    pub(crate) arena: Vec<Ins>,
}

/// Block-engine statistics (diagnostics only).
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub blocks: u64,
    pub instrs: u64,
    pub decoded: u64,
    pub revalidated: u64,
    pub flushes: u64,
    /// Arena compactions (instead of flushes, see `compact_blocks`).
    pub compactions: u64,
    pub idle_skips: u64,
    pub idle_cycles: u64,
    /// Multi-block polling loops skipped by the probe (also counted in `idle_skips`).
    pub loop_skips: u64,
    /// `run` calls / calls that fell back to `step` / instructions through `h_generic`.
    pub runs: u64,
    pub stepped: u64,
    pub generic: u64,
    /// `h_generic` instructions by primary opcode & 31 (COP0/1/2 = 0x10-0x12, MMI 0x1C; LQC2/SQC2 fold to 0x16/0x1E).
    pub generic_ops: [u64; 32],
    /// Chain exits: hard (exception/pc change), soft (I/O or code store, COP0, ...), limit
    /// (event / Compare), budget (IOP quantum).
    pub exits: [u64; 4],
    /// Stores into pages holding decoded code (each ends the chain).
    pub code_stores: u64,
    /// Block-map slots taken over by a block at another pc / blocks re-decoded because their
    /// words changed.
    pub evictions: u64,
    pub changed: u64,
}
/// Start pc of the block being executed, published for an external sampling profiler
/// (`examples/bios.rs --sample`) when `Ee::sample` is set.
pub static PROF_PC: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);


/// Time-stamp counter for the optional hot-block profile (0 where unavailable).
#[inline(always)]
pub(crate) fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

// ---- register helpers ---------------------------------------------------------------------

const HI64: u128 = !(u64::MAX as u128);

#[inline(always)]
fn r64(ee: &Ee, r: u8) -> u64 {
    ee.gpr[(r & 31) as usize] as u64
}
#[inline(always)]
fn r32(ee: &Ee, r: u8) -> u32 {
    ee.gpr[(r & 31) as usize] as u32
}
#[inline(always)]
fn w64(ee: &mut Ee, r: u8, v: u64) {
    let r = (r & 31) as usize;
    ee.gpr[r] = (ee.gpr[r] & HI64) | v as u128;
}
#[inline(always)]
fn w32(ee: &mut Ee, r: u8, v: u32) {
    w64(ee, r, sx(v));
}
#[inline(always)]
fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}
#[inline(always)]
fn set_lo_hi32(ee: &mut Ee, lo: u32, hi: u32) {
    ee.lo = (ee.lo & HI64) | sx(lo) as u128;
    ee.hi = (ee.hi & HI64) | sx(hi) as u128;
}

// ---- exits --------------------------------------------------------------------------------

/// Establish the exact `step` state for "instruction `i` is executing".
#[inline(always)]
fn setup_state(ee: &mut Ee, i: &Ins) -> u32 {
    ee.cur_pc = i.pc;
    let delay = i.flags & F_DELAY != 0;
    ee.in_delay_slot = delay;
    ee.branch_pending = false;
    let pc = if delay { ee.blk_target } else { i.pc.wrapping_add(4) };
    ee.pc = pc;
    ee.next_pc = pc.wrapping_add(4);
    pc
}

#[inline(always)]
fn hard_exit(ee: &mut Ee) {
    ee.blk_hard = true;
    ee.blk_limit = 0;
}

#[inline(always)]
pub(crate) fn soft_exit(ee: &mut Ee) {
    ee.blk_limit = 0;
}

#[cold]
#[inline(never)]
pub(crate) fn raise(ee: &mut Ee, bus: &mut Bus, i: &Ins, code: u32, now: u64) -> u64 {
    setup_state(ee, i);
    let c = ee.exception(bus, code, i.op);
    hard_exit(ee);
    now + c as u64
}

#[cold]
#[inline(never)]
pub(crate) fn addr_err(ee: &mut Ee, bus: &mut Bus, i: &Ins, store: bool, a: u32, now: u64) -> u64 {
    setup_state(ee, i);
    let c = ee.address_error(bus, store, a, i.op);
    hard_exit(ee);
    now + c as u64
}

/// TLB / address fault reported by a memory access of instruction `i` (`bus.mmu.fault`).
#[cold]
#[inline(never)]
pub(crate) fn mem_fault(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    setup_state(ee, i);
    let c = ee.mem_fault(bus, i.op);
    hard_exit(ee);
    now + c as u64
}

#[inline(always)]
fn is_sif(p: u32) -> bool {
    (p & 0xFFFF_FF00) == 0x1000_F200
}

/// Bookkeeping before a load that leaves plain RAM (physical address `p`).
#[inline(never)]
pub(crate) fn load_slow_pre(ee: &mut Ee, bus: &mut Bus, p: u32, now: u64) {
    bus.sched.set_now(now);
    if mem::is_io(p) {
        if !mem::io_is_idle_safe(p) {
            ee.io_impure = true;
        }
        if is_sif(p) {
            ee.iop_sync = true;
        }
    }
}

/// Bookkeeping after a store that left plain RAM: device writes end the block.
#[inline(never)]
pub(crate) fn store_slow_post(ee: &mut Ee, p: u32) {
    if mem::is_io(p) {
        soft_exit(ee);
        if let Some(h) = &mut ee.io_hist {
            *h.entry(p).or_insert(0) += 1;
        }
        if is_sif(p) {
            ee.iop_sync = true;
        }
    }
}

macro_rules! ld_fn {
    ($name:ident, $slow:ident, $t:ty, $n:expr, $read:ident) => {
        /// `None`: faulted (`bus.mmu.fault`).
        #[inline(always)]
        fn $name(ee: &mut Ee, bus: &mut Bus, a: u32, now: u64) -> Option<$t> {
            let e = bus.mmu.rlook(a);
            if e != 0 {
                // SAFETY: see `mem::rd*` (callers check alignment first).
                Some(unsafe { ((a as usize).wrapping_add(e) as *const $t).read_unaligned() })
            } else {
                $slow(ee, bus, a, now)
            }
        }
        #[inline(never)]
        pub(crate) fn $slow(ee: &mut Ee, bus: &mut Bus, a: u32, now: u64) -> Option<$t> {
            let p = bus.translate_cpu(a, false)?;
            load_slow_pre(ee, bus, p, now);
            Some(bus.$read(p))
        }
    };
}
ld_fn!(ld8, ld8_slow, u8, 1, read_phys8);
ld_fn!(ld16, ld16_slow, u16, 2, read_phys16);
ld_fn!(ld32, ld32_slow, u32, 4, read_phys32);
ld_fn!(ld64, ld64_slow, u64, 8, read_phys64);
ld_fn!(ld128, ld128_slow, u128, 16, read_phys128);

macro_rules! st_fn {
    ($name:ident, $slow:ident, $t:ty, $n:expr, $write:ident) => {
        /// `None`: faulted (`bus.mmu.fault`), nothing written.
        #[inline(always)]
        fn $name(ee: &mut Ee, bus: &mut Bus, a: u32, v: $t, now: u64) -> Option<()> {
            let e = bus.mmu.wlook(a);
            if e != 0 {
                let h = (a as usize).wrapping_add(e);
                let ptr = h as *mut $t;
                // SAFETY: see `mem::wr*`.
                unsafe {
                    if bus.code.probe && ptr.read_unaligned() != v {
                        bus.code.probe_dirty = true;
                    }
                    ptr.write_unaligned(v);
                }
                let o = h.wrapping_sub(bus.mmu.ram_base());
                if o < RAM_SIZE && bus.code.note_write(o as u32) {
                    // Self-modifying code: re-dispatch so the next instruction is
                    // fetched from the (re-validated) cache.
                    soft_exit(ee);
                    ee.stats.code_stores += 1;
                }
                Some(())
            } else {
                $slow(ee, bus, a, v, now)
            }
        }
        #[inline(never)]
        pub(crate) fn $slow(ee: &mut Ee, bus: &mut Bus, a: u32, v: $t, now: u64) -> Option<()> {
            let p = bus.translate_cpu(a, true)?;
            bus.sched.set_now(now);
            bus.$write(p, v);
            store_slow_post(ee, p);
            Some(())
        }
    };
}
st_fn!(st8, st8_slow, u8, 1, write_phys8);
st_fn!(st16, st16_slow, u16, 2, write_phys16);
st_fn!(st32, st32_slow, u32, 4, write_phys32);
st_fn!(st64, st64_slow, u64, 8, write_phys64);
st_fn!(st128, st128_slow, u128, 16, write_phys128);

// ---- handlers -----------------------------------------------------------------------------

macro_rules! op1 {
    ($name:ident, $cost:expr, |$ee:ident, $i:ident| $body:expr) => {
        #[inline(always)]
        fn $name($ee: &mut Ee, _bus: &mut Bus, $i: &Ins, now: u64) -> u64 {
            $body;
            now + $cost
        }
    };
}

#[inline(always)]
fn h_nop1(_: &mut Ee, _: &mut Bus, _: &Ins, now: u64) -> u64 {
    now + 1
}
#[inline(always)]
fn h_nop2(_: &mut Ee, _: &mut Bus, _: &Ins, now: u64) -> u64 {
    now + 2
}

// I-type ALU
op1!(h_addiu, 1, |ee, i| w32(ee, i.rt, r32(ee, i.rs).wrapping_add(i.imm)));
op1!(h_daddiu, 1, |ee, i| w64(ee, i.rt, r64(ee, i.rs).wrapping_add(sx(i.imm))));
op1!(h_slti, 1, |ee, i| w64(ee, i.rt, ((r64(ee, i.rs) as i64) < (sx(i.imm) as i64)) as u64));
op1!(h_sltiu, 1, |ee, i| w64(ee, i.rt, (r64(ee, i.rs) < sx(i.imm)) as u64));
op1!(h_andi, 1, |ee, i| w64(ee, i.rt, r64(ee, i.rs) & i.imm as u64));
op1!(h_ori, 1, |ee, i| w64(ee, i.rt, r64(ee, i.rs) | i.imm as u64));
op1!(h_xori, 1, |ee, i| w64(ee, i.rt, r64(ee, i.rs) ^ i.imm as u64));
op1!(h_lui, 1, |ee, i| w32(ee, i.rt, i.imm));

// R-type ALU
op1!(h_sll, 1, |ee, i| w32(ee, i.rd, r32(ee, i.rt) << (i.sa & 31)));
op1!(h_srl, 1, |ee, i| w32(ee, i.rd, r32(ee, i.rt) >> (i.sa & 31)));
op1!(h_sra, 1, |ee, i| w32(ee, i.rd, ((r32(ee, i.rt) as i32) >> (i.sa & 31)) as u32));
op1!(h_sllv, 1, |ee, i| w32(ee, i.rd, r32(ee, i.rt) << (r32(ee, i.rs) & 31)));
op1!(h_srlv, 1, |ee, i| w32(ee, i.rd, r32(ee, i.rt) >> (r32(ee, i.rs) & 31)));
op1!(h_srav, 1, |ee, i| w32(ee, i.rd, ((r32(ee, i.rt) as i32) >> (r32(ee, i.rs) & 31)) as u32));
op1!(h_dsllv, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rt) << (r32(ee, i.rs) & 63)));
op1!(h_dsrlv, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rt) >> (r32(ee, i.rs) & 63)));
op1!(h_dsrav, 1, |ee, i| w64(ee, i.rd, ((r64(ee, i.rt) as i64) >> (r32(ee, i.rs) & 63)) as u64));
op1!(h_dsll, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rt) << (i.sa & 63)));
op1!(h_dsrl, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rt) >> (i.sa & 63)));
op1!(h_dsra, 1, |ee, i| w64(ee, i.rd, ((r64(ee, i.rt) as i64) >> (i.sa & 63)) as u64));
op1!(h_movz, 1, |ee, i| if r64(ee, i.rt) == 0 {
    w64(ee, i.rd, r64(ee, i.rs))
});
op1!(h_movn, 1, |ee, i| if r64(ee, i.rt) != 0 {
    w64(ee, i.rd, r64(ee, i.rs))
});
op1!(h_mfhi, 1, |ee, i| w64(ee, i.rd, ee.hi as u64));
op1!(h_mflo, 1, |ee, i| w64(ee, i.rd, ee.lo as u64));
op1!(h_mthi, 1, |ee, i| ee.hi = (ee.hi & HI64) | r64(ee, i.rs) as u128);
op1!(h_mtlo, 1, |ee, i| ee.lo = (ee.lo & HI64) | r64(ee, i.rs) as u128);
op1!(h_addu, 1, |ee, i| w32(ee, i.rd, r32(ee, i.rs).wrapping_add(r32(ee, i.rt))));
op1!(h_subu, 1, |ee, i| w32(ee, i.rd, r32(ee, i.rs).wrapping_sub(r32(ee, i.rt))));
op1!(h_daddu, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rs).wrapping_add(r64(ee, i.rt))));
op1!(h_dsubu, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rs).wrapping_sub(r64(ee, i.rt))));
op1!(h_and, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rs) & r64(ee, i.rt)));
op1!(h_or, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rs) | r64(ee, i.rt)));
op1!(h_xor, 1, |ee, i| w64(ee, i.rd, r64(ee, i.rs) ^ r64(ee, i.rt)));
op1!(h_nor, 1, |ee, i| w64(ee, i.rd, !(r64(ee, i.rs) | r64(ee, i.rt))));
op1!(h_slt, 1, |ee, i| w64(ee, i.rd, ((r64(ee, i.rs) as i64) < (r64(ee, i.rt) as i64)) as u64));
op1!(h_sltu, 1, |ee, i| w64(ee, i.rd, (r64(ee, i.rs) < r64(ee, i.rt)) as u64));

op1!(h_mult, 4, |ee, i| {
    let p = (r32(ee, i.rs) as i32 as i64).wrapping_mul(r32(ee, i.rt) as i32 as i64);
    set_lo_hi32(ee, p as u32, (p >> 32) as u32);
    if i.rd != 0 {
        w32(ee, i.rd, p as u32);
    }
});
op1!(h_multu, 4, |ee, i| {
    let p = (r32(ee, i.rs) as u64) * (r32(ee, i.rt) as u64);
    set_lo_hi32(ee, p as u32, (p >> 32) as u32);
    if i.rd != 0 {
        w32(ee, i.rd, p as u32);
    }
});
op1!(h_div, 37, |ee, i| {
    let n = r32(ee, i.rs) as i32;
    let d = r32(ee, i.rt) as i32;
    let (q, r) = if d == 0 { (if n < 0 { 1 } else { -1 }, n) } else { (n.wrapping_div(d), n.wrapping_rem(d)) };
    set_lo_hi32(ee, q as u32, r as u32);
});
op1!(h_divu, 37, |ee, i| {
    let n = r32(ee, i.rs);
    let d = r32(ee, i.rt);
    let (q, r) = if d == 0 { (u32::MAX, n) } else { (n / d, n % d) };
    set_lo_hi32(ee, q, r);
});

// Trapping arithmetic (destination != r0; r0 destinations use the generic path).
#[inline(always)]
fn h_add(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    match (r32(ee, i.rs) as i32).checked_add(r32(ee, i.rt) as i32) {
        Some(v) => {
            w32(ee, i.rd, v as u32);
            now + 1
        }
        None => raise(ee, bus, i, exc::OV, now),
    }
}
#[inline(always)]
fn h_sub(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    match (r32(ee, i.rs) as i32).checked_sub(r32(ee, i.rt) as i32) {
        Some(v) => {
            w32(ee, i.rd, v as u32);
            now + 1
        }
        None => raise(ee, bus, i, exc::OV, now),
    }
}
#[inline(always)]
fn h_dadd(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    match (r64(ee, i.rs) as i64).checked_add(r64(ee, i.rt) as i64) {
        Some(v) => {
            w64(ee, i.rd, v as u64);
            now + 1
        }
        None => raise(ee, bus, i, exc::OV, now),
    }
}
#[inline(always)]
fn h_dsub(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    match (r64(ee, i.rs) as i64).checked_sub(r64(ee, i.rt) as i64) {
        Some(v) => {
            w64(ee, i.rd, v as u64);
            now + 1
        }
        None => raise(ee, bus, i, exc::OV, now),
    }
}
#[inline(always)]
fn h_addi(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    match (r32(ee, i.rs) as i32).checked_add(i.imm as i32) {
        Some(v) => {
            w32(ee, i.rt, v as u32);
            now + 1
        }
        None => raise(ee, bus, i, exc::OV, now),
    }
}
#[inline(always)]
fn h_daddi(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    match (r64(ee, i.rs) as i64).checked_add(sx(i.imm) as i64) {
        Some(v) => {
            w64(ee, i.rt, v as u64);
            now + 1
        }
        None => raise(ee, bus, i, exc::OV, now),
    }
}

// Branches: `imm` holds the taken target; the not-taken continuation is `pc + 8`.
macro_rules! br {
    ($name:ident, |$ee:ident, $i:ident| $cond:expr) => {
        #[inline(always)]
        fn $name($ee: &mut Ee, _bus: &mut Bus, $i: &Ins, now: u64) -> u64 {
            $ee.blk_target = if $cond { $i.imm } else { $i.pc.wrapping_add(8) };
            now + 1
        }
    };
}
macro_rules! brl {
    ($name:ident, |$ee:ident, $i:ident| $cond:expr) => {
        #[inline(always)]
        fn $name($ee: &mut Ee, _bus: &mut Bus, $i: &Ins, now: u64) -> u64 {
            if $cond {
                $ee.blk_target = $i.imm;
            } else {
                likely_skip($ee, $i);
            }
            now + 1
        }
    };
}

/// Likely branch not taken: the delay slot is nullified (`step`: pc = A + 8).
#[inline(never)]
fn likely_skip(ee: &mut Ee, i: &Ins) {
    ee.cur_pc = i.pc;
    ee.in_delay_slot = false;
    ee.branch_pending = false;
    ee.pc = i.pc.wrapping_add(8);
    ee.next_pc = i.pc.wrapping_add(12);
    // Nothing else changed: the chain may go on at pc + 8 (see `Ee::run`).
    hard_exit(ee);
    ee.blk_cont = true;
}

br!(h_beq, |ee, i| r64(ee, i.rs) == r64(ee, i.rt));
br!(h_bne, |ee, i| r64(ee, i.rs) != r64(ee, i.rt));
br!(h_blez, |ee, i| (r64(ee, i.rs) as i64) <= 0);
br!(h_bgtz, |ee, i| (r64(ee, i.rs) as i64) > 0);
br!(h_bltz, |ee, i| (r64(ee, i.rs) as i64) < 0);
br!(h_bgez, |ee, i| (r64(ee, i.rs) as i64) >= 0);
brl!(h_beql, |ee, i| r64(ee, i.rs) == r64(ee, i.rt));
brl!(h_bnel, |ee, i| r64(ee, i.rs) != r64(ee, i.rt));
brl!(h_blezl, |ee, i| (r64(ee, i.rs) as i64) <= 0);
brl!(h_bgtzl, |ee, i| (r64(ee, i.rs) as i64) > 0);
brl!(h_bltzl, |ee, i| (r64(ee, i.rs) as i64) < 0);
brl!(h_bgezl, |ee, i| (r64(ee, i.rs) as i64) >= 0);
// Link variants: the condition is evaluated before ra is written (rs may be ra).
br!(h_bltzal, |ee, i| {
    let t = (r64(ee, i.rs) as i64) < 0;
    w32(ee, 31, i.pc.wrapping_add(8));
    t
});
br!(h_bgezal, |ee, i| {
    let t = (r64(ee, i.rs) as i64) >= 0;
    w32(ee, 31, i.pc.wrapping_add(8));
    t
});
brl!(h_bltzall, |ee, i| {
    let t = (r64(ee, i.rs) as i64) < 0;
    w32(ee, 31, i.pc.wrapping_add(8));
    t
});
brl!(h_bgezall, |ee, i| {
    let t = (r64(ee, i.rs) as i64) >= 0;
    w32(ee, 31, i.pc.wrapping_add(8));
    t
});

op1!(h_j, 1, |ee, i| ee.blk_target = i.imm);
op1!(h_jal, 1, |ee, i| {
    w32(ee, 31, i.pc.wrapping_add(8));
    ee.blk_target = i.imm;
});
op1!(h_jr, 1, |ee, i| ee.blk_target = r32(ee, i.rs));
op1!(h_jalr, 1, |ee, i| {
    let t = r32(ee, i.rs);
    w32(ee, i.rd, i.pc.wrapping_add(8));
    ee.blk_target = t;
});

// Loads / stores. Destination r0 loads use the generic path.
macro_rules! load {
    ($name:ident, $mask:expr, |$ee:ident, $bus:ident, $i:ident, $a:ident, $now:ident| $body:expr) => {
        #[inline(always)]
        fn $name($ee: &mut Ee, $bus: &mut Bus, $i: &Ins, $now: u64) -> u64 {
            let $a = r32($ee, $i.rs).wrapping_add($i.imm);
            if $a & $mask != 0 {
                return addr_err($ee, $bus, $i, false, $a, $now);
            }
            $body;
            $now + 2
        }
    };
}
load!(h_lb, 0, |ee, bus, i, a, now| {
    let Some(v) = ld8(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w64(ee, i.rt, v as i8 as i64 as u64)
});
load!(h_lbu, 0, |ee, bus, i, a, now| {
    let Some(v) = ld8(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w64(ee, i.rt, v as u64)
});
load!(h_lh, 1, |ee, bus, i, a, now| {
    let Some(v) = ld16(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w64(ee, i.rt, v as i16 as i64 as u64)
});
load!(h_lhu, 1, |ee, bus, i, a, now| {
    let Some(v) = ld16(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w64(ee, i.rt, v as u64)
});
load!(h_lw, 3, |ee, bus, i, a, now| {
    let Some(v) = ld32(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w32(ee, i.rt, v)
});
load!(h_lwu, 3, |ee, bus, i, a, now| {
    let Some(v) = ld32(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w64(ee, i.rt, v as u64)
});
load!(h_ld, 7, |ee, bus, i, a, now| {
    let Some(v) = ld64(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    w64(ee, i.rt, v)
});
load!(h_lq, 0, |ee, bus, i, a, now| {
    let Some(v) = ld128(ee, bus, a & !15, now) else { return mem_fault(ee, bus, i, now) };
    ee.gpr[(i.rt & 31) as usize] = v
});
load!(h_lwc1, 3, |ee, bus, i, a, now| {
    let Some(v) = ld32(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    ee.fpr[(i.rt & 31) as usize] = v
});

macro_rules! store {
    ($name:ident, $mask:expr, |$ee:ident, $bus:ident, $i:ident, $a:ident, $now:ident| $body:expr) => {
        #[inline(always)]
        fn $name($ee: &mut Ee, $bus: &mut Bus, $i: &Ins, $now: u64) -> u64 {
            let $a = r32($ee, $i.rs).wrapping_add($i.imm);
            if $a & $mask != 0 {
                return addr_err($ee, $bus, $i, true, $a, $now);
            }
            $body;
            $now + 2
        }
    };
}
store!(h_sb, 0, |ee, bus, i, a, now| {
    let v = r32(ee, i.rt) as u8;
    if st8(ee, bus, a, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
});
store!(h_sh, 1, |ee, bus, i, a, now| {
    let v = r32(ee, i.rt) as u16;
    if st16(ee, bus, a, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
});
store!(h_sw, 3, |ee, bus, i, a, now| {
    let v = r32(ee, i.rt);
    if st32(ee, bus, a, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
});
store!(h_sd, 7, |ee, bus, i, a, now| {
    let v = r64(ee, i.rt);
    if st64(ee, bus, a, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
});
store!(h_sq, 0, |ee, bus, i, a, now| {
    let v = ee.gpr[(i.rt & 31) as usize];
    if st128(ee, bus, a & !15, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
});
store!(h_swc1, 3, |ee, bus, i, a, now| {
    let v = ee.fpr[(i.rt & 31) as usize];
    if st32(ee, bus, a, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
});


// Coprocessor / MMI instructions that touch only CPU / VU0 registers: no exceptions, no
// pc change, no device or timing effects, so they need none of `h_generic`'s bookkeeping.
#[inline(always)]
fn h_cop1(ee: &mut Ee, _bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    let c = super::fpu::execute(ee, i.op);
    ee.gpr[0] = 0;
    now + c as u64
}
#[inline(always)]
fn h_mmi(ee: &mut Ee, _bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    let c = super::mmi::execute(ee, i.op);
    ee.gpr[0] = 0;
    now + c as u64
}
/// QMFC2 / CFC2 / QMTC2 / CTC2 (not FBRST, CMSAR1) and VU0 macro instructions (not
/// VCALLMS[R], BC2x).
#[inline(always)]
fn h_cop2(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    bus.code.probe_dirty |= bus.code.probe; // VU0 state is not compared by the probe
    let c = crate::vu::cop2(ee, bus, i.op);
    ee.gpr[0] = 0;
    now + c as u64
}
/// MFC0: brings Count up to date first (it may read Count or Cause.IP7).
#[inline(never)]
fn h_mfc0(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    // A loop that reads Count can end on time alone: not a fixed point for the probe.
    bus.code.probe_dirty |= bus.code.probe && i.rd as usize == COUNT;
    ee.tick_count((now - ee.count_base) as u32);
    ee.count_base = now;
    let c = ee.op_cop0(bus, i.op);
    ee.gpr[0] = 0;
    now + c as u64
}
#[inline(always)]
fn h_lqc2(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    bus.code.probe_dirty |= bus.code.probe;
    let a = r32(ee, i.rs).wrapping_add(i.imm) & !15;
    let Some(v) = ld128(ee, bus, a, now) else { return mem_fault(ee, bus, i, now) };
    let ft = (i.rt & 31) as usize;
    if ft != 0 {
        bus.vu0.vf[ft] = [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32];
    }
    now + 1
}
#[inline(always)]
fn h_sqc2(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    bus.code.probe_dirty |= bus.code.probe;
    let a = r32(ee, i.rs).wrapping_add(i.imm) & !15;
    let f = bus.vu0.vf[(i.rt & 31) as usize];
    let v = f[0] as u128 | (f[1] as u128) << 32 | (f[2] as u128) << 64 | (f[3] as u128) << 96;
    if st128(ee, bus, a, v, now).is_none() {
        return mem_fault(ee, bus, i, now);
    }
    now + 1
}
/// Everything else: run the reference interpreter with the exact `step` state.
#[inline(never)]
fn h_generic(ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
    if i.op >> 26 == 0x12 || i.op >> 26 == 0x36 || i.op >> 26 == 0x3E {
        bus.code.probe_dirty |= bus.code.probe;
    }
    ee.stats.generic += 1;
    ee.stats.generic_ops[((i.op >> 26) & 31) as usize] += 1;
    bus.sched.set_now(now);
    ee.tick_count((now - ee.count_base) as u32);
    ee.count_base = now;
    let mut exit = i.flags & F_EXIT != 0;
    if i.flags & F_MEM != 0 {
        let a = r32(ee, i.rs).wrapping_add(i.imm);
        // (A faulting access raises its exception in the interpreter.)
        if let Ok(p) = bus.mmu.translate_cached(a, i.flags & F_STORE != 0) {
            if mem::is_io(p) {
                exit |= i.flags & F_STORE != 0;
                if is_sif(p) {
                    ee.iop_sync = true;
                }
                if !mem::io_is_idle_safe(p) {
                    ee.io_impure = true;
                }
            } else if i.flags & F_STORE != 0 {
                exit |= (p as usize) < RAM_SIZE && bus.code.has_code(p);
            }
        }
    }
    let pc = setup_state(ee, i);
    let c = ee.execute_generic(bus, i.op);
    ee.gpr[0] = 0;
    if i.flags & F_BRANCH != 0 && ee.branch_pending {
        // Branch (taken or not, non-likely or taken likely): the delay slot follows.
        ee.blk_target = ee.next_pc;
        ee.branch_pending = false;
    } else if ee.pc != pc || ee.next_pc != pc.wrapping_add(4) || ee.branch_pending || ee.halted {
        // Exception, nullified delay slot, ERET, HLE context switch, ...
        hard_exit(ee);
    } else if exit {
        soft_exit(ee);
    }
    now + c as u64
}

// ---- dispatch -----------------------------------------------------------------------------

// Handlers are selected through a `match` (one jump table, handlers inlined into the block
// loop) rather than function pointers: in WebAssembly this avoids a `call_indirect` plus a
// function prologue per guest instruction.
macro_rules! handlers {
    ($($name:ident),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::enum_variant_names)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u8)]
        pub(crate) enum H { $($name),* }

        #[inline(always)]
        pub(crate) fn dispatch(h: H, ee: &mut Ee, bus: &mut Bus, i: &Ins, now: u64) -> u64 {
            match h { $(H::$name => $name(ee, bus, i, now)),* }
        }
    };
}
handlers!(
    h_generic, h_nop1, h_nop2, h_addiu, h_daddiu, h_slti, h_sltiu, h_andi, h_ori, h_xori, h_lui,
    h_sll, h_srl, h_sra, h_sllv, h_srlv, h_srav, h_dsllv, h_dsrlv, h_dsrav, h_dsll, h_dsrl, h_dsra,
    h_movz, h_movn, h_mfhi, h_mflo, h_mthi, h_mtlo, h_addu, h_subu, h_daddu, h_dsubu, h_and, h_or,
    h_xor, h_nor, h_slt, h_sltu, h_mult, h_multu, h_div, h_divu, h_add, h_sub, h_dadd, h_dsub,
    h_addi, h_daddi, h_beq, h_bne, h_blez, h_bgtz, h_bltz, h_bgez, h_beql, h_bnel, h_blezl,
    h_bgtzl, h_bltzl, h_bgezl, h_bltzal, h_bgezal, h_bltzall, h_bgezall, h_j, h_jal, h_jr, h_jalr,
    h_lb, h_lbu, h_lh, h_lhu, h_lw, h_lwu, h_ld, h_lq, h_lwc1, h_sb, h_sh, h_sw, h_sd, h_sq, h_swc1,
    h_cop1, h_mmi, h_cop2, h_mfc0, h_lqc2, h_sqc2,
);

// ---- decoder ------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plain,
    Branch,
    /// Ends the block after this instruction; cannot sit in a delay slot.
    Term,
}

struct Dec {
    ins: Ins,
    kind: Kind,
    pure_: bool,
    wmask: u32,
}

fn decode(op: u32, pc: u32) -> Dec {
    let rs = ((op >> 21) & 31) as u8;
    let rt = ((op >> 16) & 31) as u8;
    let rd = ((op >> 11) & 31) as u8;
    let sa = ((op >> 6) & 31) as u8;
    let simm = op as i16 as i32 as u32;
    let mut d = Dec {
        ins: Ins { h: H::h_generic, op, pc, imm: simm, rs, rt, rd, sa, flags: 0 },
        kind: Kind::Plain,
        pure_: false,
        wmask: 0,
    };
    let btarget = pc.wrapping_add(4).wrapping_add(simm << 2);
    macro_rules! set {
        ($h:expr, $pure:expr, $w:expr) => {{
            d.ins.h = $h;
            d.pure_ = $pure;
            d.wmask = $w;
        }};
    }
    // Non-trapping ALU op writing `$r`: a write to r0 is a no-op.
    macro_rules! alu {
        ($h:expr, $r:expr) => {{
            if $r == 0 {
                set!(H::h_nop1, true, 0)
            } else {
                set!($h, true, 1u32 << $r)
            }
        }};
    }
    // Trapping op writing `$r` (r0 destination -> generic).
    macro_rules! trap {
        ($h:expr, $r:expr) => {{
            if $r != 0 {
                set!($h, true, 1u32 << $r)
            }
        }};
    }
    macro_rules! branch {
        ($h:expr, $w:expr) => {{
            d.ins.imm = btarget;
            d.kind = Kind::Branch;
            set!($h, true, $w)
        }};
    }
    macro_rules! load {
        ($h:expr) => {{
            if rt != 0 {
                set!($h, true, 1u32 << rt)
            } else {
                d.ins.flags |= F_MEM
            }
        }};
    }
    match op >> 26 {
        0x00 => match op & 63 {
            0x00 => alu!(H::h_sll, rd),
            0x02 => alu!(H::h_srl, rd),
            0x03 => alu!(H::h_sra, rd),
            0x04 => alu!(H::h_sllv, rd),
            0x06 => alu!(H::h_srlv, rd),
            0x07 => alu!(H::h_srav, rd),
            0x08 => {
                d.kind = Kind::Branch;
                set!(H::h_jr, true, 0)
            }
            0x09 => {
                d.kind = Kind::Branch;
                if rd == 0 {
                    set!(H::h_jr, true, 0)
                } else {
                    set!(H::h_jalr, true, 1u32 << rd)
                }
            }
            0x0A => alu!(H::h_movz, rd),
            0x0B => alu!(H::h_movn, rd),
            0x0C | 0x0D => {
                // SYSCALL / BREAK (HLE syscalls may change interrupt state)
                d.kind = Kind::Term;
                d.ins.flags |= F_EXIT;
            }
            0x0F => set!(H::h_nop2, true, 0),      // SYNC
            0x10 => alu!(H::h_mfhi, rd),
            0x11 => set!(H::h_mthi, false, 0),
            0x12 => alu!(H::h_mflo, rd),
            0x13 => set!(H::h_mtlo, false, 0),
            0x14 => alu!(H::h_dsllv, rd),
            0x16 => alu!(H::h_dsrlv, rd),
            0x17 => alu!(H::h_dsrav, rd),
            0x18 => set!(H::h_mult, false, 0),
            0x19 => set!(H::h_multu, false, 0),
            0x1A => set!(H::h_div, false, 0),
            0x1B => set!(H::h_divu, false, 0),
            0x20 => trap!(H::h_add, rd),
            0x21 => alu!(H::h_addu, rd),
            0x22 => trap!(H::h_sub, rd),
            0x23 => alu!(H::h_subu, rd),
            0x24 => alu!(H::h_and, rd),
            0x25 => alu!(H::h_or, rd),
            0x26 => alu!(H::h_xor, rd),
            0x27 => alu!(H::h_nor, rd),
            0x2A => alu!(H::h_slt, rd),
            0x2B => alu!(H::h_sltu, rd),
            0x2C => trap!(H::h_dadd, rd),
            0x2D => alu!(H::h_daddu, rd),
            0x2E => trap!(H::h_dsub, rd),
            0x2F => alu!(H::h_dsubu, rd),
            0x38 => alu!(H::h_dsll, rd),
            0x3A => alu!(H::h_dsrl, rd),
            0x3B => alu!(H::h_dsra, rd),
            0x3C => {
                d.ins.sa = sa + 32;
                alu!(H::h_dsll, rd)
            }
            0x3E => {
                d.ins.sa = sa + 32;
                alu!(H::h_dsrl, rd)
            }
            0x3F => {
                d.ins.sa = sa + 32;
                alu!(H::h_dsra, rd)
            }
            _ => {} // MFSA/MTSA, traps, reserved: generic
        },
        0x01 => match rt {
            0x00 => branch!(H::h_bltz, 0),
            0x01 => branch!(H::h_bgez, 0),
            0x02 => branch!(H::h_bltzl, 0),
            0x03 => branch!(H::h_bgezl, 0),
            0x10 => branch!(H::h_bltzal, 1 << 31),
            0x11 => branch!(H::h_bgezal, 1 << 31),
            0x12 => branch!(H::h_bltzall, 1 << 31),
            0x13 => branch!(H::h_bgezall, 1 << 31),
            _ => {} // traps, MTSAB/MTSAH: generic
        },
        0x02 | 0x03 => {
            d.ins.imm = (pc.wrapping_add(4) & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2);
            d.kind = Kind::Branch;
            if op >> 26 == 2 {
                set!(H::h_j, true, 0)
            } else {
                set!(H::h_jal, true, 1 << 31)
            }
        }
        0x04 => branch!(H::h_beq, 0),
        0x05 => branch!(H::h_bne, 0),
        0x06 => branch!(H::h_blez, 0),
        0x07 => branch!(H::h_bgtz, 0),
        0x14 => branch!(H::h_beql, 0),
        0x15 => branch!(H::h_bnel, 0),
        0x16 => branch!(H::h_blezl, 0),
        0x17 => branch!(H::h_bgtzl, 0),
        0x08 => trap!(H::h_addi, rt),
        0x09 => alu!(H::h_addiu, rt),
        0x0A => alu!(H::h_slti, rt),
        0x0B => alu!(H::h_sltiu, rt),
        0x0C => {
            d.ins.imm = op & 0xFFFF;
            alu!(H::h_andi, rt)
        }
        0x0D => {
            d.ins.imm = op & 0xFFFF;
            alu!(H::h_ori, rt)
        }
        0x0E => {
            d.ins.imm = op & 0xFFFF;
            alu!(H::h_xori, rt)
        }
        0x0F => {
            d.ins.imm = op << 16;
            alu!(H::h_lui, rt)
        }
        0x10 if rs == 0x00 => set!(H::h_mfc0, false, 0), // MFC0: no side effects
        // MTC0 to a register that does not affect interrupts or the Count/Compare limit
        // (EPC, BadVAddr, ...): interpreter, but the block goes on.
        0x10 if rs == 0x04 && !matches!(rd as usize, COUNT | COMPARE | STATUS | CAUSE) => {}
        0x10 => {
            // Other COP0: through the interpreter, always ends the block.
            d.ins.flags |= F_EXIT;
            d.kind = if rs == 0x08 { Kind::Branch } else { Kind::Term };
        }
        0x11 => {
            if rs == 0x08 {
                d.kind = Kind::Branch; // BC1x
            } else {
                set!(H::h_cop1, false, 0)
            }
        }
        0x12 => {
            if rs == 0x08 {
                d.kind = Kind::Branch; // BC2x
            } else if (rs == 0x06 && matches!(rd, 28 | 31)) || (rs >= 0x10 && matches!(op & 63, 0x38 | 0x39)) {
                d.ins.flags |= F_EXIT; // CTC2 FBRST/CMSAR1 (reset / start VU1), VCALLMS/VCALLMSR
            } else if matches!(rs, 0x01 | 0x02 | 0x05 | 0x06) || rs >= 0x10 {
                set!(H::h_cop2, false, 0)
            }
        }
        0x1C => set!(H::h_mmi, false, 0),
        0x36 => set!(H::h_lqc2, false, 0),
        0x3E => set!(H::h_sqc2, false, 0),
        0x18 => trap!(H::h_daddi, rt),
        0x19 => alu!(H::h_daddiu, rt),
        0x1A | 0x1B | 0x22 | 0x26 => d.ins.flags |= F_MEM, // LDL LDR LWL LWR
        0x2A | 0x2C | 0x2D | 0x2E => d.ins.flags |= F_MEM | F_STORE, // SWL SDL SDR SWR
        0x1E => load!(H::h_lq),
        0x20 => load!(H::h_lb),
        0x21 => load!(H::h_lh),
        0x23 => load!(H::h_lw),
        0x24 => load!(H::h_lbu),
        0x25 => load!(H::h_lhu),
        0x27 => load!(H::h_lwu),
        0x37 => load!(H::h_ld),
        0x31 => set!(H::h_lwc1, false, 0),
        0x1F => set!(H::h_sq, false, 0),
        0x28 => set!(H::h_sb, false, 0),
        0x29 => set!(H::h_sh, false, 0),
        0x2B => set!(H::h_sw, false, 0),
        0x3F => set!(H::h_sd, false, 0),
        0x39 => set!(H::h_swc1, false, 0),
        0x2F | 0x33 => set!(H::h_nop1, true, 0), // CACHE, PREF
        _ => {}                               // MMI, reserved: generic
    }
    d
}

// ---- execution ----------------------------------------------------------------------------


// ---- polling-loop parking -----------------------------------------------------------------

/// Longest loop iteration (EE cycles) the polling-loop probe considers.
pub const PARK_MAX: u64 = 8192;
/// Failed probes after which a block is no longer used as a loop head.
pub(crate) const PROBE_GIVE_UP: u8 = 4;

/// CPU state at a candidate loop head (see `Ee::run`): if the loop comes back to `pc` with
/// identical state, no memory change, no device side effects and no IOP-side change, one
// iteration is a fixed point: further iterations up to the stop point are skipped like a
/// single-block idle loop. The probe can span `run` calls (polling loops that make syscalls
/// end the chain at SYSCALL and ERET); `Bus::iop_epoch` (events, IOP I/O writes) restarts it.
pub(crate) struct Probe {
    pub(crate) pc: u32,
    pub(crate) start: u64,
    pub(crate) epoch: u64,
    gpr: [u128; 32],
    hi: u128,
    lo: u128,
    sa: u32,
    facc: u32,
    fcr31: u32,
    fpr: [u32; 32],
    cop0: [u32; 32],
}

/// COP0 as compared by the probe: Count advances with time (it is folded lazily into
/// `cop0[COUNT]`); a loop that reads it is excluded by `h_mfc0`.
fn cop0_masked(c: &[u32; 32]) -> [u32; 32] {
    let mut c = *c;
    c[COUNT] = 0;
    c
}

impl Ee {
    /// Count/Compare stop point for a run starting at `start` (see `run`).
    pub fn irq_limit(&self, bus: &Bus, start: u64, limit: u64) -> u64 {
        let mut lim = limit;
        if !bus.hle.enabled {
            let st = self.cop0[STATUS];
            if st & (ST_IE | ST_EXL | ST_ERL | ST_EIE) == (ST_IE | ST_EIE) && st & ST_IM7 != 0 {
                let d = self.cop0[COMPARE].wrapping_sub(self.cop0[COUNT]);
                let d = if d == 0 { 1u64 << 32 } else { d as u64 };
                lim = lim.min(start + d);
            }
        }
        lim
    }

    #[inline(never)]
    fn probe_start(&mut self, bus: &mut Bus, now: u64) {
        let p = Probe {
            pc: self.pc,
            start: now,
            epoch: bus.iop_epoch,
            gpr: self.gpr,
            hi: self.hi,
            lo: self.lo,
            sa: self.sa,
            facc: self.facc,
            fcr31: self.fcr31,
            fpr: self.fpr,
            cop0: cop0_masked(&self.cop0),
        };
        match &mut self.probe {
            Some(b) => **b = p,
            None => self.probe = Some(Box::new(p)),
        }
        self.probing = true;
        bus.code.probe = true;
        bus.code.probe_dirty = false;
        bus.code.probe_ext = false;
    }

    /// End the probe; `fail` counts against the loop head.
    #[inline(never)]
    pub(crate) fn probe_end(&mut self, bus: &mut Bus, fail: bool) {
        if fail {
            if let Some(p) = &self.probe {
                let m = &mut self.blocks.map[(p.pc >> 2) as usize & MAP_MASK];
                if m.pc == p.pc {
                    m.pfails = (m.pfails + 1).min(PROBE_GIVE_UP);
                }
            }
        }
        self.probing = false;
        bus.code.probe = false;
        bus.code.probe_dirty = false;
    }

    /// Back at the probe's loop head: is the iteration a fixed point?
    #[inline(never)]
    fn probe_matches(&self, bus: &Bus) -> bool {
        let Some(p) = &self.probe else { return false };
        !bus.code.probe_dirty
            && p.gpr == self.gpr
            && p.hi == self.hi
            && p.lo == self.lo
            && p.sa == self.sa
            && p.facc == self.facc
            && p.fcr31 == self.fcr31
            && p.fpr == self.fpr
            && p.cop0 == cop0_masked(&self.cop0)
            && !self.branch_pending
    }
}
impl Ee {
    /// Run predecoded blocks back to back and return the EE cycles consumed (or execute a
    /// single instruction / interrupt entry through `step` when no block applies). The
    /// scheduler clock is NOT advanced (the caller does that, as with `step`).
    ///
    /// * `limit`: execution stops at the first instruction boundary at or after this cycle
    ///   (the next scheduler event) - the same boundary at which a `step` loop stops.
    /// * `budget`: no new block is started once this many cycles have run (IOP quantum).
    /// * `idle_cap`: maximum cycles one idle-loop fast-forward may cover.
    ///
    /// Interrupts are checked once on entry; chaining further blocks without re-checking is
    /// exact because every instruction that can change Status or an interrupt line ends the
    /// chain, events only happen at `limit`, and the IOP only runs between calls.
    pub fn run(&mut self, bus: &mut Bus, limit: u64, budget: u64, idle_cap: u64) -> u32 {
        self.sync_mmu(bus);
        if let Some(c) = self.check_interrupts(bus) {
            self.tick_count(c);
            return c;
        }
        if self.block_max == 0 || self.branch_pending {
            if self.probing {
                self.probe_end(bus, false);
            }
            return self.step(bus);
        }
        let start = bus.sched.now();
        self.stats.runs += 1;
        if self.jit.enabled {
            self.jit_prepare(bus);
        }
        // Stop where `step` would see Count reach Compare with the timer interrupt enabled.
        // (Count advances in lock-step with the clock; MTC0 Count/Compare ends the chain.)
        let lim = self.irq_limit(bus, start, limit);
        let stop = lim.min(start.saturating_add(budget)).min(start + MAX_SKIP);
        // Polling-loop parking is a Block-mode feature (not in BlockExact).
        let park_ok = idle_cap > 0 && self.idle_skip && !bus.hle.enabled;
        // Fast-forwards never cover the cycles in which an INTC_STAT load already sees the
        // next vblank edge (`Intc::read_at`): skipped iterations must read what stepping reads.
        let idle_cap = match bus.intc.peek_from() {
            Some(pf) if pf > start => idle_cap.min(pf - start),
            _ => idle_cap,
        };
        self.count_base = start;
        let mut arena = std::mem::take(&mut self.blocks.arena);
        let mut now = start;
        let mut first = true;
        // Last instruction of the previous block of this chain (a backward entry marks a
        // loop head candidate).
        let mut prev_end = 0u32;
        loop {
            if self.pc.wrapping_sub(self.trap_lo) < self.trap_len {
                break; // fast-boot trap (see `trap_lo`); `System` takes over
            }
            let Some(e) = self.lookup(bus, self.pc, &mut arena) else {
                if first {
                    self.blocks.arena = arena;
                    if self.probing {
                        self.probe_end(bus, false);
                    }
                    self.stats.stepped += 1;
                    if self.jit.diag {
                        let w = super::mem::peek_code(bus, self.pc);
                        *self.jit.call_hist.entry(format!("step@{:08x}:{}", self.pc, super::disasm::disassemble(w, self.pc))).or_insert(0) += 1;
                    }
                    return self.step(bus);
                }
                break;
            };
            first = false;
            if park_ok {
                // Polling-loop probe (see `Probe`): back at the head after a whole iteration?
                if self.probing {
                    let (ppc, pstart, pepoch) = {
                        let p = self.probe.as_ref().unwrap();
                        (p.pc, p.start, p.epoch)
                    };
                    if pepoch != bus.iop_epoch || bus.code.probe_ext {
                        // Changed from outside: counts as a failure too, so that heads in
                        // busy code stop being probed; real polling loops succeed often.
                        self.probe_end(bus, true);
                    } else if self.pc == ppc && now > pstart {
                        let ok = self.probe_matches(bus);
                        self.probe_end(bus, !ok);
                        if ok {
                            let m = &mut self.blocks.map[(ppc >> 2) as usize & MAP_MASK];
                            m.pfails = 0;
                            let iter = now - pstart;
                            let cap = lim.min(start.saturating_add(idle_cap)).min(start + MAX_SKIP);
                            if now < cap {
                                let k = (cap - now - 1) / iter;
                                if k > 0 {
                                    now += k * iter;
                                    self.stats.idle_skips += 1;
                                    self.stats.loop_skips += 1;
                                    self.stats.idle_cycles += k * iter;
                                    // Keep watching: the next run checks one iteration again.
                                    self.probe_start(bus, now);
                                    break;
                                }
                            }
                        }
                    } else if now - pstart > PARK_MAX {
                        self.probe_end(bus, true);
                    }
                }
                if !self.probing && e.pc <= prev_end {
                    if e.pfails < PROBE_GIVE_UP {
                        self.probe_start(bus, now);
                    } else {
                        // Given up: retry after 256 - PROBE_GIVE_UP more backward entries.
                        let m = &mut self.blocks.map[(e.pc >> 2) as usize & MAP_MASK];
                        m.pfails = m.pfails.wrapping_add(1);
                    }
                }
            }
            let idle;
            let mut bstart = now;
            if self.sample {
                PROF_PC.store(e.pc, core::sync::atomic::Ordering::Relaxed);
            }
            let t0 = if self.hot.is_some() { tsc() } else { 0 };
            // JIT (see `jit`): compiled code for this block and the ones it chains to, with
            // the same per-block decisions as this loop; it may hand the rest of a block back
            // to `exec` ("resume").
            let mut e = e;
            let mut jit_end = None;
            let jit_ok = self.jit.enabled
                && self.hot.is_none()
                && !self.sample
                && !(self.idle_skip
                    && e.fails < IDLE_GIVE_UP
                    && idle_candidate(e.pc, e.pure_, e.plen as usize, &arena[e.start as usize..e.start as usize + e.len as usize])
                    && !super::jit::emit::idle_handled(e.plen as usize, &arena[e.start as usize..e.start as usize + e.len as usize]))
                && e.cnt.c == 0
                && e.cw.x == 0;
            let t_int = now;
            match if jit_ok { self.jit_run(bus, &arena, e, now, lim, stop, park_ok) } else { None } {
                Some(n) => {
                    now = n;
                    let t_res = now;
                    if self.jio.kind == super::jit::emit::K_RESUME {
                        let pc = self.jio.res_pc;
                        let s = self.blocks.map[(pc >> 2) as usize & MAP_MASK];
                        debug_assert_eq!(s.pc, pc);
                        e = s;
                        self.jit.stats.resumes += 1;
                        if self.jio.res_k == 0 {
                            // The whole block runs here (idle / loop checks time it).
                            bstart = now;
                        }
                        (now, idle) = self.exec(bus, &arena, e, now, lim, stop, self.jio.res_k as usize);
                        if self.jit.diag {
                            self.jit.log += &format!(" [resume {:08x}/{} bstart {} now {} idle {:?} fails {} pc {:08x} hard {} lim {}]", e.pc, self.jio.res_k, bstart, now, idle, e.fails, self.pc, self.blk_hard, self.blk_limit);
                        }
                        self.jit.stats.interp[4] += now - t_res;
                    } else {
                        idle = None;
                        jit_end = Some(self.jio.prev_end);
                    }
                }
                None => {
                    (now, idle) = self.exec(bus, &arena, e, now, lim, stop, 0);
                    if self.jit.enabled {
                        // Diagnostics: why this block ran interpreted.
                        let why = if jit_ok {
                            0
                        } else if self.idle_skip && e.fails < IDLE_GIVE_UP && e.pure_ {
                            1
                        } else if e.cnt.c != 0 || e.cw.x != 0 {
                            3
                        } else {
                            2
                        };
                        self.jit.stats.interp[why] += now - t_int;
                    }
                }
            }
            prev_end = jit_end.unwrap_or_else(|| e.pc.wrapping_add(4 * (e.len as u32 - 1)));
            if let Some(h) = &mut self.hot {
                let v = h.entry(e.pc).or_insert((0, 0, 0));
                v.0 += 1;
                v.1 += now - bstart;
                v.2 += tsc() - t0;
            }
            if e.cw.x != 0 && !self.blk_hard && self.blk_limit != 0 && self.pc == e.pc && !self.branch_pending {
                // Count polling wait: the iterations that still see `Count - s < b` only
                // rewrite x, y, z; jump to the last of them that fits before the stop point.
                let w = e.cw;
                let iter = now - bstart;
                let c1 = self.cop0[COUNT].wrapping_add((now - self.count_base) as u32);
                let s = r32(self, w.s);
                let b = r64(self, w.b);
                let x1 = c1.wrapping_sub(s) as u64;
                let cap = lim.min(start.saturating_add(idle_cap)).min(start + MAX_SKIP);
                if iter > 0 && b < 0x8000_0000 && x1 < b && now < cap {
                    let left = (b - x1).div_ceil(iter);
                    let k = ((cap - now - 1) / iter).min(left);
                    if k > 0 {
                        let ck = c1.wrapping_add(((k - 1) * iter) as u32);
                        w32(self, w.x, ck);
                        w32(self, w.y, ck.wrapping_sub(s));
                        w64(self, w.z, 1);
                        now += k * iter;
                        self.stats.idle_skips += 1;
                        self.stats.idle_cycles += k * iter;
                        break;
                    }
                }
            }
            if idle == Some(false) && e.cnt.c != 0 {
                // Counting delay loop: jump over the iterations that will branch back.
                let l = e.cnt;
                let c = r64(self, l.c);
                let left = count_loop_remaining(l, c, r64(self, l.t));
                let iter = now - bstart;
                let cap = lim.min(start.saturating_add(idle_cap)).min(start + MAX_SKIP);
                if iter > 0 && now < cap {
                    let k = ((cap - now - 1) / iter).min(left);
                    if k > 0 {
                        let v = (c as u32).wrapping_add((k as u32).wrapping_mul(l.d as i32 as u32));
                        w32(self, l.c, v);
                        now += k * iter;
                        self.stats.idle_skips += 1;
                        self.stats.idle_cycles += k * iter;
                        break;
                    }
                }
                if self.blk_limit == 0 || now >= stop {
                    break;
                }
                continue;
            }
            if let Some(same) = idle {
                let m = &mut self.blocks.map[(e.pc >> 2) as usize & MAP_MASK];
                m.fails = if same { 0 } else { m.fails + 1 };
            }
            let idle = idle == Some(true);
            if idle {
                // Fast-forward whole iterations up to just before the stop point; the last
                // partial iteration runs normally (next call) and stops exactly at `lim`.
                let iter = now - bstart;
                let cap = lim.min(start.saturating_add(idle_cap)).min(start + MAX_SKIP);
                if iter > 0 && now < cap {
                    let skip = (cap - now - 1) / iter * iter;
                    if skip > 0 {
                        now += skip;
                        self.stats.idle_skips += 1;
                        self.stats.idle_cycles += skip;
                    }
                }
                break;
            }
            if self.blk_cont {
                // Not-taken likely branch: state is complete, keep chaining.
                self.blk_cont = false;
                self.blk_hard = false;
                self.blk_limit = lim;
            }
            if self.blk_limit == 0 || self.iop_sync || self.halted || now >= stop {
                // soft/hard exit (let the run loop re-evaluate), limit or budget
                let r = if self.blk_hard { 0 } else if self.blk_limit == 0 { 1 } else if now >= lim { 2 } else { 3 };
                self.stats.exits[r] += 1;
                break;
            }
        }
        self.blocks.arena = arena;
        self.tick_count((now - self.count_base) as u32);
        bus.sched.set_now(start);
        (now - start) as u32
    }

    /// Physical address of the instruction at `pc` for the block cache: `Some((p, ram))`
    /// for RAM or BIOS ROM, `None` if the fetch would fault or it is neither (then `step`
    /// runs it, raising the exception if there is one).
    #[inline(always)]
    pub(crate) fn code_phys(bus: &Bus, pc: u32) -> Option<(u32, bool)> {
        let e = bus.mmu.rlook(pc);
        if e != 0 {
            let o = (pc as usize).wrapping_add(e).wrapping_sub(bus.mmu.ram_base());
            return (o < RAM_SIZE).then_some((o as u32, true)); // (scratchpad: not cached)
        }
        let p = bus.mmu.translate(pc, false).ok()?;
        Self::classify_code(bus, p)
    }

    fn classify_code(bus: &Bus, p: u32) -> Option<(u32, bool)> {
        if (p as usize) < RAM_SIZE {
            return Some((p, true));
        }
        (p >= BIOS_BASE && p < crate::ee::tlb::SPR_PHYS && ((p - BIOS_BASE) as usize) < bus.bios.len()).then_some((p, false))
    }

    /// `code_phys` for the JIT's region planner, which may run in user mode (end of a frame)
    /// while planning kernel code: kernel segments are translated with the kernel's view.
    /// (Compiled kernel code never runs in user mode: entries come from `lookup`, and
    /// transitions to kernel segments check `emit::FL_USER`.)
    pub(crate) fn code_phys_plan(bus: &Bus, pc: u32) -> Option<(u32, bool)> {
        Self::code_phys(bus, pc).or_else(|| {
            if pc < 0x8000_0000 {
                return None;
            }
            let p = bus.mmu.translate_kernel(pc, false).ok()?;
            Self::classify_code(bus, p)
        })
    }

    fn lookup(&mut self, bus: &mut Bus, pc: u32, arena: &mut Vec<Ins>) -> Option<Entry> {
        if pc & 3 != 0 || self.branch_pending {
            return None;
        }
        if bus.mmu.code_flush {
            // A TLB change gave a page holding decoded code a new translation.
            self.flush_blocks(bus, arena);
        }
        let (p, ram) = Self::code_phys(bus, pc)?;
        let gen = if ram { bus.code.gen(p) } else { 0 };
        if self.blocks.map.is_empty() {
            self.blocks.map = vec![EMPTY; MAP_MASK + 1];
            *arena = Vec::with_capacity(ARENA_CAP);
        }
        let idx = (pc >> 2) as usize & MAP_MASK;
        let e = self.blocks.map[idx];
        if e.pc == pc {
            if e.gen == gen {
                return (e.len > 0).then_some(e);
            }
            if e.len > 0 && same_code(bus, p, &arena[e.start as usize..e.start as usize + e.len as usize]) {
                let mut e = e;
                e.gen = bus.code.mark(p);
                self.blocks.map[idx] = e;
                self.stats.revalidated += 1;
                return Some(e);
            }
        }
        if e.len > 0 {
            if e.pc == pc {
                self.stats.changed += 1;
            } else {
                self.stats.evictions += 1;
            }
        }
        if arena.len() + self.block_max + 2 > ARENA_CAP && !self.compact_blocks(arena) {
            self.flush_blocks(bus, arena);
        }
        let e = self.build(bus, pc, p, ram, arena);
        self.blocks.map[idx] = e;
        (e.len > 0).then_some(e)
    }

    /// The arena is full: keep only the blocks the map still holds (re-decoded and evicted
    /// blocks leave dead copies behind). Only arena offsets (`Entry::start`) change; the JIT
    /// notices that through its per-block offset check and re-compares those blocks
    /// (`jit_run`), so its code survives. Returns false (caller flushes) if the live blocks
    /// would still fill most of the arena.
    fn compact_blocks(&mut self, arena: &mut Vec<Ins>) -> bool {
        let live: usize = self.blocks.map.iter().map(|e| e.len as usize).sum();
        if live > ARENA_CAP * 3 / 4 {
            return false;
        }
        let mut fresh = Vec::with_capacity(ARENA_CAP);
        for e in self.blocks.map.iter_mut().filter(|e| e.len > 0) {
            let s = e.start as usize;
            e.start = fresh.len() as u32;
            fresh.extend_from_slice(&arena[s..s + e.len as usize]);
        }
        *arena = fresh;
        self.stats.compactions += 1;
        true
    }

    /// Drop every decoded block (the JIT follows: it watches `stats.flushes`).
    pub(crate) fn flush_blocks(&mut self, bus: &mut Bus, arena: &mut Vec<Ins>) {
        if !self.blocks.map.is_empty() {
            self.blocks.map.fill(EMPTY);
        }
        arena.clear();
        self.stats.flushes += 1;
        bus.mmu.code_flushed();
    }

    fn build(&mut self, bus: &mut Bus, pc: u32, p: u32, ram: bool, arena: &mut Vec<Ins>) -> Entry {
        self.stats.decoded += 1;
        let gen = if ram { bus.code.mark(p) } else { 0 };
        bus.mmu.note_code(pc);
        let start = arena.len();
        let sc = scan(bus, pc, self.block_max, arena);
        let len = arena.len() - start;
        Entry { pc, gen, start: start as u32, len: len as u16, plen: sc.plen as u16, pure_: sc.pure_, wmask: sc.wmask, fails: 0, cnt: sc.cnt, cw: sc.cw, pfails: 0 }
    }
}

/// Decoding result of `scan` (besides the instructions).
pub(crate) struct Scan {
    pub(crate) plen: usize,
    pub(crate) pure_: bool,
    pub(crate) wmask: u32,
    pub(crate) cnt: CountLoop,
    pub(crate) cw: CountWait,
}

/// Decode the block starting at `pc` into `arena` (appended). No side effects besides
/// reading memory; `Ee::build` and the JIT both use it, so they agree on block boundaries.
pub(crate) fn scan(bus: &mut Bus, pc: u32, block_max: usize, arena: &mut Vec<Ins>) -> Scan {
        let start = arena.len();
        let mut pure_ = true;
        let mut wmask = 0u32;
        // Idle-loop candidate = the prefix up to the first branch's delay slot.
        let mut plen = 0usize;
        let page = pc >> PAGE_SHIFT;
        let mut a = pc;
        loop {
            if arena.len() - start >= block_max || a >> PAGE_SHIFT != page {
                break;
            }
            let d = decode(mem::peek_code(bus, a), a);
            match d.kind {
                Kind::Plain => {
                    arena.push(d.ins);
                    pure_ &= d.pure_;
                    wmask |= d.wmask;
                    a = a.wrapping_add(4);
                }
                Kind::Term => {
                    arena.push(d.ins);
                    pure_ = false;
                    break;
                }
                Kind::Branch => {
                    let ds = a.wrapping_add(4);
                    if ds >> PAGE_SHIFT != page {
                        break;
                    }
                    let mut slot = decode(mem::peek_code(bus, ds), ds);
                    // BREAK / SYSCALL in a delay slot (compilers' `beql divisor, zero, 1f;
                    // break 7` division checks) ends the block after the slot.
                    let trap_slot = slot.kind == Kind::Term && slot.ins.op >> 26 == 0 && matches!(slot.ins.op & 0x3F, 0x0C | 0x0D);
                    if slot.kind != Kind::Plain && !trap_slot {
                        break;
                    }
                    let mut br = d.ins;
                    br.flags |= F_BRANCH;
                    slot.ins.flags |= F_DELAY;
                    arena.push(br);
                    arena.push(slot.ins);
                    if plen == 0 {
                        pure_ &= d.pure_ && slot.pure_;
                        wmask |= d.wmask | slot.wmask;
                        plen = arena.len() - start;
                    }
                    // Superblock: a non-likely conditional branch falls through into the
                    // rest of the block; when taken, `exec` leaves after the delay slot.
                    let cond = matches!(
                        br.h,
                        H::h_beq | H::h_bne | H::h_blez | H::h_bgtz | H::h_bltz | H::h_bgez | H::h_bltzal | H::h_bgezal
                    );
                    if !cond || trap_slot {
                        break;
                    }
                    a = ds.wrapping_add(4);
                }
            }
        }
        let len = arena.len() - start;
        if plen == 0 {
            plen = len;
        }
        if wmask.count_ones() as usize > MAX_WREGS {
            pure_ = false;
        }
        let cnt = if pure_ { count_pattern(&arena[start..start + plen], pc) } else { CountLoop::default() };
        let cw = count_wait_pattern(&arena[start..start + plen], pc);
        Scan { plen, pure_, wmask, cnt, cw }
}

impl Ee {

    /// Execute one block starting at cycle `now`; returns the cycle after its last executed
    /// instruction and whether it proved to be an idle loop (see `system.rs`).
    /// `k0` > 0 starts at that instruction of the block (JIT resume; never a delay slot).
    #[inline(always)]
    pub(crate) fn exec(&mut self, bus: &mut Bus, arena: &[Ins], e: Entry, now: u64, lim: u64, stop: u64, k0: usize) -> (u64, Option<bool>) {
        self.blk_limit = lim;
        self.blk_hard = false;

        // Idle detection: snapshot the registers a pure loop body writes.
        let idle = k0 == 0 && e.pure_ && self.idle_skip && e.fails < IDLE_GIVE_UP;
        let mut snap = [0u128; MAX_WREGS];
        if idle {
            self.io_impure = false;
            let mut m = e.wmask;
            let mut k = 0;
            while m != 0 {
                snap[k] = self.gpr[m.trailing_zeros() as usize];
                m &= m - 1;
                k += 1;
            }
        }

        let ins = &arena[e.start as usize..e.start as usize + e.len as usize];
        let n = ins.len();
        let mut now = now;
        let mut k = k0;
        // Plain self-loop (no idle / counting / wait pattern, no probe watching it): run
        // further iterations here instead of going back through the chain loop.
        let spin = !idle && e.cnt.c == 0 && e.cw.x == 0 && !self.probing && self.hot.is_none();
        loop {
            let i = &ins[k];
            now = dispatch(i.h, self, bus, i, now);
            k += 1;
            if now >= self.blk_limit || k >= n || (i.flags & F_DELAY != 0 && self.blk_target != i.pc.wrapping_add(4)) {
                // (the last case: taken branch inside a superblock)
                if spin
                    && k == e.plen as usize
                    && i.flags & F_DELAY != 0
                    && self.blk_target == e.pc
                    && now < stop
                    && self.blk_limit != 0
                    && !self.blk_hard
                    && !self.iop_sync
                    && !self.halted
                {
                    self.stats.blocks += 1;
                    self.stats.instrs += k as u64;
                    k = 0;
                    continue;
                }
                break;
            }
        }
        let last = &ins[k - 1];
        if self.blk_hard {
            if let Some(h) = &mut self.hard_hist {
                *h.entry(last.op).or_insert(0) += 1;
            }
        }
        if !self.blk_hard {
            self.cur_pc = last.pc;
            if last.flags & F_BRANCH != 0 {
                // Stopped between a branch and its delay slot: `step` runs the slot.
                self.pc = last.pc.wrapping_add(4);
                self.next_pc = self.blk_target;
                self.branch_pending = true;
                self.in_delay_slot = false;
            } else if last.flags & F_DELAY != 0 {
                self.pc = self.blk_target;
                self.next_pc = self.blk_target.wrapping_add(4);
                self.branch_pending = false;
                self.in_delay_slot = true;
            } else {
                self.pc = last.pc.wrapping_add(4);
                self.next_pc = last.pc.wrapping_add(8);
                self.branch_pending = false;
                self.in_delay_slot = false;
            }
        }
        self.stats.blocks += 1;
        self.stats.instrs += k as u64;

        // Idle loop: the whole pure body ran, branched back to its own start, read no
        // time-dependent device register and left every register it writes unchanged.
        let mut is_idle = None;
        if idle && !self.blk_hard && k == e.plen as usize && self.pc == e.pc && !self.io_impure {
            let mut m = e.wmask;
            let mut j = 0;
            let mut same = true;
            while m != 0 {
                same &= snap[j] == self.gpr[m.trailing_zeros() as usize];
                m &= m - 1;
                j += 1;
            }
            is_idle = Some(same);
        }
        (now, is_idle)
    }
}

/// Can `exec`'s idle check ever apply to this block? Only a pure prefix that ends with a
/// branch able to return to the block start can be an idle loop (`k == plen && pc == e.pc`).
/// Conservative: true when unsure (dynamic or generic branches).
pub(crate) fn idle_candidate(pc: u32, pure_: bool, plen: usize, ins: &[Ins]) -> bool {
    if !pure_ || plen < 2 || plen > ins.len() {
        return pure_;
    }
    let b = &ins[plen - 2];
    if b.flags & F_BRANCH == 0 {
        return false;
    }
    match b.h {
        H::h_beq | H::h_bne | H::h_blez | H::h_bgtz | H::h_bltz | H::h_bgez | H::h_bltzal | H::h_bgezal | H::h_beql
        | H::h_bnel | H::h_blezl | H::h_bgtzl | H::h_bltzl | H::h_bgezl | H::h_j | H::h_jal => b.imm == pc,
        _ => true,
    }
}

/// The block's instruction words are still in RAM at physical page `p` (of the block).
pub(crate) fn same_code(bus: &Bus, p: u32, ins: &[Ins]) -> bool {
    let base = (p & !0xFFF) as usize;
    ins.iter().all(|i| {
        let p = base + (i.pc & 0xFFF) as usize;
        bus.ram.get(p..p + 4).is_some_and(|b| u32::from_le_bytes(b.try_into().unwrap()) == i.op)
    })
}

#[cfg(test)]
mod tests {
    use super::super::cop0::{CAUSE, CAUSE_BD, EPC, ST_BEV};
    use super::*;

    const BASE: u32 = 0x8000_1000;
    fn i(opc: u32, rs: u32, rt: u32, imm: i32) -> u32 {
        (opc << 26) | (rs << 21) | (rt << 16) | (imm as u32 & 0xFFFF)
    }
    fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
        i(0x09, rs, rt, imm)
    }
    fn sw(rt: u32, off: i32, base: u32) -> u32 {
        i(0x2B, base, rt, off)
    }
    fn j(t: u32) -> u32 {
        (2 << 26) | ((t >> 2) & 0x03FF_FFFF)
    }

    fn setup(prog: &[u32]) -> (Ee, Bus) {
        let mut ee = Ee::new();
        let mut bus = Bus::new();
        bus.mmu.install_flat();
        for (k, w) in prog.iter().enumerate() {
            bus.write32(BASE + 4 * k as u32, *w);
        }
        ee.cop0[STATUS] = 0;
        ee.set_pc(BASE);
        (ee, bus)
    }

    /// Run blocks until `pc == end` (at most `n` calls).
    fn run_to(ee: &mut Ee, bus: &mut Bus, end: u32, n: usize) {
        for _ in 0..n {
            if ee.pc == end {
                return;
            }
            let c = ee.run(bus, u64::MAX, u64::MAX, 0);
            bus.sched.advance(c as u64);
        }
    }

    #[test]
    fn store_then_execute_next_instruction() {
        // sw r2, 8(r1) overwrites the instruction two words later, inside the same block.
        let (mut ee, mut bus) = setup(&[sw(2, 8, 1), 0, addiu(3, 0, 1), addiu(4, 0, 9), j(BASE + 16), 0]);
        ee.gpr[1] = BASE as u128;
        ee.gpr[2] = addiu(3, 0, 7) as u128;
        run_to(&mut ee, &mut bus, BASE + 16, 10);
        assert_eq!(ee.gpr[3], 7, "the overwritten instruction executed in its new form");
        assert_eq!(ee.gpr[4], 9);
        assert!(ee.stats.blocks >= 2, "store into decoded code ended the block");
    }

    #[test]
    fn external_overwrite_and_same_page_data_writes() {
        // loop: addiu r3, r3, 1 ; addiu r5, r5, 1 ; bne r5, r6, loop ; nop ; j self ; nop
        let prog = [addiu(3, 3, 1), addiu(5, 5, 1), i(0x05, 5, 6, -3), 0, j(BASE + 16), 0];
        let (mut ee, mut bus) = setup(&prog);
        ee.gpr[6] = 4;
        run_to(&mut ee, &mut bus, BASE + 16, 100);
        assert_eq!(ee.gpr[3], 4);
        // A data write into the same page: blocks are re-validated, not re-decoded.
        let decoded = ee.stats.decoded;
        bus.write32(BASE + 0x800, 0x1234);
        ee.set_pc(BASE);
        ee.gpr[5] = 0;
        run_to(&mut ee, &mut bus, BASE + 16, 100);
        assert_eq!(ee.gpr[3], 8);
        assert_eq!(ee.stats.decoded, decoded);
        assert!(ee.stats.revalidated > 0);
        // Overwrite an instruction from outside (as a loader would): new behaviour.
        bus.write32(BASE, addiu(3, 3, 100));
        ee.set_pc(BASE);
        ee.gpr[5] = 0;
        run_to(&mut ee, &mut bus, BASE + 16, 100);
        assert_eq!(ee.gpr[3], 408);
        // DMA-style writes (no CPU store) invalidate too.
        let w = addiu(3, 3, 1000).to_le_bytes();
        bus.ram[0x1000..0x1004].copy_from_slice(&w);
        bus.code.note_write_range(0x1000, 16);
        ee.set_pc(BASE);
        ee.gpr[5] = 0;
        run_to(&mut ee, &mut bus, BASE + 16, 100);
        assert_eq!(ee.gpr[3], 4408);
    }

    #[test]
    fn exceptions_inside_blocks() {
        // Faulting load in a delay slot: EPC = branch, BD set.
        let (mut ee, mut bus) = setup(&[i(0x04, 0, 0, 4), i(0x23, 1, 3, 2)]);
        ee.gpr[1] = 0x2000;
        ee.cop0[STATUS] = ST_BEV;
        let c = ee.run(&mut bus, u64::MAX, u64::MAX, 0);
        assert_eq!(c, 1 + 4);
        assert_eq!(ee.pc, 0xBFC0_0380);
        assert_eq!(ee.cop0[EPC], BASE);
        assert!(ee.cop0[CAUSE] & CAUSE_BD != 0);
        // Misaligned load in the middle of a block: EPC = the load, earlier work done.
        let (mut ee, mut bus) = setup(&[addiu(2, 0, 5), i(0x23, 1, 3, 2), addiu(4, 0, 1)]);
        ee.gpr[1] = 0x2000;
        let c = ee.run(&mut bus, u64::MAX, u64::MAX, 0);
        assert_eq!(c, 1 + 4);
        assert_eq!(ee.gpr[2], 5);
        assert_eq!(ee.gpr[4], 0);
        assert_eq!(ee.cop0[EPC], BASE + 4);
        assert_eq!(ee.cop0[CAUSE] & CAUSE_BD, 0);
        assert_eq!(ee.pc, 0x8000_0180);
        assert_eq!(ee.cop0[COUNT], 5);
    }

    #[test]
    fn limit_stops_between_branch_and_delay_slot() {
        // addiu ; beq (taken) ; delay addiu ; ... target
        let prog = [addiu(2, 0, 1), i(0x04, 0, 0, 2), addiu(3, 0, 2), addiu(4, 0, 3), addiu(5, 0, 4)];
        let (mut ee, mut bus) = setup(&prog);
        let c = ee.run(&mut bus, 2, u64::MAX, 0);
        assert_eq!(c, 2);
        assert!(ee.branch_pending && ee.pc == BASE + 8 && ee.next_pc == BASE + 16);
        bus.sched.advance(2);
        // The delay slot runs through `step`, then execution continues at the target.
        let c = ee.run(&mut bus, u64::MAX, u64::MAX, 0);
        bus.sched.advance(c as u64);
        assert!(ee.in_delay_slot && ee.pc == BASE + 16 && ee.gpr[3] == 2);
        let c = ee.run(&mut bus, u64::MAX, 1, 0);
        bus.sched.advance(c as u64);
        assert_eq!((ee.gpr[4], ee.gpr[5]), (0, 4));
    }

    /// Counting delay loops (all branch kinds, increment before / in the delay slot, wrap
    /// and never-ending cases) are fast-forwarded and end in the same state as `step`.
    #[test]
    fn counting_loops_skip_exactly() {
        let mut skipped = 0;
        let starts: [u64; 7] = [0, 1, 5, 1000, 0x7FFF_FFF0, 0xFFFF_FFFF_8000_0005, 0xFFFF_FFFF_FFFF_FFFE];
        for kind in 0..6u32 {
            for &d in &[-1i32, 1, -3, 2] {
                for pre in [true, false] {
                    for &c0 in &starts {
                        let br = match kind {
                            0 => i(0x05, 2, 3, -0), // bne v0, v1
                            1 => i(0x07, 2, 0, 0),  // bgtz
                            2 => i(0x01, 2, 1, 0),  // bgez
                            3 => i(0x01, 2, 0, 0),  // bltz
                            4 => i(0x06, 2, 0, 0),  // blez
                            _ => i(0x05, 3, 2, 0),  // bne v1, v0
                        };
                        let inc = addiu(2, 2, d);
                        // BASE: nop; [inc]; nop; branch -> BASE; [inc | nop]; then park.
                        let off = if pre { -4 } else { -3 };
                        let mut prog = vec![0];
                        if pre {
                            prog.push(inc);
                        }
                        prog.push(0);
                        prog.push((br & !0xFFFF) | ((off as u32) & 0xFFFF));
                        prog.push(if pre { 0 } else { inc });
                        let park = BASE + 4 * prog.len() as u32;
                        prog.push(j(park));
                        prog.push(0);
                        let mk = || {
                            let (mut ee, bus) = setup(&prog);
                            ee.gpr[2] = c0 as u128;
                            ee.gpr[3] = 7;
                            (ee, bus)
                        };
                        const C: u64 = 300_000;
                        let (mut a, mut ab) = mk();
                        while ab.sched.now() < C {
                            let c = a.step(&mut ab);
                            ab.sched.advance(c as u64);
                        }
                        let (mut b, mut bb) = mk();
                        while bb.sched.now() < C {
                            let c = b.run(&mut bb, C, u64::MAX, u64::MAX);
                            bb.sched.advance(c as u64);
                        }
                        let ctx = format!("kind {kind} d {d} pre {pre} c0 {c0:x}");
                        assert_eq!(ab.sched.now(), bb.sched.now(), "{ctx}");
                        assert_eq!((a.pc, a.gpr, a.cop0[COUNT]), (b.pc, b.gpr, b.cop0[COUNT]), "{ctx}");
                        skipped += b.stats.idle_cycles;
                    }
                }
            }
        }
        assert!(skipped > 1_000_000, "{skipped}");
    }

    /// Count polling waits are fast-forwarded and end in the same state as `step`.
    #[test]
    fn count_wait_skip_exactly() {
        let mut skipped = 0;
        for &(s, b) in &[(0u64, 50_000u64), (0, 3), (100, 100_000), (0xFFFF_FFFF_FFFF_FF00, 70_000), (5, 0x9000_0000), (0, 0)] {
            for nops in 0..3 {
                let mfc0 = (0x10 << 26) | (2 << 16) | (9 << 11);
                let subu = (2 << 21) | (3 << 16) | (2 << 11) | 0x23;
                let sltu = (2 << 21) | (4 << 16) | (2 << 11) | 0x2B;
                let mut prog = vec![mfc0, subu, sltu];
                prog.extend(std::iter::repeat(0).take(nops));
                let off = -(prog.len() as i32) - 1;
                prog.push(i(0x05, 2, 0, off));
                prog.push(0);
                let park = BASE + 4 * prog.len() as u32;
                prog.push(j(park));
                prog.push(0);
                let mk = || {
                    let (mut ee, bus) = setup(&prog);
                    ee.gpr[3] = s as u128;
                    ee.gpr[4] = b as u128;
                    ee.cop0[COUNT] = 17;
                    (ee, bus)
                };
                const C: u64 = 200_000;
                let (mut a, mut ab) = mk();
                while ab.sched.now() < C {
                    let c = a.step(&mut ab);
                    ab.sched.advance(c as u64);
                }
                let (mut b2, mut bb) = mk();
                while bb.sched.now() < C {
                    let c = b2.run(&mut bb, C, u64::MAX, u64::MAX);
                    bb.sched.advance(c as u64);
                }
                let ctx = format!("s {s:x} b {b:x} nops {nops}");
                assert_eq!(ab.sched.now(), bb.sched.now(), "{ctx}");
                assert_eq!((a.pc, a.gpr, a.cop0[COUNT]), (b2.pc, b2.gpr, b2.cop0[COUNT]), "{ctx}");
                skipped += b2.stats.idle_cycles;
            }
        }
        assert!(skipped > 100_000, "{skipped}");
    }

    /// Multi-block polling loops (a call per iteration) are skipped when an iteration is a
    /// fixed point, and run normally when it is not (Count read, memory changing); either
    /// way the result matches `step`.
    #[test]
    fn polling_loop_probe_exact() {
        let jal = |t: u32| (3 << 26) | ((t >> 2) & 0x03FF_FFFF);
        let jr_ra = (31 << 21) | 8;
        let f = BASE + 0x40;
        // (body of F, expected skip)
        let bodies: [(&[u32], bool); 4] = [
            (&[i(0x23, 0, 2, 0x2000)], true),                                  // lw v0
            (&[i(0x2B, 0, 0, 0x2004), i(0x23, 0, 2, 0x2000)], true),           // sw zero (same value); lw v0
            (&[(0x10 << 26) | (8 << 16) | (9 << 11), (8 << 21) | (4 << 16) | (2 << 11) | 0x2B, i(0x0E, 2, 2, 1)], false), // Count wait
            (&[i(0x23, 0, 9, 0x2008), addiu(9, 9, 1), i(0x2B, 0, 9, 0x2008), i(0x23, 0, 2, 0x2000)], false), // counter in memory
        ];
        for (body, expect_skip) in bodies {
            let mut prog = vec![0u32; 0x20];
            prog[0] = jal(f);
            prog[2] = i(0x04, 2, 0, -3); // beq v0, zero, BASE
            prog[4] = j(BASE + 0x10);
            for (k, w) in body.iter().enumerate() {
                prog[0x10 + k] = *w;
            }
            prog[0x10 + body.len()] = jr_ra;
            let mk = || {
                let (mut ee, bus) = setup(&prog);
                ee.gpr[4] = 300_000;
                (ee, bus)
            };
            const C: u64 = 400_000;
            let (mut a, mut ab) = mk();
            while ab.sched.now() < C {
                let c = a.step(&mut ab);
                ab.sched.advance(c as u64);
            }
            let (mut b, mut bb) = mk();
            while bb.sched.now() < C {
                let c = b.run(&mut bb, C, u64::MAX, u64::MAX);
                bb.sched.advance(c as u64);
            }
            assert_eq!(ab.sched.now(), bb.sched.now());
            assert_eq!((a.pc, a.gpr, a.cop0[COUNT]), (b.pc, b.gpr, b.cop0[COUNT]), "{body:x?}");
            assert_eq!(ab.ram[0x2000..0x2010], bb.ram[0x2000..0x2010]);
            assert_eq!(b.stats.loop_skips > 0, expect_skip, "{body:x?} {:?}", b.stats.loop_skips);
        }
    }

    /// Differential fuzz: random programs (ALU, mult/div, HI/LO, loads/stores incl. unaligned
    /// and faulting ones, all branch kinds with delay slots, J/JAL) run through `step` and
    /// through the block engine must end in identical states at the same cycle.
    #[test]
    fn fuzz_block_vs_step() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const DATA: u32 = 0x8002_0000;
        const N: u32 = 96;
        let handler = [
            (0x10 << 26) | (26 << 16) | (14 << 11),            // mfc0 k0, EPC
            addiu(26, 26, 4),                                  // skip the faulting instruction
            (0x10 << 26) | (4 << 21) | (26 << 16) | (14 << 11), // mtc0 k0, EPC
            (0x10 << 26) | (0x10 << 21) | 0x18,                // eret
        ];
        let mut total_blocks = 0;
        for round in 0..1000 {
            let mut prog = Vec::new();
            for k in 0..N {
                let r = rnd();
                let rd = 3 + (r >> 8) as u32 % 29; // never r0/r1/r2
                let rs = (r >> 16) as u32 % 32;
                let rt = (r >> 24) as u32 % 32;
                let imm = (r >> 32) as i32 as i16 as i32;
                let w = match r % 8 {
                    0 | 1 => {
                        const F: [u32; 37] = [
                            0x00, 0x02, 0x03, 0x04, 0x06, 0x07, 0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14, 0x16,
                            0x17, 0x18, 0x19, 0x1A, 0x1B, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2A,
                            0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x38, 0x3A, 0x3B, 0x3C,
                        ];
                        let f = F[(r >> 40) as usize % F.len()];
                        (rs << 21) | (rt << 16) | (rd << 11) | (((r >> 48) as u32 & 31) << 6) | f
                    }
                    2 | 3 => {
                        const O: [u32; 11] = [0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x18, 0x19, 0x0F];
                        i(O[(r >> 40) as usize % O.len()], rs, rd, imm)
                    }
                    4 => {
                        // loads relative to r1 (data), some unaligned / faulting
                        const O: [u32; 13] = [0x20, 0x21, 0x23, 0x24, 0x25, 0x27, 0x37, 0x1E, 0x31, 0x1A, 0x1B, 0x22, 0x26];
                        i(O[(r >> 40) as usize % O.len()], 1, rd, (imm & 0xFF) as i32)
                    }
                    5 => {
                        const O: [u32; 10] = [0x28, 0x29, 0x2B, 0x3F, 0x1F, 0x39, 0x2A, 0x2E, 0x2C, 0x2D];
                        i(O[(r >> 40) as usize % O.len()], 1, rt, (imm & 0xFF) as i32)
                    }
                    6 => {
                        // branch within the program (target = any instruction)
                        let t = (r >> 40) as u32 % N;
                        let off = t as i32 - (k as i32 + 1);
                        match (r >> 52) % 12 {
                            0 => i(0x04, rs, rt, off),
                            1 => i(0x05, rs, rt, off),
                            2 => i(0x06, rs, 0, off),
                            3 => i(0x07, rs, 0, off),
                            4 => i(0x14, rs, rt, off),
                            5 => i(0x15, rs, rt, off),
                            6 => i(0x16, rs, 0, off),
                            7 => i(0x17, rs, 0, off),
                            8 => i(1, rs, [0, 1, 2, 3][(r >> 60) as usize % 4], off),
                            9 => i(1, rs, [0x10, 0x11, 0x12, 0x13][(r >> 60) as usize % 4], off),
                            10 => j(BASE + 4 * t),
                            _ => (3 << 26) | (((BASE + 4 * t) >> 2) & 0x03FF_FFFF),
                        }
                    }
                    7 => {
                        // coprocessor / MMI ops with specialised handlers
                        let (f1, f2, f3) = (rs, rt, (r >> 44) as u32 % 32);
                        match (r >> 52) % 19 {
                            16 => (0x10 << 26) | (4 << 21) | (rt << 16) | (14 << 11), // mtc0 EPC
                            17 => (0x12 << 26) | (6 << 21) | (rt << 16) | ((1 + f3 % 15) << 11), // ctc2 vi
                            18 => (0x12 << 26) | (2 << 21) | (rd << 16) | ((f3 % 16) << 11), // cfc2
                            0 => (0x10 << 26) | (rd << 16) | (9 << 11),  // mfc0 Count
                            1 => (0x10 << 26) | (rd << 16) | (13 << 11), // mfc0 Cause
                            2 => (0x11 << 26) | (4 << 21) | (rt << 16) | (f1 << 11), // mtc1
                            3 => (0x11 << 26) | (rd << 16) | (f1 << 11),             // mfc1
                            4 => (0x11 << 26) | (0x10 << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6), // add.s
                            5 => (0x11 << 26) | (0x10 << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6) | 2, // mul.s
                            6 => (0x11 << 26) | (0x14 << 21) | (f1 << 11) | (f3 << 6) | 0x20, // cvt.s.w
                            7 => (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (0x12 << 6) | 0x09, // pand
                            8 => (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | 0x08, // paddw
                            9 => (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | 0x18, // mult1
                            10 => (0x1C << 26) | (rd << 11) | 0x10,                          // mfhi1
                            11 => (0x12 << 26) | (5 << 21) | (rt << 16) | (f1 << 11),        // qmtc2
                            12 => (0x12 << 26) | (1 << 21) | (rd << 16) | (f1 << 11),        // qmfc2
                            13 => (0x12 << 26) | (1 << 25) | (0xF << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6) | 0x28, // vadd
                            14 => i(0x36, 1, f1, (imm & 0xF0) as i32),                      // lqc2
                            _ => i(0x3E, 1, f1, (imm & 0xF0) as i32),                       // sqc2
                        }
                    }
                    _ => 0,
                };
                prog.push(w);
            }
            prog.push(j(BASE));
            prog.push(0);
            let mk = || {
                let (mut ee, mut bus) = setup(&prog);
                for (k, w) in handler.iter().enumerate() {
                    bus.write32(0x8000_0180 + 4 * k as u32, *w);
                }
                for k in 0..64 {
                    bus.write32(DATA + 4 * k, (k * 0x9E37_79B9) ^ 0xA5A5_0000);
                }
                let mut s = 0x0F0F_1234_5678u64 ^ round;
                for r in 3..32 {
                    s = s.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                    ee.gpr[r] = (s as u128) << 64 | (s >> (r % 40)) as u128;
                }
                ee.gpr[1] = DATA as u128;
                ee.hi = 0x55;
                ee.lo = 0xAA;
                (ee, bus)
            };
            const C: u64 = 4000;
            let (mut a, mut abus) = mk();
            while abus.sched.now() < C {
                let c = a.step(&mut abus);
                abus.sched.advance(c as u64);
            }
            let (mut b, mut bbus) = mk();
            while bbus.sched.now() < C {
                let c = b.run(&mut bbus, C, u64::MAX, u64::MAX);
                bbus.sched.advance(c as u64);
            }
            let ctx = format!("round {round}");
            assert_eq!(abus.sched.now(), bbus.sched.now(), "{ctx}: cycles");
            assert_eq!((a.pc, a.next_pc, a.branch_pending), (b.pc, b.next_pc, b.branch_pending), "{ctx}: pc");
            assert_eq!(a.gpr, b.gpr, "{ctx}: gpr");
            assert_eq!((a.hi, a.lo, a.fpr, a.fcr31), (b.hi, b.lo, b.fpr, b.fcr31), "{ctx}: hi/lo/fpr");
            assert_eq!((abus.vu0.vf, abus.vu0.vi), (bbus.vu0.vf, bbus.vu0.vi), "{ctx}: vu0");
            assert_eq!(a.cop0, b.cop0, "{ctx}: cop0");
            assert_eq!(&abus.ram[0x2_0000..0x2_0200], &bbus.ram[0x2_0000..0x2_0200], "{ctx}: data");
            total_blocks += b.stats.blocks;
        }
        assert!(total_blocks > 10_000, "{total_blocks}");
    }
}

/// Coverage tooling (`crate::coverage`): the block interpreter's decode of one instruction
/// word. Returns the instruction, the kind (0 plain, 1 branch, 2 terminator) and the
/// "pure" flag.
pub(crate) fn coverage_decode(op: u32, pc: u32) -> (Ins, u8, bool) {
    let d = decode(op, pc);
    let k = match d.kind {
        Kind::Plain => 0,
        Kind::Branch => 1,
        Kind::Term => 2,
    };
    let mut ins = d.ins;
    if d.kind == Kind::Branch {
        ins.flags |= F_BRANCH; // `scan` sets this for every branch kind
    }
    (ins, k, d.pure_)
}
