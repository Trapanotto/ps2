//! Emotion Engine (R5900) CPU.
//!
//! PC model: while an instruction at address A executes, `pc == A + 4` (the delay
//! slot / next instruction) and `next_pc == A + 8`. A taken branch sets
//! `next_pc = target`; a not-taken "likely" branch skips the delay slot with
//! `pc = next_pc; next_pc += 4`.

pub mod block;
pub mod cop0;
pub mod disasm;
pub mod fpu;
pub mod interpreter;
pub mod jit;
pub(crate) mod mem;
pub mod mmi;
pub mod tlb;

pub struct Ee {
    /// 128-bit general purpose registers. gpr[0] must always read 0.
    pub gpr: [u128; 32],
    pub pc: u32,
    pub next_pc: u32,
    /// HI/LO; bits 64..128 hold HI1/LO1.
    pub hi: u128,
    pub lo: u128,
    /// Shift amount register (MFSA/MTSA, QFSRV).
    pub sa: u32,
    /// COP0 registers (Status=12, Cause=13, EPC=14, Count=9, Compare=11, PRId=15, ...).
    pub cop0: [u32; 32],
    /// Performance counters PCR0 / PCR1 (PCCR itself is `cop0[25]`) and the COP0 Count value
    /// up to which they have been advanced (`cop0::pc_sync`).
    pub pcr: [u32; 2],
    pub pcr_count: u32,
    /// FPU registers as raw IEEE-754 single bit patterns.
    pub fpr: [u32; 32],
    /// FPU accumulator (raw bits).
    pub facc: u32,
    /// Float mode (`System::set_float_accurate`): false = fast (round to nearest), true =
    /// accurate (FMAC truncation and guard-bit alignment, see `crate::vu::float`).
    pub float_accurate: bool,
    /// FPU control/status register (FCR31).
    pub fcr31: u32,
    /// True while the instruction being executed sits in a branch delay slot.
    pub in_delay_slot: bool,
    /// Set by the instruction that is a branch, consumed by `step` to flag the next one.
    pub branch_pending: bool,
    /// CPU stopped (HLE Exit or fatal error).
    pub halted: bool,
    /// Address of the instruction currently (or most recently) executing; used for EPC
    /// and diagnostics.
    pub cur_pc: u32,
    /// Block executor state (see `block.rs`). Execution of the current block stops at the
    /// first instruction boundary where the cycle counter reaches `blk_limit`; handlers set
    /// it to 0 to end the block early ("soft exit").
    pub(crate) blk_limit: u64,
    /// Set together with `blk_limit = 0` when a handler already left the CPU in the exact
    /// post-instruction state (exception, likely branch not taken, control flow change).
    pub(crate) blk_hard: bool,
    /// Target of the branch/jump whose delay slot is executing in the current block.
    pub(crate) blk_target: u32,
    /// Cycle counter value up to which COP0 Count has been advanced inside a block.
    pub(crate) count_base: u64,
    /// A load inside the current block read a device register that idle detection must
    /// not assume constant.
    pub(crate) io_impure: bool,
    /// Set with a hard exit whose state is complete and that does not affect interrupts or
    /// the schedule (not-taken likely branch): `run` may keep chaining.
    pub(crate) blk_cont: bool,
    /// Polling-loop probe (see `block::Probe`) and whether it is active.
    pub(crate) probe: Option<Box<block::Probe>>,
    pub(crate) probing: bool,
    /// The EE accessed SIF registers: the run loop should catch the IOP up now.
    pub iop_sync: bool,
    /// Maximum instructions per predecoded block; 0 disables block execution (`run` then
    /// falls back to `step`).
    pub block_max: usize,
    /// Enable idle-loop fast-forwarding in `run`.
    pub idle_skip: bool,
    /// Decoded block cache (allocated on first use).
    pub(crate) blocks: block::BlockCache,
    /// Statistics: blocks executed / instructions run through blocks / idle skips / cycles
    /// skipped.
    pub stats: block::Stats,
    /// Diagnostics: per block start pc, (executions, cycles, host TSC ticks incl. device work). `None` (default) disables it.
    pub hot: Option<Box<std::collections::HashMap<u32, (u64, u64, u64)>>>,
    /// Diagnostics: publish each block's pc in `block::PROF_PC`.
    pub sample: bool,
    /// Diagnostics: instructions (opcode word) that ended a block with a hard exit.
    pub hard_hist: Option<Box<std::collections::HashMap<u32, u64>>>,
    /// Diagnostics: I/O store addresses (each ends the block chain).
    pub io_hist: Option<Box<std::collections::HashMap<u32, u64>>>,
    /// JIT state (`jit`); `jit.enabled` switches compiled execution on.
    pub jit: jit::JitState,
    /// Exit information written by JIT-compiled code.
    pub(crate) jio: jit::JitIo,
    /// PC trap for the fast-boot hook (`crate::fastboot`): block execution stops before the
    /// first block whose start pc lies in `trap_lo .. trap_lo + trap_len` (0: off).
    pub trap_lo: u32,
    pub trap_len: u32,
}

impl Default for Ee {
    fn default() -> Self {
        Self::new()
    }
}

impl Ee {
    pub fn new() -> Self {
        let mut ee = Self {
            gpr: [0; 32],
            pc: 0,
            next_pc: 0,
            hi: 0,
            lo: 0,
            sa: 0,
            cop0: [0; 32],
            pcr: [0; 2],
            pcr_count: 0,
            fpr: [0; 32],
            facc: 0,
            fcr31: 0,
            float_accurate: false,
            in_delay_slot: false,
            branch_pending: false,
            halted: false,
            cur_pc: 0,
            blk_limit: 0,
            blk_hard: false,
            blk_target: 0,
            count_base: 0,
            io_impure: false,
            blk_cont: false,
            probe: None,
            probing: false,
            iop_sync: false,
            block_max: block::DEFAULT_BLOCK_MAX,
            idle_skip: true,
            blocks: block::BlockCache::default(),
            stats: block::Stats::default(),
            hot: None,
            sample: false,
            hard_hist: None,
            io_hist: None,
            jit: jit::JitState::default(),
            jio: jit::JitIo::default(),
            trap_lo: 0,
            trap_len: 0,
        };
        ee.reset();
        ee
    }

    /// Jump with no delay slot (used by boot code, exceptions, HLE).
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc;
        self.next_pc = pc.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_pending = false;
    }

    /// Conditional PC-relative branch helper, to be called while executing the branch
    /// instruction (see PC model above). `offset` is the sign-extended 16-bit immediate.
    #[inline]
    pub fn branch(&mut self, taken: bool, offset: i16, likely: bool) {
        if taken {
            self.next_pc = self.pc.wrapping_add(((offset as i32) << 2) as u32);
            self.branch_pending = true;
        } else if likely {
            self.pc = self.next_pc;
            self.next_pc = self.next_pc.wrapping_add(4);
        } else {
            // Not taken: the following instruction is still architecturally a delay slot.
            self.branch_pending = true;
        }
    }
}
