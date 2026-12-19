//! Vector units VU0 / VU1 and the EE COP2 (VU0 macro mode) interface.
//!
//! # Layout
//! * `float`  – PS2 float conventions (no NaN/Inf/denormals, clamping, MAC flag bits).
//! * `upper`  – upper (FMAC) instructions; pure: they return their effects.
//! * `lower`  – lower instructions (integer, load/store, FDIV, EFU, branches, XGKICK).
//! * `micro`  – micro mode interpreter (`run`), pipelines and stalls.
//! * `cop2`   – EE side: QMFC2/QMTC2/CFC2/CTC2/BC2x, VU0 macro instructions, LQC2/SQC2.
//!
//! # Fields set by other devices
//! * `top` / `itop`: VIF TOPS/ITOPS values read by `XTOP` / `XITOP`. The VIF sets them before
//!   calling [`run`] (VIF1 double-buffer TOP, VIF0/VIF1 ITOP).
//! * `code` / `data`: micro and data memory (mapped on the EE bus, written by VIF MPG/UNPACK).
//!
//! # Execution model
//! Run-to-completion: [`run`] executes until the E-bit program end (or the D/T bit when
//! enabled in FBRST, or a cap of [`MAX_INSTRUCTIONS`]) and returns with the unit stopped,
//! so [`is_running`] is false afterwards. `cycles` counts executed VU cycles (including
//! stalls) and also serves as the time base of the pipelines.
//!
//! Micro mode pipelines: VF results (upper and lower) become readable 4 cycles after issue
//! (reads stall), MAC/status/clip flags become visible to flag-reading instructions 4 cycles
//! (instructions) after issue, Q after DIV/SQRT 7 and RSQRT 13 cycles, P after the EFU
//! latency. At the end of a program every pipeline is flushed. Macro mode applies all
//! results immediately.

mod cop2;
pub(crate) mod float;
pub mod jit;
mod lower;
mod micro;
mod upper;

#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use crate::bus::Bus;
use crate::ee::Ee;

pub use cop2::{lqc2, sqc2};

/// Instruction cap of one `run` call (protects against programs that never end).
pub const MAX_INSTRUCTIONS: u64 = 1_000_000;

/// Value of VF00 (0, 0, 0, 1.0).
pub(crate) const VF0: [u32; 4] = [0, 0, 0, 0x3F80_0000];

/// A pending flag update (micro mode flag pipeline).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlagEntry {
    pub ready: u64,
    pub mac: Option<u16>,
    /// 6-bit CLIP judgement shifted into the clip flag register.
    pub clip: Option<u32>,
}

pub struct Vu {
    /// 0 = VU0, 1 = VU1.
    pub id: u8,
    /// Micro program memory (VU0: 4 KiB, VU1: 16 KiB).
    pub code: Vec<u8>,
    /// Data memory (VU0: 4 KiB, VU1: 16 KiB).
    pub data: Vec<u8>,

    /// VF00..VF31 as raw float bits, components x, y, z, w.
    pub vf: [[u32; 4]; 32],
    /// VI00..VI15 (VI00 always 0).
    pub vi: [u16; 16],
    pub acc: [u32; 4],
    pub q: u32,
    pub p: u32,
    pub i: u32,
    /// Random number register (exponent bits fixed to 0x3F8, 23-bit LFSR mantissa).
    pub r: u32,
    /// MAC flags (bits 0-3 Z, 4-7 S, 8-11 U, 12-15 O; w = lowest bit of each group).
    pub mac: u32,
    /// Status flags: Z S U O I D (bits 0-5) and their sticky copies (bits 6-11).
    pub status: u32,
    /// Clip flags (4 x 6-bit judgements, newest in bits 0-5).
    pub clip: u32,
    /// Current program counter (byte address into `code`).
    pub pc: u32,
    /// TPC: instruction index (pc / 8) where the last program stopped.
    pub tpc: u32,
    /// CMSAR0 (VU0) / CMSAR1 (VU1) as instruction index.
    pub cmsar: u16,
    /// FBRST (only meaningful on VU0; holds the DE/TE bits of both units).
    pub fbrst: u32,
    pub running: bool,
    /// Stopped by a D bit / T bit (VPU_STAT VDS / VTS).
    pub stopped_d: bool,
    pub stopped_t: bool,
    /// VIF TOP / ITOP (set by the VIF before `run`).
    pub top: u16,
    pub itop: u16,
    /// Executed VU cycles (monotonic; pipeline time base).
    pub cycles: u64,
    /// VU1: data address (bytes) of the last XGKICK.
    pub xgkick_addr: u32,

    // ---- micro mode pipeline state ----
    pub(crate) next_pc: u32,
    pub(crate) flag_pipe: VecDeque<FlagEntry>,
    /// (ready cycle, value, I/D status bits).
    pub(crate) q_pending: Option<(u64, u32, u32)>,
    pub(crate) p_pending: Option<(u64, u32)>,
    /// Cycle at which each VF register field becomes readable.
    pub(crate) vf_ready: [[u64; 4]; 32],
    /// VI register written by the previous instruction and its old value (branch hazard).
    pub(crate) vi_backup_prev: Option<(usize, u16)>,
    pub(crate) vi_backup_cur: Option<(usize, u16)>,

    /// Writes to `code` (`note_code_write`; VIF MPG, EE stores): validation of compiled code.
    pub code_gen: u64,
    /// Float mode, as `Ee::float_accurate` (set together by `System::set_float_accurate`).
    pub float_accurate: bool,
    /// Micro program recompiler (VU1).
    pub jit: jit::VuJit,
}

impl Vu {
    pub fn new(id: u8) -> Self {
        let size = if id == 0 { 0x1000 } else { 0x4000 };
        let mut vf = [[0u32; 4]; 32];
        vf[0] = VF0;
        Self {
            id,
            code: vec![0; size],
            data: vec![0; size],
            vf,
            vi: [0; 16],
            acc: [0; 4],
            q: 0,
            p: 0,
            i: 0,
            r: 0x3F80_0000,
            mac: 0,
            status: 0,
            clip: 0,
            pc: 0,
            tpc: 0,
            cmsar: 0,
            fbrst: 0,
            running: false,
            stopped_d: false,
            stopped_t: false,
            top: 0,
            itop: 0,
            cycles: 0,
            xgkick_addr: 0,
            next_pc: 8,
            flag_pipe: VecDeque::with_capacity(8),
            q_pending: None,
            p_pending: None,
            vf_ready: [[0; 4]; 32],
            vi_backup_prev: None,
            vi_backup_cur: None,
            code_gen: 0,
            float_accurate: false,
            jit: jit::VuJit::default(),
        }
    }

    /// FBRST reset of this unit: stop it and drop in-flight pipeline state.
    pub fn reset(&mut self) {
        self.running = false;
        self.stopped_d = false;
        self.stopped_t = false;
        self.flag_pipe.clear();
        self.q_pending = None;
        self.p_pending = None;
        self.vf_ready = [[0; 4]; 32];
        self.vi_backup_prev = None;
        self.vi_backup_cur = None;
        self.pc = 0;
        self.next_pc = 8;
        self.tpc = 0;
    }

    #[inline]
    pub(crate) fn mem_mask(&self) -> usize {
        self.data.len() - 1
    }
}

/// Disjoint borrows of the devices a VU touches while executing.
pub(crate) struct Ctx<'a> {
    /// The other VU (VU0 reaches VU1's registers through data addresses 0x4000-0x43FF).
    pub other: &'a mut Vu,
    pub gs: &'a mut crate::gs::Gs,
    /// Macro mode (COP2): results are applied immediately.
    pub macro_mode: bool,
    pub kicked: bool,
}

/// EE COP2 instruction (primary opcode 0x12). Returns the EE cycle cost.
pub fn cop2(ee: &mut Ee, bus: &mut Bus, op: u32) -> u32 {
    cop2::cop2(ee, bus, op)
}

/// Start micro program execution on VU `n` at byte address `start` (already multiplied by 8)
/// and run it (MSCAL / VCALLMS). `start == None` continues from the current PC (MSCNT).
pub fn run(bus: &mut Bus, n: usize, start: Option<u32>) {
    micro::run(bus, n, start)
}

/// True while VU `n` is executing a micro program (for VPU_STAT / VIF stalls).
pub fn is_running(bus: &Bus, n: usize) -> bool {
    if n == 0 {
        bus.vu0.running
    } else {
        bus.vu1.running
    }
}
