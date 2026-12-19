//! Top-level machine: run loop and event dispatch.
//!
//! # Run-loop contract: cycle-counted, block-synchronised
//!
//! Time is counted in EE cycles (`bus.sched.now()`); every EE instruction has a cost
//! (`ee::interpreter::cost`). The EE runs predecoded blocks (`ee::block`, up to
//! `Ee::block_max` = 64 instructions plus a delay slot) instead of single instructions:
//!
//! * (a) **Exact clock at I/O.** Block handlers carry the cycle counter in a register and
//!   store it into the scheduler before every access that is not plain RAM / scratchpad /
//!   ROM, so timers, GS, DMAC, SIF ... see exactly the cycle `step` would show.
//! * (b) **Events and interrupts.** `run_slice` passes the next event timestamp as the
//!   block's limit; a block stops at the first instruction boundary at or after it (and at
//!   the cycle where COP0 Count reaches Compare while that interrupt is enabled), which is
//!   exactly where the per-instruction loop would stop. Interrupts are checked before every
//!   block. Every instruction that can change the schedule or the interrupt state ends its
//!   block immediately (device-register writes, MTC0 Count / Compare / Status / Cause, EI,
//!   DI, ERET, SYSCALL, BREAK, CTC2 FBRST / CMSAR1, VCALLMS[R], stores into decoded code), so
//!   the next interrupt check happens at the same instruction boundary as with `step`. (MTC0
//!   to other COP0 registers and other CTC2 writes cannot change the interrupt state and do
//!   not end the block.)
//!   Bound: an event or EE-side interrupt is delivered 0 cycles later than with `step`
//!   (with the IOP disabled, block mode is bit-identical to `step`; checked by the HLE demo
//!   hash and by `tests::block_vs_step_timer_irq`). Interrupts raised by the IOP side (SIF /
//!   IOP-DMA completion via EE DMAC/INTC) are seen at the next block boundary after the IOP
//!   batch that raised them, i.e. at most `IOP_QUANTUM` + one block (<= 64 instructions)
//!   after the IOP instruction responsible.
//! * (c) **COP0 Count** is advanced before every instruction executed through the generic
//!   interpreter (that includes every MFC0/MTC0) and at the end of every block, so it reads
//!   cycle-exact.
//! * (d) **Exceptions** inside a block set EPC/BD/Cause from the faulting instruction's own
//!   address and delay-slot flag, exactly as `step` does, and end the block.
//!
//! # IOP interleaving
//!
//! The IOP (1/8 of the EE clock) is batched: after each EE block its debt grows by the
//! block's cycles and once it reaches `IOP_QUANTUM` (512 EE = 64 IOP cycles) the IOP runs
//! `IopCpu::run(debt / 8)`. The IOP is therefore at most `IOP_QUANTUM` + one EE block behind
//! the EE and never more than one IOP instruction ahead. It is caught up exactly (to within
//! one IOP instruction) before scheduler events are dispatched, and immediately after any EE
//! block that touched SIF registers (`Ee::iop_sync`; the access itself sees IOP state at most
//! one quantum old). While catching up, the IOP sees `sched.now()` = the EE's clock (up to
//! one quantum ahead of its own position).
//!
//! **Parked IOP** (`EeMode::Block` only): once the IOP has verified an idle loop (a full
//! iteration that changed no register), it is remembered (`IopCpu::idle_period`) and the
//! IOP is fast-forwarded in whole iterations without executing anything while nothing it
//! can observe changes (`Bus::iop_epoch`, bumped by every scheduler event and every IOP
//! device write; the IOP interrupt line). While it is parked the EE is not stopped every
//! quantum (its budget is unlimited up to the next event or EE SIF access), and the IOP
//! debt is paid in whole idle iterations, so the IOP can be up to one idle-loop iteration
//! (rounded up) ahead of the EE. An EE SIF register access still ends the EE block and
//! syncs the IOP before the next block.
//!
//! # Idle loops
//!
//! A block that is a "pure" loop body (only ALU ops, loads and branches; no stores, no
//! generic instructions, at most 8 written registers) and that branches back to its own
//! start, reads no time-dependent or side-effecting device register (EE timers, RDRAM init,
//! unclaimed I/O), and leaves all registers it writes unchanged, is a fixed point: nothing
//! can change until a scheduler event, Count = Compare, or IOP activity. `Ee::run` then
//! fast-forwards whole iterations up to just before the stop point (the final iteration runs
//! normally and stops at the same instruction boundary as stepping), which keeps the cycle
//! count identical. With the IOP enabled, a skip covers at most `IOP_QUANTUM` cycles; the
//! IOP then runs and the loop is re-verified by executing one real iteration. The HLE kernel
//! idle loop keeps its own direct skip (a special case of the same rule). Pure self-loops
//! that change a register on 8 consecutive iterations (counting loops) stop being checked.
//! Polled device registers treated as constant: GS privileged, INTC, DMAC, SIF, GIF/VIF.
//!
//! Further fixed-point skips (all `EeMode::Block` only; same stop rules, never past the
//! stop point, the last iteration always runs for real):
//! * **Counting delay loops** (`block::CountLoop`: only NOPs, one `addiu c, c, d` and a
//!   self-loop branch on `c`, against zero or `rt`): the remaining iterations are computed
//!   and `c` is set to its value after the skipped ones.
//! * **Count polling waits** (`block::CountWait`: `mfc0 x, Count; subu y, x, s; sltu z, y,
//!   b; nops; bne z, zero`): skipped up to the last iteration that still sees `Count - s <
//!   b`, with x / y / z set as that iteration leaves them.
//! * **Multi-block polling loops** (`block::Probe`): a loop head entered by a backward
//!   branch is snapshotted (all GPRs, HI/LO, SA, FPU, COP0 except Count); if the CPU comes
//!   back to it within `PARK_MAX` cycles with identical state, no memory changed (stores of
//!   the same value are allowed), no device register with side effects was touched, Count
//!   and VU0 were not used, and nothing external happened (`Bus::iop_epoch`, DMA into RAM),
//!   one iteration is a fixed point and further whole iterations are skipped. Covers loops
//!   that call functions and make syscalls (e.g. the BIOS SIF polling loop).
//!
//! A plain self-loop block (no pattern above) keeps iterating inside `exec` instead of
//! returning to the chain loop; this changes no timing (same stop checks).
//!
//! `EeMode::Step` is the reference per-instruction loop; `EeMode::BlockExact` runs every
//! instruction through the block handlers but stops after each one and interleaves the IOP
//! per instruction, and must reproduce `Step` bit for bit (`examples/bios.rs --mode exact
//! --hash`).

use crate::bus::Bus;
use crate::ee::Ee;
use crate::iop::cpu::IopCpu;
use crate::iop::{self, EE_CYCLES_PER_IOP_CYCLE};
use crate::{sif, vif};
use crate::scheduler::Event;
use crate::{dmac, elf, hle, intc};

/// EE core clock in Hz.
pub const EE_CLOCK: u64 = 294_912_000;
/// EE cycles per NTSC scanline (294.912 MHz / 15734.26 Hz).
pub const CYCLES_PER_SCANLINE: u64 = 18_743;
/// Scanlines per NTSC field.
pub const SCANLINES_PER_FIELD: u32 = 262;
/// First scanline of vertical blanking.
pub const VBLANK_START_LINE: u32 = 240;
/// Maximum IOP lag in EE cycles before the batched IOP runs (64 IOP cycles).
pub const IOP_QUANTUM: i64 = 512;

/// How `run_slice` drives the EE (see the module docs).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EeMode {
    /// Reference: `Ee::step` per instruction, IOP interleaved per instruction.
    Step,
    /// Block handlers, but stop after every instruction; IOP per instruction. Must be
    /// bit-identical to `Step`.
    BlockExact,
    /// Predecoded blocks, batched IOP, idle-loop skipping (default).
    Block,
}

/// Optional run-loop profile (native builds only; on wasm32 only the counters work).
#[derive(Default, Clone, Debug)]
pub struct SysProf {
    pub enabled: bool,
    /// Wall-clock ns spent in `Ee::run`/`step` (includes device work triggered by EE stores,
    /// e.g. VIF1/GIF DMA), in `IopCpu::run`, and in event handlers.
    pub ns_ee: u64,
    pub ns_iop: u64,
    pub ns_ev: u64,
    /// EE run calls, IOP catch-up calls, events by kind (`Event` discriminant order).
    pub ee_calls: u64,
    pub iop_calls: u64,
    pub events: [u64; 12],
}

#[cfg(not(target_arch = "wasm32"))]
type Stamp = Option<std::time::Instant>;
#[cfg(target_arch = "wasm32")]
type Stamp = ();

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn stamp(on: bool) -> Stamp {
    if on { Some(std::time::Instant::now()) } else { None }
}
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn stamp(_on: bool) -> Stamp {}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn lap(t: Stamp, acc: &mut u64) {
    if let Some(t) = t {
        *acc += t.elapsed().as_nanos() as u64;
    }
}
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn lap(_t: Stamp, _acc: &mut u64) {}

/// Run-loop phase published for an external sampling profiler when `SysProf::enabled`.
pub static PROF_PHASE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
pub const PH_OTHER: u32 = 0;
pub const PH_EE: u32 = 1;
pub const PH_IOP: u32 = 2;
pub const PH_EV: u32 = 3;
pub const PH_DISPLAY: u32 = 4;

fn event_index(ev: Event) -> usize {
    match ev {
        Event::HBlank => 0,
        Event::Timer(_) => 1,
        Event::Dmac(_) => 2,
        Event::Hle(_) => 3,
        Event::IopTimer(_) => 4,
        Event::IopDma(_) => 5,
        Event::Sif(_) => 6,
        Event::Cdvd(_) => 7,
        Event::Spu2(_) => 8,
        Event::Sio2(_) => 9,
        Event::Vif(_) => 10,
        Event::Ipu => 11,
    }
}

pub struct System {
    pub ee: Ee,
    pub iop: IopCpu,
    /// EE cycles the IOP still has to catch up with (may go negative).
    iop_debt: i64,
    /// The IOP only runs when a BIOS is booted (not in HLE ELF mode).
    pub iop_enabled: bool,
    pub ee_mode: EeMode,
    pub bus: Bus,
    pub scanline: u32,
    pub frame: u64,
    /// RGBA8 output of the last completed frame.
    pub fb: Vec<u8>,
    pub fb_width: u32,
    pub fb_height: u32,
    frame_done: bool,
    pub prof: SysProf,
    /// Fast boot option and state (`crate::fastboot`; off by default).
    pub fast_boot: crate::fastboot::FastBoot,
}

impl Default for System {
    fn default() -> Self {
        Self::new()
    }
}

impl System {
    pub fn new() -> Self {
        let mut bus = Bus::new();
        bus.sched.schedule(Event::HBlank, CYCLES_PER_SCANLINE);
        Self {
            ee: Ee::new(),
            iop: IopCpu::new(),
            iop_debt: 0,
            iop_enabled: false,
            ee_mode: EeMode::Block,
            bus,
            scanline: 0,
            frame: 0,
            fb: Vec::new(),
            fb_width: 0,
            fb_height: 0,
            frame_done: false,
            prof: SysProf::default(),
            fast_boot: Default::default(),
        }
    }

    /// Load an EE ELF and boot it through the HLE kernel.
    pub fn load_elf(&mut self, data: &[u8]) -> Result<(), String> {
        let entry = elf::load(data, &mut self.bus)?;
        // The loader writes RAM directly: drop any code decoded from it.
        self.bus.code.invalidate_all();
        // `hle::boot` resets the EE: front-end JIT settings survive (as in `boot_bios`).
        let j = &self.ee.jit;
        let jit = (j.enabled, j.threshold, j.batch, j.share, j.names, j.frame_budget);
        let vu1_jit = self.bus.vu1.jit.enabled;
        let fa = self.ee.float_accurate;
        hle::boot(&mut self.ee, &mut self.bus, entry);
        self.set_float_accurate(fa);
        let n = &mut self.ee.jit;
        (n.enabled, n.threshold, n.batch, n.share, n.names, n.frame_budget) = jit;
        self.bus.vu1.jit.enabled = vu1_jit;
        Ok(())
    }

    /// Install a BIOS ROM image and cold-boot from the reset vector (no HLE).
    pub fn boot_bios(&mut self, data: &[u8]) {
        // Front-end settings survive the reset (JIT switch and tuning), and so does the disc
        // in the drive (it is in the tray at power-on).
        let j = &self.ee.jit;
        let jit = (j.enabled, j.threshold, j.batch, j.share, j.names, j.frame_budget);
        let vu1_jit = self.bus.vu1.jit.enabled;
        let disc = self.bus.iop.cdvd.disc.take();
        let timing = self.bus.iop.cdvd.timing;
        let fast_boot = self.fast_boot.enabled;
        let fa = self.ee.float_accurate;
        let debug_break = self.fast_boot.debug_break;
        let mut fresh = Self::new();
        // A split GS keeps its back end, which is reset through the stream.
        self.bus.gs.move_remote_to(&mut fresh.bus.gs);
        *self = fresh;
        let n = &mut self.ee.jit;
        (n.enabled, n.threshold, n.batch, n.share, n.names, n.frame_budget) = jit;
        self.bus.vu1.jit.enabled = vu1_jit;
        self.bus.iop.cdvd.timing = timing;
        if let Some(d) = disc {
            iop::cdvd::insert(&mut self.bus, *d, false);
        }
        self.fast_boot.enabled = fast_boot;
        self.set_float_accurate(fa);
        self.fast_boot.debug_break = debug_break;
        crate::fastboot::arm(self);
        self.bus.bios = data.to_vec();
        self.bus.bios.resize(crate::bus::BIOS_SIZE, 0);
        self.iop_enabled = true;
    }

    /// Float mode of the EE FPU and both VUs: `false` = fast (the default: host round to
    /// nearest, no adder alignment), `true` = accurate (FMAC results truncated, adder operands
    /// aligned with one guard bit; see `crate::vu::float`). The well-founded fixes (MAX/MIN,
    /// FPU flags, SQRT(-0)) apply in both modes. Changing the mode drops compiled EE and VU1
    /// code (the translators bake the mode in). Survives `boot_bios` / `load_elf`.
    pub fn set_float_accurate(&mut self, on: bool) {
        let changed = self.ee.float_accurate != on || self.bus.vu1.float_accurate != on || self.bus.vu0.float_accurate != on;
        self.ee.float_accurate = on;
        self.bus.vu0.float_accurate = on;
        self.bus.vu1.float_accurate = on;
        if changed {
            self.ee.jit.flush();
            self.bus.vu1.jit.flush();
        }
    }

    pub fn float_accurate(&self) -> bool {
        self.ee.float_accurate
    }

    /// Puts a disc into the drive. While a BIOS is running this behaves like closing the tray
    /// with the disc on it; before `boot_bios` the disc is there at power-on.
    pub fn insert_disc(&mut self, disc: crate::disc::Disc) {
        let hot = self.iop_enabled && self.bus.sched.now() > 0;
        iop::cdvd::insert(&mut self.bus, disc, hot);
    }

    /// Opens the tray and takes the disc out.
    pub fn eject_disc(&mut self) -> Option<crate::disc::Disc> {
        iop::cdvd::eject(&mut self.bus).map(|d| *d)
    }

    pub fn disc(&self) -> Option<&crate::disc::Disc> {
        self.bus.iop.cdvd.disc.as_deref()
    }

    /// Run until the scheduler's next event, then dispatch all due events.
    pub fn run_slice(&mut self) {
        let mode = self.ee_mode;
        let quantum = if mode == EeMode::Block { IOP_QUANTUM } else { EE_CYCLES_PER_IOP_CYCLE as i64 };
        let iop = self.iop_enabled;
        self.iop.lazy_idle = mode == EeMode::Block;
        loop {
            let now = self.bus.sched.now();
            let next = self.bus.sched.next_timestamp();
            if now >= next {
                break;
            }
            if self.ee.pc.wrapping_sub(self.ee.trap_lo) < self.ee.trap_len && !self.ee.branch_pending {
                crate::fastboot::hit(self);
            }
            if self.ee.halted {
                let t = self.bus.sched.next_timestamp();
                self.bus.sched.set_now(t);
                break;
            }
            // HLE idle loop (`j idle; nop`, 1 cycle per instruction, no side effects): skip
            // straight to the next event. Timing-equivalent to executing it.
            if self.bus.hle.idle && !(self.bus.int0() | self.bus.int1()) {
                let t = self.bus.sched.next_timestamp();
                let d = t - self.bus.sched.now();
                self.ee.cop0[9] = self.ee.cop0[9].wrapping_add(d as u32);
                self.bus.sched.set_now(t);
                break;
            }
            let t = stamp(self.prof.enabled);
            self.phase(PH_EE);
            let mut iop_parked = false;
            let _p = crate::sprof::enter(crate::sprof::EE_INTERP);
            let cycles = match mode {
                EeMode::Step => {
                    crate::ee::cop0::watch(&self.ee, &self.bus);
                    self.ee.step(&mut self.bus)
                }
                EeMode::BlockExact => self.ee.run(&mut self.bus, now + 1, 0, 0),
                EeMode::Block if iop => {
                    // IOP parked in a verified idle loop: nothing it can observe changes
                    // before the next event or EE I/O write, so the EE need not stop for it.
                    iop_parked = self.iop.idle_period(&self.bus).is_some();
                    let budget = if iop_parked { u64::MAX } else { (IOP_QUANTUM - self.iop_debt).max(1) as u64 };
                    self.ee.run(&mut self.bus, next, budget, budget)
                }
                EeMode::Block => self.ee.run(&mut self.bus, next, u64::MAX, u64::MAX),
            };
            drop(_p);
            lap(t, &mut self.prof.ns_ee);
            self.phase(PH_OTHER);
            self.prof.ee_calls += 1;
            self.bus.sched.advance(cycles as u64);
            if self.iop_enabled {
                self.iop_debt += cycles as i64;
                if iop_parked && self.iop_debt > 0 {
                    let n = (self.iop_debt / EE_CYCLES_PER_IOP_CYCLE as i64) as u32;
                    self.iop_debt -= self.iop.advance_idle(n) as i64 * EE_CYCLES_PER_IOP_CYCLE as i64;
                }
                if self.iop_debt >= quantum || self.ee.iop_sync {
                    self.catch_up_iop();
                }
            }
            self.ee.iop_sync = false;
        }
        // Events may touch IOP state: bring the IOP up to the EE's clock first.
        if self.iop_enabled {
            self.catch_up_iop();
        }
        while let Some((ts, ev)) = self.bus.sched.pop_due() {
            let t = stamp(self.prof.enabled);
            self.prof.events[event_index(ev)] += 1;
            self.bus.iop_epoch = self.bus.iop_epoch.wrapping_add(1);
            self.phase(PH_EV);
            let _p = crate::sprof::enter(crate::sprof::EVENT);
            self.handle_event(ts, ev);
            self.phase(PH_OTHER);
            lap(t, &mut self.prof.ns_ev);
        }
    }
    #[inline(always)]
    fn phase(&self, p: u32) {
        if self.prof.enabled {
            PROF_PHASE.store(p, core::sync::atomic::Ordering::Relaxed);
        }
    }


    /// Run the IOP for the whole EE-cycle debt (stops at the first IOP instruction boundary
    /// at or after it; the debt may become slightly negative).
    fn catch_up_iop(&mut self) {
        let n = self.iop_debt / EE_CYCLES_PER_IOP_CYCLE as i64;
        if n > 0 {
            let t = stamp(self.prof.enabled);
            self.phase(PH_IOP);
            let _p = crate::sprof::enter(crate::sprof::IOP);
            let c = self.iop.run(&mut self.bus, n as u32);
            self.phase(PH_OTHER);
            lap(t, &mut self.prof.ns_iop);
            self.prof.iop_calls += 1;
            self.iop_debt -= c as i64 * EE_CYCLES_PER_IOP_CYCLE as i64;
        }
    }

    /// 64-bit FNV-1a over the guest-visible machine state used by the determinism checks
    /// (`examples/bios.rs --hash`, `examples/bench.rs --hash`): EE RAM, IOP RAM, EE GPRs,
    /// EE pc, COP0 Count, IOP pc and the scheduler clock.
    pub fn state_hash(&self) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        eat(&self.bus.ram);
        eat(&self.bus.iop.ram);
        for g in &self.ee.gpr {
            eat(&g.to_le_bytes());
        }
        eat(&self.ee.pc.to_le_bytes());
        eat(&self.ee.cop0[9].to_le_bytes());
        eat(&self.iop.pc.to_le_bytes());
        eat(&self.bus.sched.now().to_le_bytes());
        h
    }

    /// Run until the next vertical blank start and render the display.
    pub fn run_frame(&mut self) {
        // WebGPU renderer: a slice may request a VRAM readback; then this returns early and the
        // next call continues the same frame (see gs::gpu).
        // A GS local->host transfer ends the slice; a waiting VIF1 DMA continues after it.
        // Split GS (gs::stream): a local->host transfer that waits for the back end does the
        // same unless the link can block.
        if !self.bus.gs.take_resume_any() {
            self.frame_done = false;
        }
        loop {
            crate::vif::after_slice(&mut self.bus);
            if self.frame_done {
                break;
            }
            self.run_slice();
            if self.bus.gs.must_yield() {
                return;
            }
        }
        // Compile hot EE code queued during the frame (JIT builds only).
        {
            let _p = crate::sprof::enter(crate::sprof::EE_COMPILE);
            self.ee.jit_flush_queue(&mut self.bus);
        }
        let _p = crate::sprof::enter(crate::sprof::DISPLAY);
        self.phase(PH_DISPLAY);
        let (w, h) = self.bus.gs.render_display(&mut self.fb);
        self.phase(PH_OTHER);
        self.fb_width = w;
        self.fb_height = h;
    }

    fn handle_event(&mut self, ts: u64, ev: Event) {
        match ev {
            Event::HBlank => {
                // SPU2 samples due by now (batches of 3-4; see iop/spu2/mixer.rs).
                iop::spu2::run_until(&mut self.bus, ts);
                self.scanline += 1;
                self.bus.gs.on_hblank(self.scanline);
                self.bus.timers.on_hblank(&mut self.bus.sched, &mut self.bus.intc);
                iop::timers::on_hblank(&mut self.bus);
                if self.scanline == VBLANK_START_LINE {
                    self.bus.gs.on_vblank(true);
                    self.bus.intc.raise(intc::INT_VBLANK_START);
                    self.bus.iop.intc.raise(iop::intc::INT_VBLANK_START);
                    self.frame += 1;
                    self.frame_done = true;
                } else if self.scanline == SCANLINES_PER_FIELD {
                    self.scanline = 0;
                    self.bus.gs.on_vblank(false);
                    self.bus.intc.raise(intc::INT_VBLANK_END);
                    self.bus.iop.intc.raise(iop::intc::INT_VBLANK_END);
                }
                self.bus.sync_gs_irq();
                self.bus.sched.schedule_at(Event::HBlank, ts + CYCLES_PER_SCANLINE);
                // Tell INTC when the next vblank edges arrive (see `Intc::read_at`).
                let next = ts + CYCLES_PER_SCANLINE;
                if self.scanline + 1 == VBLANK_START_LINE {
                    self.bus.intc.vblank_at[0] = next;
                } else if self.scanline + 1 == SCANLINES_PER_FIELD {
                    self.bus.intc.vblank_at[1] = next;
                }
            }
            Event::Timer(i) => self.bus.timers.on_event(i, &mut self.bus.sched, &mut self.bus.intc),
            Event::Dmac(ch) => dmac::on_event(&mut self.bus, ch),
            Event::Hle(id) => hle::on_event(&mut self.ee, &mut self.bus, id),
            Event::IopTimer(n) => iop::timers::on_event(&mut self.bus, n),
            Event::IopDma(ch) => iop::dma::on_event(&mut self.bus, ch),
            Event::Sif(id) => sif::on_event(&mut self.bus, id),
            Event::Cdvd(id) => iop::cdvd::on_event(&mut self.bus, id),
            Event::Spu2(id) => iop::spu2::on_event(&mut self.bus, id),
            Event::Sio2(id) => iop::sio2::on_event(&mut self.bus, id),
            Event::Vif(n) => vif::on_event(&mut self.bus, n),
            Event::Ipu => crate::ipu::on_event(&mut self.bus),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn i(opc: u32, rs: u32, rt: u32, imm: i32) -> u32 {
        (opc << 26) | (rs << 21) | (rt << 16) | (imm as u32 & 0xFFFF)
    }
    fn r(funct: u32, rs: u32, rt: u32, rd: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | funct
    }
    const NOP: u32 = 0;
    const ERET: u32 = (0x10 << 26) | (0x10 << 21) | 0x18;
    fn lui(rt: u32, v: u32) -> u32 {
        i(0x0F, 0, rt, v as i32)
    }
    fn ori(rt: u32, rs: u32, v: u32) -> u32 {
        i(0x0D, rs, rt, v as i32)
    }
    fn addiu(rt: u32, rs: u32, v: i32) -> u32 {
        i(0x09, rs, rt, v)
    }
    fn lw(rt: u32, off: i32, base: u32) -> u32 {
        i(0x23, base, rt, off)
    }
    fn sw(rt: u32, off: i32, base: u32) -> u32 {
        i(0x2B, base, rt, off)
    }
    fn mtc0(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
    }
    fn mfc0(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (rt << 16) | (rd << 11)
    }
    fn j(target: u32) -> u32 {
        (2 << 26) | ((target >> 2) & 0x03FF_FFFF)
    }

    const MAIN: u32 = 0x8000_1000;
    const DATA: u32 = 0x8001_0000; // +0 counter, +8 main-loop iterations, +0x100.. entry Counts
    const T0_COMP: u32 = 1000; // ticks of BUSCLK/2 -> one interrupt every 2000 EE cycles

    /// Non-HLE guest: EE timer 0 interrupt (via INTC, COP0 IP2) increments a counter in RAM
    /// and logs COP0 Count at every entry; the main loop polls the counter until it reaches
    /// 20, then parks in `j self; nop` (an idle loop).
    fn timer_guest(mode: EeMode, count_iters: bool) -> System {
        let mut sys = System::new();
        sys.bus.mmu.install_flat();
        sys.ee_mode = mode;
        let (t0, t1, t2, t3, t4, t5, s0, k0, k1) = (8, 9, 10, 11, 12, 13, 16, 26, 27);
        let handler = [
            lui(k0, 0x1000),
            ori(k0, k0, 0xF000),
            ori(k1, 0, 1 << 9),
            sw(k1, 0, k0), // INTC_STAT: ack TIMER0
            lui(k0, 0x1000),
            ori(k1, 0, 0x5C0),
            sw(k1, 0x10, k0), // T0_MODE: clear EQUF (interrupts are edge-triggered on it)
            lui(k0, DATA >> 16),
            lw(k1, 0, k0),
            addiu(k1, k1, 1),
            sw(k1, 0, k0), // counter++
            r(0x00, 0, k1, k1) | (2 << 6), // sll k1, k1, 2
            r(0x21, k0, k1, k1),           // addu k1, k0, k1
            mfc0(k0, 9),                   // Count at entry (+ handler prefix)
            sw(k0, 0xFC, k1),              // log[counter] = Count
            ERET,
        ];
        let main = [
            lui(t0, 0x1000),
            ori(t1, 0, T0_COMP),
            sw(t1, 0x20, t0), // T0_COMP
            ori(t1, 0, 0x1C0),
            sw(t1, 0x10, t0), // T0_MODE: BUSCLK/2, ZRET, CUE, CMPE
            lui(t2, 0x1000),
            ori(t2, t2, 0xF010),
            ori(t1, 0, 1 << 9),
            sw(t1, 0, t2), // INTC_MASK ^= TIMER0
            lui(t1, 1),
            ori(t1, t1, 0x401),
            mtc0(t1, 12), // Status = EIE | IM2 | IE
            lui(t3, DATA >> 16),
            // loop (MAIN + 0x34):
            lw(t4, 0, t3),
            if count_iters { addiu(s0, s0, 1) } else { NOP },
            i(0x0A, t4, t5, 20),       // slti t5, t4, 20
            i(0x05, t5, 0, -4),        // bne t5, zero, loop
            NOP,
            sw(s0, 8, t3),
            j(MAIN + 0x4C), // done: j done
            NOP,
        ];
        for (k, w) in handler.iter().enumerate() {
            sys.bus.write32(0x8000_0200 + 4 * k as u32, *w);
        }
        for (k, w) in main.iter().enumerate() {
            sys.bus.write32(MAIN + 4 * k as u32, *w);
        }
        sys.ee.cop0[12] = 0;
        sys.ee.set_pc(MAIN);
        sys
    }

    #[test]
    fn block_vs_step_timer_irq() {
        let mut runs = Vec::new();
        for (mode, count) in [(EeMode::Step, true), (EeMode::BlockExact, true), (EeMode::Block, true)] {
            let mut sys = timer_guest(mode, count);
            for _ in 0..3 {
                sys.run_frame();
            }
            let rd = |sys: &mut System, a: u32| sys.bus.read32(a);
            let counter = rd(&mut sys, DATA);
            let iters = rd(&mut sys, DATA + 8);
            let log: Vec<u32> = (1..=counter.min(40)).map(|n| rd(&mut sys, DATA + 0xFC + 4 * n)).collect();
            assert!(counter > 20, "{mode:?}: timer interrupts taken ({counter})");
            assert!(iters > 100, "{mode:?}: main loop ran ({iters})");
            runs.push((mode, counter, iters, log, sys.state_hash(), sys.ee.stats));
        }
        let (_, c0, it0, log0, h0, _) = &runs[0];
        // Interrupts come every 2000 cycles (+- instruction granularity).
        for w in log0.windows(2) {
            assert!((w[1] - w[0]).abs_diff(2 * T0_COMP) <= 8, "period {}", w[1] - w[0]);
        }
        for (mode, c, it, log, h, stats) in &runs[1..] {
            assert_eq!((c, it), (c0, it0), "{mode:?}: guest-visible results");
            // Delivery delay relative to the per-instruction reference: documented bound is
            // 0 cycles while the IOP is not running.
            for (a, b) in log.iter().zip(log0) {
                assert_eq!(a.wrapping_sub(*b), 0, "{mode:?}: interrupt entry delay");
            }
            assert_eq!(h, h0, "{mode:?}: full state hash");
            assert!(stats.blocks > 0);
        }
        // The parked `j self; nop` loop must have been fast-forwarded in block mode.
        assert!(runs[2].5.idle_skips > 0, "idle loop detected");
    }

    /// Same guest with a pure polling loop (`lw; slti; bne; nop` - no register changes while
    /// waiting): block mode fast-forwards it between interrupts and must still match `step`
    /// exactly.
    #[test]
    fn idle_poll_loop_skip_is_exact() {
        let mut step = timer_guest(EeMode::Step, false);
        let mut blk = timer_guest(EeMode::Block, false);
        for _ in 0..3 {
            step.run_frame();
            blk.run_frame();
        }
        assert!(blk.ee.stats.idle_skips > 10, "{:?}", blk.ee.stats);
        assert!(blk.bus.read32(DATA) > 20);
        for n in 1..=30 {
            let a = DATA + 0xFC + 4 * n;
            assert_eq!(blk.bus.read32(a), step.bus.read32(a), "entry Count #{n}");
        }
        assert_eq!(blk.state_hash(), step.state_hash());
    }
}

crate::savestate::snap_struct!(System { ee, iop, iop_debt, iop_enabled, bus, scanline, frame, fb, fb_width, fb_height, frame_done, fast_boot } skip { ee_mode, prof });
