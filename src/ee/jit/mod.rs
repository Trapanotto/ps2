//! EE JIT: hot code is translated to WebAssembly at run time (wasm32 builds only; native
//! builds keep the block interpreter, but the translator itself is plain Rust and is unit
//! tested natively).
//!
//! # Units
//!
//! A *region* is a set of interpreter blocks (exactly the blocks `block::scan` decodes, so
//! block boundaries are identical) connected by direct branches, compiled into one wasm
//! function. Several regions are batched into one module (`jit_compile` host import, see
//! `web/jit.js`). Every block of a region is an entry point (`br_table` dispatch).
//!
//! # Exactness
//!
//! JIT execution is meant to be indistinguishable from the block interpreter, including
//! where `Ee::run` returns (which decides IOP interleaving), so state hashes match at the
//! same cycle. The generated code therefore replays what `Ee::run`'s chain loop does between
//! two blocks and leaves the region whenever the loop would do anything it does not
//! replicate:
//!
//! * per instruction: the same handler semantics; instructions without inline code call
//!   back into Rust (`ps2jit_*`), which run the interpreter's own handlers (COP2 / VU0
//!   macro, LQC2/SQC2, most MMI, COP0, FPU div/sqrt/compare/MADD; FPU add/sub/mul/abs/neg/
//!   mov/cvt.s.w are inline with `fpu.rs`'s clamping and flags);
//! * the stop limit: each straight-line segment of a block first checks whether it would
//!   reach `lim`; if so, the block is "resumed" in `exec` at the segment start, which then
//!   stops at exactly the right instruction. After a handler with run-time cost, `now >=
//!   lim` is checked directly;
//! * soft / hard exits (device writes, code stores, exceptions, COP0 ...) leave right after
//!   the instruction with the state `exec` would leave;
//! * between blocks: iop_sync / halted and the budget (`stop`) end the chain; the
//!   interpreter's `lookup` is emulated (page generation unchanged and the block map still
//!   holding the very interpreter block this one was compared with - same arena offset -
//!   else leave so that `lookup` re-validates or rebuilds it); idle-loop candidates
//!   (`block::idle_candidate` with `fails < IDLE_GIVE_UP`) are left to the interpreter,
//!   except pure JR-terminated prefixes, which are undone and resumed in `exec` should the
//!   jump really return to the block start (`emit::idle_handled`); backward entries do the
//!   polling-probe bookkeeping (`pfails`) or leave when a probe would start; while a probe
//!   runs, inline RAM / scratchpad stores mark it dirty when they change memory (as
//!   `Bus::probe_store` does) and the probe's end conditions are checked at every block;
//!   self-loops at the end of a prefix iterate without lookup ("spin") unless a probe runs;
//! * JR / JALR targets are looked up in a small per-region hash (`dyn_transition`);
//! * targets outside the region are looked up in `JitState::emap` (one `EEnt` per block-map
//!   slot: pc, region, block, table index, per-block data) and, after the same checks with
//!   that region's data, called directly (`call_indirect`, `emit::far_transition`), at most
//!   `emit::MAX_HOPS` deep per `Ee::run` call;
//! * counting loops / Count waits are never compiled.
//!
//! # Code management
//!
//! Blocks entered `threshold` times without code seed a region (breadth-first over direct
//! successors the interpreter entered at least twice, at most `MAX_BLOCKS` blocks, not
//! crossing into blocks another live region already covers unless `share` is off).
//! Seeds are compiled `batch` regions per module (or at the end of a frame). Region
//! functions occupy table slots that are released (`jit_free`) when no entry points to the
//! region any more (invalidated by code writes, or superseded); everything is dropped when
//! more than `MAX_LIVE_BYTES` of code is live or the interpreter flushes its block cache.
//!
//! Registers (low 64 bits of GPRs, HI/LO) live in wasm locals inside a region and are
//! written back on exit and around calls that may touch them.

#![allow(private_interfaces)]

pub(crate) mod emit;
pub(crate) mod fuzz;
pub(crate) mod vfloat;
pub(crate) mod wasm;

use std::collections::HashMap;

use super::block::{self, Entry, Ins, IDLE_GIVE_UP, MAP_MASK, PAGE_SHIFT};
use super::Ee;
use crate::bus::Bus;
use emit::{Addrs, Imports};

/// Values the generated code writes for `Ee::run` (field offsets in `off`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct JitIo {
    /// Status after `ps2jit_call`: bit0 block ended, bit1 iop_sync | halted, bit2 hard exit.
    pub st: u32,
    /// Exit kind (`emit::K_*`).
    pub kind: u32,
    /// Last instruction of the last block executed (chain loop's `prev_end`).
    pub prev_end: u32,
    /// Resume request: block pc and instruction index.
    pub res_pc: u32,
    pub res_k: u32,
    /// Polling-loop probe in progress (`Ee::probing`): its head, start time and IOP epoch.
    pub probe_pc: u32,
    pub probe_start: u64,
    pub probe_epoch: u64,
    /// Why the last chain transition left the region (`emit::Em::bail` codes; diagnostics).
    pub reason: u32,
    /// Region-to-region calls in the current chain (`emit::MAX_HOPS`).
    pub depth: u32,
    /// A slow-path access helper hit a TLB / address fault (`bus.mmu.fault`); the generated
    /// code raises it through `ps2jit_fault`.
    pub fault: u8,
}

/// Field offsets used by generated code.
pub(crate) mod off {
    use super::super::block::{CodePages, Entry};
    use super::super::Ee;
    use crate::bus::Bus;
    use crate::vu::Vu;
    use super::JitIo;
    use core::mem::offset_of;
    pub const GPR: usize = offset_of!(Ee, gpr);
    pub const HI: usize = offset_of!(Ee, hi);
    pub const LO: usize = offset_of!(Ee, lo);
    pub const PC: usize = offset_of!(Ee, pc);
    pub const NEXT_PC: usize = offset_of!(Ee, next_pc);
    pub const CUR_PC: usize = offset_of!(Ee, cur_pc);
    pub const BRANCH_PENDING: usize = offset_of!(Ee, branch_pending);
    pub const IN_DELAY_SLOT: usize = offset_of!(Ee, in_delay_slot);
    pub const BLK_LIMIT: usize = offset_of!(Ee, blk_limit);
    pub const BLK_HARD: usize = offset_of!(Ee, blk_hard);
    pub const BLK_TARGET: usize = offset_of!(Ee, blk_target);
    pub const IOP_SYNC: usize = offset_of!(Ee, iop_sync);
    pub const HALTED: usize = offset_of!(Ee, halted);
    pub const FPR: usize = offset_of!(Ee, fpr);
    pub const FCR31: usize = offset_of!(Ee, fcr31);
    pub const SA: usize = offset_of!(Ee, sa);
    pub const COP0: usize = offset_of!(Ee, cop0);
    const JIO: usize = offset_of!(Ee, jio);
    pub const JIO_ST: usize = JIO + offset_of!(JitIo, st);
    pub const JIO_KIND: usize = JIO + offset_of!(JitIo, kind);
    pub const JIO_PREV_END: usize = JIO + offset_of!(JitIo, prev_end);
    pub const JIO_RES_PC: usize = JIO + offset_of!(JitIo, res_pc);
    pub const JIO_RES_K: usize = JIO + offset_of!(JitIo, res_k);
    pub const JIO_REASON: usize = JIO + offset_of!(JitIo, reason);
    pub const JIO_DEPTH: usize = JIO + offset_of!(JitIo, depth);
    pub const JIO_FAULT: usize = JIO + offset_of!(JitIo, fault);
    pub const JIO_PROBE_PC: usize = JIO + offset_of!(JitIo, probe_pc);
    pub const JIO_PROBE_START: usize = JIO + offset_of!(JitIo, probe_start);
    pub const JIO_PROBE_EPOCH: usize = JIO + offset_of!(JitIo, probe_epoch);
    pub const PROBING: usize = offset_of!(Ee, probing);
    const CODE: usize = offset_of!(Bus, code);
    /// `Bus::code.probe` / `.probe_ext`, `Bus::iop_epoch` (relative to the bus pointer).
    pub const BUS_PROBE: usize = CODE + offset_of!(CodePages, probe);
    pub const BUS_PROBE_EXT: usize = CODE + offset_of!(CodePages, probe_ext);
    pub const BUS_PROBE_DIRTY: usize = CODE + offset_of!(CodePages, probe_dirty);
    pub const BUS_IOP_EPOCH: usize = offset_of!(Bus, iop_epoch);
    /// `Bus::mmu.rt` / `.wt`: active virtual-page tables (`tlb::Mmu`).
    const MMU: usize = offset_of!(Bus, mmu);
    pub const BUS_MMU_RT: usize = MMU + offset_of!(crate::ee::tlb::Mmu, rt);
    pub const BUS_MMU_WT: usize = MMU + offset_of!(crate::ee::tlb::Mmu, wt);
    /// VU0 registers (relative to the bus pointer).
    const VU0: usize = offset_of!(Bus, vu0);
    pub const VU_VF: usize = VU0 + offset_of!(Vu, vf);
    pub const VU_VI: usize = VU0 + offset_of!(Vu, vi);
    pub const VU_ACC: usize = VU0 + offset_of!(Vu, acc);
    pub const VU_Q: usize = VU0 + offset_of!(Vu, q);
    pub const VU_P: usize = VU0 + offset_of!(Vu, p);
    pub const VU_I: usize = VU0 + offset_of!(Vu, i);
    pub const VU_R: usize = VU0 + offset_of!(Vu, r);
    pub const VU_MAC: usize = VU0 + offset_of!(Vu, mac);
    pub const VU_STATUS: usize = VU0 + offset_of!(Vu, status);
    pub const VU_CLIP: usize = VU0 + offset_of!(Vu, clip);
    pub const VU_TPC: usize = VU0 + offset_of!(Vu, tpc);
    pub const VU_CMSAR: usize = VU0 + offset_of!(Vu, cmsar);
    pub const VU_FBRST: usize = VU0 + offset_of!(Vu, fbrst);
    pub const ENTRY_SIZE: usize = core::mem::size_of::<Entry>();
    pub const ENTRY_PC: usize = offset_of!(Entry, pc);
    pub const ENTRY_START: usize = offset_of!(Entry, start);
    pub const ENTRY_FAILS: usize = offset_of!(Entry, fails);
    pub const ENTRY_PFAILS: usize = offset_of!(Entry, pfails);
}

/// Index of `pc` in the interpreter's block map (and the JIT's direct-mapped tables).
pub(crate) fn map_index(pc: u32) -> usize {
    (pc >> 2) as usize & MAP_MASK
}

/// One block of a region plan.
#[derive(Clone, Debug)]
pub(crate) struct PBlock {
    pub pc: u32,
    pub start: usize,
    pub len: usize,
    pub plen: usize,
    /// `block::idle_candidate`: the interpreter may run its idle check here.
    pub idle_cand: bool,
    /// An idle candidate the generated code handles itself (`emit::idle_handled`).
    pub idle_jr: bool,
    pub ram: bool,
    /// Physical page (`addr >> PAGE_SHIFT`) the block was decoded from (RAM blocks).
    pub ppage: u32,
}

/// A region to translate: blocks in layout order and their instructions.
#[derive(Default)]
pub(crate) struct Plan {
    pub ins: Vec<Ins>,
    pub blocks: Vec<PBlock>,
    pub index: HashMap<u32, usize>,
}

struct Region {
    /// Function table index.
    fidx: u32,
    /// Instructions (stable address: the generated code passes pointers into it).
    ins: Box<[Ins]>,
    /// Read by the generated code (stable address): per block four words (page generation
    /// and interpreter arena offset it was validated against, pc, flags 1 = RAM,
    /// 2 = idle candidate), then `emit::DYN_HASH` slots mapping `(pc >> 2) % DYN_HASH` to
    /// block + 1 (0: none).
    jgen: Box<[u32]>,
    blocks: Vec<PBlock>,
    /// Entry-table slots pointing here.
    refs: u32,
    bytes: usize,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct JitStats {
    pub modules: u64,
    pub regions: u64,
    pub blocks: u64,
    pub instrs: u64,
    pub wasm_bytes: u64,
    pub compile_fail: u64,
    /// Region calls from `Ee::run`, by exit kind.
    pub calls: u64,
    pub exits: [u64; 6],
    pub resumes: u64,
    pub invalidated: u64,
    pub freed: u64,
    pub flushes: u64,
    pub live_regions: u64,
    /// Guest cycles spent in compiled code (excluding the interpreted tail of a resume).
    pub cycles: u64,
    /// Guest cycles interpreted by `exec` in chains, by reason: no region entry (not yet
    /// compiled / untranslatable), idle-loop candidate, probing / profiling, counting or
    /// Count-wait loop, interpreted tail after a resume exit.
    pub interp: [u64; 5],
    /// Block-boundary exits by where the next pc leads: same region (a chain check
    /// failed), another region, no region.
    pub next: [u64; 3],
    /// Block-boundary exits by `JitIo::reason`: 0 other (stop after an instruction), 1 iop_sync
    /// / halted, 2 budget, 3 page generation, 4 interpreter block replaced, 5 not in the block
    /// map, 6 idle candidate, 7 probe head, 8 probe: outside write, 9 probe: IOP epoch,
    /// 10 probe: PARK_MAX, 11 probe start due, 12 spin while probing, 31 static exit.
    pub reasons: [u64; 32],
    /// Region-to-region chaining calls made by generated code.
    pub hops: u64,
    /// Entries that re-checked their block against the interpreter's copy (`same_block`).
    pub rechecks: u64,
}

/// Entry table slot (read by generated code for chaining between regions): block pc,
/// region id + 1 (0: none), block index, function table index, address of the region's
/// per-block data (`Region::jgen`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EEnt(pub u32, pub u32, pub u32, pub u32, pub u32);

impl EEnt {
    pub const NONE: EEnt = EEnt(1, 0, 0, 0, 0);
}

/// JIT state kept in `Ee`.
pub struct JitState {
    /// Run compiled code (only effective in wasm32 builds with a JIT host).
    pub enabled: bool,
    /// Interpreted chain entries of a block before it seeds a region.
    pub threshold: u16,
    /// Regions per compiled module (a smaller queue is compiled when `run_frame` ends).
    pub batch: usize,
    /// Generated code bytes compiled per frame at most (0: unlimited); the queue waits for
    /// the next frame beyond it (bounds the compile hitch of a frame).
    pub frame_budget: usize,
    frame_bytes: usize,
    regions: Vec<Option<Region>>,
    free: Vec<u32>,
    /// Direct-mapped entry table: (pc, region + 1, block).
    emap: Vec<EEnt>,
    /// Direct-mapped hit counters: (pc, count).
    hits: Vec<(u32, u16)>,
    /// Diagnostics: count exits to pcs without a region (`none_hist`).
    pub diag: bool,
    /// Plans stop at blocks other regions already cover (less duplicated code).
    pub share: bool,
    /// Name region functions after their seed pc ("name" section, for profilers).
    pub names: bool,
    pub none_hist: std::collections::HashMap<u32, u64>,
    pub log: String,
    pub call_hist: HashMap<String, u64>,
    /// Interpreter arena flushes seen (a flush invalidates the `jgen` start words).
    seen_flushes: u64,
    queue: Vec<u32>,
    addrs: Addrs,
    live_bytes: usize,
    pub stats: JitStats,
}

impl Default for JitState {
    fn default() -> Self {
        Self {
            // On by default where a JIT host exists (wasm32 builds).
            enabled: cfg!(target_arch = "wasm32"),
            threshold: 32,
            batch: 16,
            frame_budget: 256 << 10,
            frame_bytes: 0,
            regions: Vec::new(),
            free: Vec::new(),
            emap: vec![EEnt::NONE; MAP_MASK + 1],
            hits: Vec::new(),
            seen_flushes: 0,
            diag: false,
            share: true,
            names: false,
            none_hist: Default::default(),
            log: String::new(),
            call_hist: HashMap::new(),
            queue: Vec::new(),
            addrs: Addrs::default(),
            live_bytes: 0,
            stats: JitStats::default(),
        }
    }
}

const MAX_BLOCKS: usize = 96;
const MAX_INS: usize = 2000;
/// Live generated code above which everything is dropped.
const MAX_LIVE_BYTES: usize = 48 << 20;
const DEAD: u32 = 0x8000_0000;

#[cfg(target_arch = "wasm32")]
mod host {
    #[link(wasm_import_module = "env")]
    extern "C" {
        /// Compile the module at `ptr..ptr+len`, install its exports f0.. in the function
        /// table and write their table indices to `out`; returns the number of functions
        /// (0 on failure).
        pub fn jit_compile(ptr: *const u8, len: usize, out: *mut u32) -> i32;
        /// Release a table slot.
        pub fn jit_free(idx: u32);
    }
}

fn host_compile(bytes: &[u8], out: &mut [u32]) -> bool {
    #[cfg(target_arch = "wasm32")]
    unsafe {
        host::jit_compile(bytes.as_ptr(), bytes.len(), out.as_mut_ptr()) as usize == out.len()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (bytes, out);
        false
    }
}

fn host_free(idx: u32) {
    #[cfg(target_arch = "wasm32")]
    unsafe {
        host::jit_free(idx)
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = idx;
}

#[cfg(target_arch = "wasm32")]
type RegionFn = extern "C" fn(*mut Ee, *mut Bus, u64, u64, u64, u32, u32) -> u64;

impl JitState {
    /// Drop all compiled code.
    pub fn flush(&mut self) {
        for r in self.regions.drain(..).flatten() {
            host_free(r.fidx);
        }
        self.free.clear();
        self.emap.iter_mut().for_each(|e| *e = EEnt::NONE);
        self.queue.clear();
        // Blocks that were already hot (queued or compiled) must be able to seed again.
        self.hits.clear();
        self.live_bytes = 0;
        self.stats.flushes += 1;
        self.stats.live_regions = 0;
    }

    fn unref(&mut self, rid: u32) {
        let r = self.regions[rid as usize].as_mut().unwrap();
        r.refs -= 1;
        if r.refs == 0 {
            let r = self.regions[rid as usize].take().unwrap();
            host_free(r.fidx);
            self.live_bytes -= r.bytes;
            self.free.push(rid);
            self.stats.freed += 1;
            self.stats.live_regions -= 1;
        }
    }

    /// Diagnostics: the region entry for `pc` and its blocks (pc:len, jgen).
    pub fn describe(&self, pc: u32) -> String {
        match self.emap.get(map_index(pc)) {
            Some(&EEnt(p, rid, b, ..)) if p == pc && rid != 0 => {
                let r = self.regions[rid as usize - 1].as_ref().unwrap();
                let bl: Vec<String> = r.blocks.iter().zip(r.jgen.iter().step_by(4)).map(|(x, g)| format!("{:08x}:{}/{:x}", x.pc, x.len, g)).collect();
                format!("region {} entry {b}: {}", rid - 1, bl.join(" "))
            }
            _ => "no entry".into(),
        }
    }

    /// Diagnostics: the most frequent exits to pcs without a region, with the interpreter's
    /// view of the block there.
    pub fn none_report(&self, ee: &Ee, n: usize) -> String {
        let mut v: Vec<(u32, u64)> = self.none_hist.iter().map(|(&a, &b)| (a, b)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let mut s = String::new();
        let mut h: Vec<(&String, &u64)> = self.call_hist.iter().collect();
        h.sort_by(|a, b| b.1.cmp(a.1));
        s += "\n  helper calls:";
        for (k, c) in h.into_iter().take(n) {
            s += &format!(" {k}:{c}");
        }
        for (pc, c) in v.into_iter().take(n) {
            let e = ee.blocks.map[map_index(pc)];
            let ins = ee.blocks.arena.get(e.start as usize..e.start as usize + e.len as usize).unwrap_or(&[]);
            let info = if e.pc == pc && !ins.is_empty() {
                format!(
                    "len {} plen {} pure {} fails {} cnt {} cw {} transl {} idle_cand {} first {}",
                    e.len, e.plen, e.pure_, e.fails, e.cnt.c, e.cw.x, emit::translatable(ins),
                    block::idle_candidate(pc, e.pure_, e.plen as usize, ins),
                    crate::ee::disasm::disassemble(ins[0].op, pc)
                )
            } else {
                "not in map".into()
            };
            s += &format!("\n  {pc:08x} x{c} hits {} | {info}", self.hit_count(pc));
        }
        s
    }

    fn note_hit(&mut self, pc: u32) {
        if self.hits.is_empty() {
            self.hits = vec![(1, 0); MAP_MASK + 1];
        }
        let h = &mut self.hits[map_index(pc)];
        if h.0 != pc {
            *h = (pc, 0);
        }
        h.1 = h.1.saturating_add(1);
        if h.1 == self.threshold {
            self.queue.push(pc);
        }
    }

    /// Seeds waiting to be compiled (diagnostics).
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    fn budget_left(&self) -> bool {
        self.frame_budget == 0 || self.frame_bytes < self.frame_budget
    }

    fn hit_count(&self, pc: u32) -> u16 {
        match self.hits.get(map_index(pc)) {
            Some(&(p, n)) if p == pc => n,
            _ => 0,
        }
    }
}

impl Drop for JitState {
    fn drop(&mut self) {
        for r in self.regions.drain(..).flatten() {
            host_free(r.fidx);
        }
    }
}

/// Static successors of a block (targets of its exits) and its link return points.
fn successors(ins: &[Ins]) -> Vec<u32> {
    use block::{F_BRANCH, F_EXIT, H};
    let mut v = Vec::new();
    let n = ins.len();
    for (k, i) in ins.iter().enumerate() {
        if i.flags & F_BRANCH != 0 {
            match i.h {
                H::h_jr | H::h_jalr => {}
                H::h_generic => {
                    v.push(i.pc.wrapping_add(4).wrapping_add((i.imm as i32 as u32) << 2));
                    v.push(i.pc.wrapping_add(8));
                }
                _ => {
                    v.push(i.imm);
                    v.push(i.pc.wrapping_add(8));
                }
            }
            if matches!(i.h, H::h_jal | H::h_jalr | H::h_bltzal | H::h_bgezal | H::h_bltzall | H::h_bgezall) {
                v.push(i.pc.wrapping_add(8));
            }
        }
        if k == n - 1 && i.flags & (F_BRANCH | block::F_DELAY | F_EXIT) == 0 {
            v.push(i.pc.wrapping_add(4));
        }
    }
    v
}

impl Ee {
    /// Run-loop entry (start of `run`): validate constant addresses, compile queued regions.
    pub(crate) fn jit_prepare(&mut self, bus: &mut Bus) {
        let a = self.base_addrs(bus);
        if a != self.jit.addrs {
            if !self.jit.regions.is_empty() {
                self.jit.flush();
            }
            self.jit.addrs = a;
        }
        if self.jit.queue.len() >= self.jit.batch && self.jit.budget_left() {
            self.jit_compile_queue(bus);
        }
    }

    fn base_addrs(&self, bus: &Bus) -> Addrs {
        Addrs {
            ram: bus.ram.as_ptr() as usize as u32,
            spr: bus.scratchpad.as_ptr() as usize as u32,
            flags: bus.code.flags_ptr() as usize as u32,
            gen: bus.code.gen_ptr() as usize as u32,
            map: self.blocks.map.as_ptr() as usize as u32,
            emap: self.jit.emap.as_ptr() as usize as u32,
            ins: 0,
            jgen: 0,
            // A mode change also changes the addresses: compiled code is dropped.
            float_accurate: self.float_accurate,
        }
    }

    /// Compile everything queued (also called when a frame ends).
    pub fn jit_flush_queue(&mut self, bus: &mut Bus) {
        if self.jit.enabled && !self.jit.queue.is_empty() && !self.blocks.map.is_empty() {
            let a = self.base_addrs(bus);
            if a != self.jit.addrs {
                if !self.jit.regions.is_empty() {
                    self.jit.flush();
                }
                self.jit.addrs = a;
            }
            if self.jit.budget_left() {
                self.jit_compile_queue(bus);
            }
        }
        self.jit.frame_bytes = 0;
    }

    /// Try to run block `e` (just looked up by `run`) as compiled code. Returns the cycle
    /// counter afterwards, or `None` (not compiled; counts towards compiling it).
    pub(crate) fn jit_run(&mut self, bus: &mut Bus, arena: &[Ins], e: Entry, now: u64, lim: u64, stop: u64, park_ok: bool) -> Option<u64> {
        if self.stats.flushes != self.jit.seen_flushes {
            // The interpreter rebuilt its cache: block identities (arena offsets) are void.
            self.jit.seen_flushes = self.stats.flushes;
            if !self.jit.regions.is_empty() {
                self.jit.flush();
            }
        }
        let slot = match self.jit.emap.get(map_index(e.pc)) {
            Some(&EEnt(pc, rid, b, ..)) if pc == e.pc && rid != 0 => Some((rid - 1, b)),
            _ => None,
        };
        let Some((rid, b)) = slot else {
            self.jit.note_hit(e.pc);
            return None;
        };
        let r = self.jit.regions[rid as usize].as_mut().unwrap();
        let bi = b as usize;
        if r.blocks[bi].ram && (r.jgen[4 * bi] != e.gen || r.jgen[4 * bi + 1] != e.start) {
            // The interpreter re-validated or rebuilt the block: still the same instructions?
            // (Compared with its copy, not memory: a revalidated block can be shorter than a
            // fresh decode, and the interpreter runs its copy.)
            let pb = &r.blocks[bi];
            self.jit.stats.rechecks += 1;
            if same_block(&r.ins[pb.start..pb.start + pb.len], arena, &e) {
                r.jgen[4 * bi] = e.gen;
                r.jgen[4 * bi + 1] = e.start;
            } else {
                r.jgen[4 * bi] = e.gen ^ DEAD;
                self.jit.emap[map_index(e.pc)] = EEnt::NONE;
                self.jit.stats.invalidated += 1;
                self.jit.unref(rid);
                self.jit.note_hit(e.pc);
                return None;
            }
        }
        let fidx = r.fidx;
        if self.probing {
            let p = self.probe.as_ref().unwrap();
            (self.jio.probe_pc, self.jio.probe_start, self.jio.probe_epoch) = (p.pc, p.start, p.epoch);
        }
        let user = bus.mmu.mode != crate::ee::tlb::Mode::Kernel;
        let flags = (park_ok as u32 * emit::FL_PARK as u32) | (self.idle_skip as u32 * emit::FL_IDLE as u32) | (user as u32 * emit::FL_USER as u32);
        self.blk_limit = lim;
        self.blk_hard = false;
        self.jit.stats.calls += 1;
        self.jio.reason = 0;
        self.jio.depth = 0;
        let n = {
            let _p = crate::sprof::enter(crate::sprof::EE_JIT);
            call_region(fidx, self, bus, now, lim, stop, b, flags)
        };
        self.jit.stats.hops += self.jio.depth as u64;
        self.jit.stats.cycles += n - now;
        let k = self.jio.kind as usize;
        self.jit.stats.exits[k.min(5)] += 1;
        if k == emit::K_DELAY as usize || k == emit::K_PLAIN as usize || k == emit::K_LIKELY as usize {
            let w = match self.jit.emap.get(map_index(self.pc)) {
                Some(&EEnt(pc, r, ..)) if pc == self.pc && r != 0 => (r - 1 != rid) as usize,
                _ => 2,
            };
            self.jit.stats.next[w] += 1;
            if w == 2 && self.jit.diag {
                *self.jit.none_hist.entry(self.pc).or_insert(0) += 1;
            }
            self.jit.stats.reasons[self.jio.reason as usize & 31] += 1;
        }
        Some(n)
    }

    fn jit_compile_queue(&mut self, bus: &mut Bus) {
        let seeds = std::mem::take(&mut self.jit.queue);
        let mut m = wasm::Module::new();
        let im = Imports::declare(&mut m);
        let t_region = m.sig(&[wasm::I32, wasm::I32, wasm::I64, wasm::I64, wasm::I64, wasm::I32, wasm::I32], &[wasm::I64]);
        let mut pending: Vec<Region> = Vec::new();
        let mut size = 0usize;
        let mut seeds = seeds.into_iter();
        while let Some(seed) = seeds.next() {
            if self.jit.frame_budget != 0 && self.jit.frame_bytes + size >= self.jit.frame_budget {
                // Over this frame's budget: the rest waits for the next frame.
                self.jit.queue.push(seed);
                self.jit.queue.extend(seeds);
                break;
            }
            // Already an entry of a live region?
            if let Some(&EEnt(pc, rid, ..)) = self.jit.emap.get(map_index(seed)) {
                if pc == seed && rid != 0 {
                    continue;
                }
            }
            let Some(plan) = self.plan(bus, seed) else { continue };
            let ins: Box<[Ins]> = plan.ins.clone().into_boxed_slice();
            // Per block: (page generation, interpreter arena offset) of the interpreter block
            // this one is known to equal; transitions require both to be current.
            let nb = plan.blocks.len();
            let mut jgen = vec![0u32; 4 * nb + emit::DYN_HASH].into_boxed_slice();
            for (k, b) in plan.blocks.iter().enumerate() {
                jgen[4 * k + 2] = b.pc;
                jgen[4 * k + 3] = b.ram as u32 | (b.idle_cand as u32) << 1 | b.ppage << 12;
                let slot = 4 * nb + (b.pc as usize >> 2) % emit::DYN_HASH;
                if jgen[slot] == 0 {
                    jgen[slot] = k as u32 + 1;
                }
                if b.ram {
                    let g = bus.code.gen(b.ppage << super::block::PAGE_SHIFT);
                    let e = self.blocks.map[map_index(b.pc)];
                    let same = e.pc == b.pc && e.gen == g && same_block(&plan.ins[b.start..b.start + b.len], &self.blocks.arena, &e);
                    (jgen[4 * k], jgen[4 * k + 1]) = if same { (g, e.start) } else { (g ^ DEAD, u32::MAX) };
                }
            }
            let mut a = self.jit.addrs;
            a.ins = ins.as_ptr() as usize as u32;
            a.jgen = jgen.as_ptr() as usize as u32;
            let body = emit::emit(&plan, a, im);
            let bytes = body.len();
            size += bytes;
            m.func(t_region, body);
            if self.jit.names {
                m.names.push(format!("r{:08x}", plan.blocks[0].pc));
            }
            pending.push(Region { fidx: 0, ins, jgen, blocks: plan.blocks, refs: 0, bytes });
        }
        if pending.is_empty() {
            return;
        }
        let bin = m.encode();
        self.jit.frame_bytes += bin.len();
        let mut idx = vec![0u32; pending.len()];
        if !host_compile(&bin, &mut idx) {
            self.jit.stats.compile_fail += 1;
            return;
        }
        self.jit.stats.modules += 1;
        self.jit.stats.wasm_bytes += bin.len() as u64;
        for (r, fidx) in pending.into_iter().zip(idx) {
            let mut r = r;
            r.fidx = fidx;
            self.jit.stats.regions += 1;
            self.jit.stats.blocks += r.blocks.len() as u64;
            self.jit.stats.instrs += r.ins.len() as u64;
            self.jit.live_bytes += r.bytes;
            let rid = match self.jit.free.pop() {
                Some(id) => id,
                None => {
                    self.jit.regions.push(None);
                    self.jit.regions.len() as u32 - 1
                }
            };
            let pcs: Vec<u32> = r.blocks.iter().map(|b| b.pc).collect();
            let (fidx, info) = (r.fidx, r.jgen.as_ptr() as usize as u32);
            self.jit.regions[rid as usize] = Some(r);
            self.jit.stats.live_regions += 1;
            for (b, pc) in pcs.into_iter().enumerate() {
                let old = self.jit.emap[map_index(pc)];
                self.jit.emap[map_index(pc)] = EEnt(pc, rid + 1, b as u32, fidx, info);
                self.jit.regions[rid as usize].as_mut().unwrap().refs += 1;
                if old.1 != 0 {
                    self.jit.unref(old.1 - 1);
                }
            }
        }
        if self.jit.live_bytes > MAX_LIVE_BYTES {
            self.jit.flush();
        }
    }

    /// Form a region from `seed`: breadth-first over direct successors that the
    /// interpreter has entered, skipping blocks the JIT must not run.
    fn plan(&mut self, bus: &mut Bus, seed: u32) -> Option<Plan> {
        let mut p = Plan::default();
        let mut q = std::collections::VecDeque::new();
        q.push_back(seed);
        let mut seen = std::collections::HashSet::new();
        while let Some(pc) = q.pop_front() {
            if !seen.insert(pc) {
                continue;
            }
            if p.blocks.len() >= MAX_BLOCKS || p.ins.len() >= MAX_INS {
                break;
            }
            if pc != seed && self.jit.hit_count(pc) < 2 {
                continue;
            }
            // Already compiled elsewhere: chain to that region instead of duplicating it.
            if pc != seed && self.jit.share {
                if let Some(&EEnt(p, r, ..)) = self.jit.emap.get(map_index(pc)) {
                    if p == pc && r != 0 {
                        continue;
                    }
                }
            }
            if pc & 3 != 0 {
                continue;
            }
            // Translated now: valid until the next decoded-code flush (any TLB change that
            // affects a page holding code flushes everything, see `tlb.rs`).
            let Some((phys, ram)) = Ee::code_phys_plan(bus, pc) else { continue };
            let start = p.ins.len();
            let sc = block::scan(bus, pc, self.block_max, &mut p.ins);
            let len = p.ins.len() - start;
            if len == 0 || sc.cnt.c != 0 || sc.cw.x != 0 || !emit::translatable(&p.ins[start..]) {
                p.ins.truncate(start);
                continue;
            }
            // Idle-loop candidates the interpreter still checks are better left to it.
            let idle_jr = emit::idle_handled(sc.plen, &p.ins[start..]);
            let idle_cand = block::idle_candidate(pc, sc.pure_, sc.plen, &p.ins[start..]) && !idle_jr;
            if idle_cand && self.idle_skip {
                let e = self.blocks.map[map_index(pc)];
                if e.pc != pc || e.fails < IDLE_GIVE_UP {
                    if pc == seed {
                        return None;
                    }
                    p.ins.truncate(start);
                    continue;
                }
            }
            for s in successors(&p.ins[start..]) {
                q.push_back(s);
            }
            p.index.insert(pc, p.blocks.len());
            if ram {
                bus.mmu.note_code(pc);
            }
            p.blocks.push(PBlock { pc, start, len, plen: sc.plen, idle_cand, idle_jr: idle_jr && sc.pure_, ram, ppage: phys >> PAGE_SHIFT });
        }
        if p.blocks.is_empty() {
            return None;
        }
        let _ = PAGE_SHIFT;
        Some(p)
    }
}

/// The region block `ins` equals the interpreter block `e` (same decoded words).
fn same_block(ins: &[Ins], arena: &[Ins], e: &Entry) -> bool {
    let s = e.start as usize;
    e.len as usize == ins.len()
        && arena.get(s..s + ins.len()).is_some_and(|a| a.iter().zip(ins).all(|(x, y)| x.pc == y.pc && x.op == y.op))
}

#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
fn call_region(fidx: u32, ee: &mut Ee, bus: &mut Bus, now: u64, lim: u64, stop: u64, b: u32, flags: u32) -> u64 {
    let f: RegionFn = unsafe { core::mem::transmute::<usize, RegionFn>(fidx as usize) };
    f(ee as *mut Ee, bus as *mut Bus, now, lim, stop, b, flags)
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn call_region(_fidx: u32, _ee: &mut Ee, _bus: &mut Bus, _now: u64, _lim: u64, _stop: u64, _b: u32, _flags: u32) -> u64 {
    unreachable!("no JIT host in native builds")
}

// ---- helpers called by generated code ------------------------------------------------------

fn status(ee: &Ee) -> u32 {
    (ee.blk_limit == 0) as u32 | ((ee.iop_sync || ee.halted) as u32) << 1 | (ee.blk_hard as u32) << 2
}

/// Run the interpreter handler of `ins` (anything without inline code).
///
/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_call(ee: *mut Ee, bus: *mut Bus, ins: *const Ins, now: u64) -> u64 {
    let (ee, bus, i) = (&mut *ee, &mut *bus, &*ins);
    if ee.jit.diag {
        let k = if i.op >> 26 == 0x12 {
            let f = i.op & 0x3F;
            let sub = if f >= 0x3C { ((i.op >> 4) & 0x7C) | (i.op & 3) | 0x100 } else { f };
            format!("cop2:{:x}:{:x}:{:x}", (i.op >> 21) & 31, sub, (i.op >> 21) & 15)
        } else {
            crate::ee::disasm::disassemble(i.op, i.pc).split(' ').next().unwrap_or("").to_string()
        };
        *ee.jit.call_hist.entry(k).or_insert(0) += 1;
    }
    let n = block::dispatch(i.h, ee, bus, i, now);
    ee.jio.st = status(ee);
    n
}

macro_rules! rd_helper {
    ($name:ident, $slow:ident, $t:ty) => {
        /// Slow-path load; on a TLB / address fault returns 0 and sets `JitIo::fault`.
        ///
        /// # Safety
        /// Called only by generated code with valid pointers.
        #[no_mangle]
        pub unsafe extern "C" fn $name(ee: *mut Ee, bus: *mut Bus, a: u32, now: u64) -> $t {
            let ee = &mut *ee;
            match block::$slow(ee, &mut *bus, a, now) {
                Some(v) => v as $t,
                None => {
                    ee.jio.fault = 1;
                    0
                }
            }
        }
    };
}
rd_helper!(ps2jit_rd8, ld8_slow, u32);
rd_helper!(ps2jit_rd16, ld16_slow, u32);
rd_helper!(ps2jit_rd32, ld32_slow, u32);
rd_helper!(ps2jit_rd64, ld64_slow, u64);

/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_rd128(ee: *mut Ee, bus: *mut Bus, a: u32, now: u64, rt: u32) {
    let ee = &mut *ee;
    match block::ld128_slow(ee, &mut *bus, a, now) {
        Some(v) => ee.gpr[(rt & 31) as usize] = v,
        None => ee.jio.fault = 1,
    }
}

/// `status` bit of a store helper that faulted (nothing was written).
const ST_FAULT: u32 = 8;

macro_rules! wr_helper {
    ($name:ident, $slow:ident, $t:ty, $arg:ty) => {
        /// # Safety
        /// Called only by generated code with valid pointers.
        #[no_mangle]
        pub unsafe extern "C" fn $name(ee: *mut Ee, bus: *mut Bus, a: u32, v: $arg, now: u64) -> u32 {
            let ee = &mut *ee;
            match block::$slow(ee, &mut *bus, a, v as $t, now) {
                Some(()) => status(ee),
                None => ST_FAULT,
            }
        }
    };
}
wr_helper!(ps2jit_wr8, st8_slow, u8, u32);
wr_helper!(ps2jit_wr16, st16_slow, u16, u32);
wr_helper!(ps2jit_wr32, st32_slow, u32, u32);
wr_helper!(ps2jit_wr64, st64_slow, u64, u64);

/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_wr128(ee: *mut Ee, bus: *mut Bus, a: u32, lo: u64, hi: u64, now: u64) -> u32 {
    let ee = &mut *ee;
    match block::st128_slow(ee, &mut *bus, a, lo as u128 | (hi as u128) << 64, now) {
        Some(()) => status(ee),
        None => ST_FAULT,
    }
}

/// Raise the exception of the access of `ins` that a slow-path helper reported as faulting
/// (`bus.mmu.fault`); the generated code leaves with a hard exit.
///
/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_fault(ee: *mut Ee, bus: *mut Bus, ins: *const Ins, now: u64) -> u64 {
    let ee = &mut *ee;
    ee.jio.fault = 0;
    block::mem_fault(ee, &mut *bus, &*ins, now)
}

/// A RAM store hit a page holding decoded code (the generated code checked the flag).
///
/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_code(ee: *mut Ee, bus: *mut Bus, p: u32) {
    let (ee, bus) = (&mut *ee, &mut *bus);
    if bus.code.note_write(p) {
        block::soft_exit(ee);
        ee.stats.code_stores += 1;
    }
}

/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_exc(ee: *mut Ee, bus: *mut Bus, ins: *const Ins, code: u32, now: u64) -> u64 {
    block::raise(&mut *ee, &mut *bus, &*ins, code, now)
}

/// # Safety
/// Called only by generated code with valid pointers.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_aerr(ee: *mut Ee, bus: *mut Bus, ins: *const Ins, store: u32, a: u32, now: u64) -> u64 {
    block::addr_err(&mut *ee, &mut *bus, &*ins, store != 0, a, now)
}

/// # Safety
/// Called only by generated code with a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_fpu(ee: *mut Ee, op: u32) -> u32 {
    if (*ee).jit.diag {
        *(*ee).jit.call_hist.entry(format!("fpu:{}", crate::ee::disasm::disassemble(op, 0).split(' ').next().unwrap_or(""))).or_insert(0) += 1;
    }
    super::fpu::execute(&mut *ee, op)
}

/// # Safety
/// Called only by generated code with a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn ps2jit_mmi(ee: *mut Ee, op: u32) -> u32 {
    let ee = &mut *ee;
    if ee.jit.diag {
        *ee.jit.call_hist.entry(format!("mmi:{}", crate::ee::disasm::disassemble(op, 0).split(' ').next().unwrap_or(""))).or_insert(0) += 1;
    }
    let c = super::mmi::execute(ee, op);
    ee.gpr[0] = 0;
    c
}

