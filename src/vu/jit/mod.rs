//! VU1 recompiler: micro programs are translated to WebAssembly at run time (wasm32 builds
//! with a JIT host, see `web/jit.js`; natively the translator runs but nothing executes).
//!
//! # Execution contract
//!
//! [`execute`] replaces `Vu::execute` for one VU1 run (MSCAL / MSCNT ...) and is meant to be
//! indistinguishable from it: registers, flags, pipelines, data memory, XGKICK data and
//! order, the cycle counter and where the run stops. It alternates between
//!
//! * compiled regions (`emit.rs`): entered at a block start in the *normal* state (next pc =
//!   pc + 8, no E bit pending); they run whole blocks and chain between the blocks of the
//!   region, and return when control leaves the region, the program ends, or the
//!   instruction cap would be crossed inside a block;
//! * `Vu::step` (the interpreter) for everything else: pcs without a region (not hot yet,
//!   untranslatable), D / T bits while enabled, branches in delay slots and the other
//!   abnormal states compiled code leaves behind, and the last pairs before the cap.
//!
//! Interpreter state and compiled-code state are the same apart from the pipeline queues,
//! which `JitCtx` holds in a fixed layout while compiled code runs (`ctx_from_vu` /
//! `ctx_to_vu` convert; see `emit.rs` for why applying a due flag result late is exact).
//!
//! # Code cache
//!
//! Regions are keyed by entry pc (and the D / T enables) and remember every code word they
//! were translated from. `Vu::code_gen` counts writes to micro memory (VIF MPG, EE stores);
//! a region last validated at the current generation is used directly, otherwise its words
//! are compared with micro memory: a game re-uploading the same program every frame costs
//! one comparison per upload. Several variants per entry pc are kept (programs swapped in
//! and out of the same address), keyed by a hash of their words.

pub(crate) mod emit;
pub(crate) mod ftable;
pub(crate) mod fuzz;
pub(crate) mod plan;

use std::collections::HashMap;

use super::micro::Stop;
use super::{Ctx, FlagEntry, Vu, MAX_INSTRUCTIONS};
use crate::bus::Bus;

/// One pending flag result in `JitCtx::ring` (`emit::NONE`: no MAC / clip part).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RingEnt {
    pub ready: u64,
    pub mac: u32,
    pub clip: u32,
}

/// Pipeline state shared with compiled code (field offsets in `off`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct JitCtx {
    pub ring: [RingEnt; 8],
    pub ring_head: u32,
    pub ring_len: u32,
    pub q_t: u64,
    pub q_valid: u32,
    pub q_v: u32,
    pub q_f: u32,
    pub _pad: u32,
    pub p_t: u64,
    pub p_valid: u32,
    pub p_v: u32,
    pub vi_prev_reg: u32,
    pub vi_prev_old: u32,
    pub count: u32,
    pub max: u32,
    pub end_after: u32,
}

/// Field offsets used by generated code (relative to the `Vu` / `JitCtx` pointers).
pub(crate) mod off {
    use super::{JitCtx, Vu};
    use core::mem::offset_of;
    pub const VF: usize = offset_of!(Vu, vf);
    pub const VI: usize = offset_of!(Vu, vi);
    pub const ACC: usize = offset_of!(Vu, acc);
    pub const Q: usize = offset_of!(Vu, q);
    pub const P: usize = offset_of!(Vu, p);
    pub const I: usize = offset_of!(Vu, i);
    pub const R: usize = offset_of!(Vu, r);
    pub const MAC: usize = offset_of!(Vu, mac);
    pub const STATUS: usize = offset_of!(Vu, status);
    pub const CLIP: usize = offset_of!(Vu, clip);
    pub const PC: usize = offset_of!(Vu, pc);
    pub const NEXT_PC: usize = offset_of!(Vu, next_pc);
    pub const TOP: usize = offset_of!(Vu, top);
    pub const ITOP: usize = offset_of!(Vu, itop);
    pub const CYCLES: usize = offset_of!(Vu, cycles);
    pub const VF_READY: usize = offset_of!(Vu, vf_ready);
    pub const RING: usize = offset_of!(JitCtx, ring);
    pub const RING_HEAD: usize = offset_of!(JitCtx, ring_head);
    pub const RING_LEN: usize = offset_of!(JitCtx, ring_len);
    pub const Q_T: usize = offset_of!(JitCtx, q_t);
    pub const Q_VALID: usize = offset_of!(JitCtx, q_valid);
    pub const Q_V: usize = offset_of!(JitCtx, q_v);
    pub const Q_F: usize = offset_of!(JitCtx, q_f);
    pub const P_T: usize = offset_of!(JitCtx, p_t);
    pub const P_VALID: usize = offset_of!(JitCtx, p_valid);
    pub const P_V: usize = offset_of!(JitCtx, p_v);
    pub const VI_PREV_REG: usize = offset_of!(JitCtx, vi_prev_reg);
    pub const VI_PREV_OLD: usize = offset_of!(JitCtx, vi_prev_old);
    pub const COUNT: usize = offset_of!(JitCtx, count);
    pub const MAX: usize = offset_of!(JitCtx, max);
    pub const END_AFTER: usize = offset_of!(JitCtx, end_after);
}

/// Counters (`ps2_vu1_jit_stat`).
#[derive(Default, Clone, Copy, Debug)]
pub struct VuJitStats {
    /// VU1 runs started with the JIT enabled.
    pub runs: u64,
    /// Region calls.
    pub calls: u64,
    /// Pairs executed by compiled code / by the interpreter inside JIT runs.
    pub pairs_jit: u64,
    pub pairs_interp: u64,
    pub compiles: u64,
    pub compile_fail: u64,
    pub wasm_bytes: u64,
    /// Regions whose code words no longer matched micro memory (dropped).
    pub invalidated: u64,
    /// Regions re-validated by comparison after a micro memory write.
    pub revalidated: u64,
    pub live: u64,
    /// Calls that returned because the instruction cap would be crossed.
    pub cap_exits: u64,
    /// Runs left entirely to the interpreter (pipeline state not as expected at the start).
    pub bypass: u64,
}

struct Region {
    fidx: u32,
    words: Vec<(u32, u32, u32)>,
    hash: u64,
    /// `Vu::code_gen` at the last successful validation.
    gen: u64,
    pairs: usize,
}

/// VU1 JIT state (kept in `Vu`; only VU1's is used).
pub struct VuJit {
    /// Run compiled code (only effective in wasm32 builds with a JIT host).
    pub enabled: bool,
    /// Runs of an entry pc before its region is compiled.
    pub threshold: u32,
    /// Compiled-code state passed to generated code (stable address).
    ctx: Box<JitCtx>,
    /// Entry key (pc | de << 14 | te << 15) -> region variants.
    regions: HashMap<u32, Vec<Region>>,
    hits: HashMap<u32, u32>,
    /// Keys whose translation failed for the current code generation (not retried).
    failed: HashMap<u32, u64>,
    /// An XGKICK happened in compiled code during the current run.
    pub(crate) kicked: bool,
    pub stats: VuJitStats,
}

impl Default for VuJit {
    fn default() -> Self {
        Self {
            enabled: cfg!(target_arch = "wasm32"),
            threshold: 2,
            ctx: Box::default(),
            regions: HashMap::new(),
            hits: HashMap::new(),
            failed: HashMap::new(),
            kicked: false,
            stats: VuJitStats::default(),
        }
    }
}

/// Variants kept per entry key.
const MAX_VARIANTS: usize = 8;
/// Live regions above which everything is dropped.
const MAX_LIVE: usize = 512;

impl VuJit {
    /// Drop all compiled code.
    pub fn flush(&mut self) {
        for (_, v) in self.regions.drain() {
            for r in v {
                host_free(r.fidx);
            }
        }
        self.hits.clear();
        self.failed.clear();
        self.stats.live = 0;
    }
}

impl Drop for VuJit {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(target_arch = "wasm32")]
mod host {
    #[link(wasm_import_module = "env")]
    extern "C" {
        pub fn jit_compile(ptr: *const u8, len: usize, out: *mut u32) -> i32;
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

fn hash_words(w: &[(u32, u32, u32)]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &(a, lo, hi) in w {
        for x in [a, lo, hi] {
            h ^= x as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

fn words_match(code: &[u8], w: &[(u32, u32, u32)]) -> bool {
    w.iter().all(|&(a, lo, hi)| {
        let a = a as usize;
        code[a..a + 4] == lo.to_le_bytes() && code[a + 4..a + 8] == hi.to_le_bytes()
    })
}

impl Vu {
    /// Count a write to micro memory (invalidates the JIT's validation of compiled code).
    #[inline]
    pub fn note_code_write(&mut self) {
        self.code_gen = self.code_gen.wrapping_add(1);
    }

    /// Compiled function for a run entering at `pc` (normal state), if any.
    fn jit_lookup(&mut self, pc: u32, de: bool, te: bool) -> Option<u32> {
        let key = pc | (de as u32) << 14 | (te as u32) << 15;
        let gen = self.code_gen;
        let code = &self.code;
        let j = &mut self.jit;
        if let Some(vs) = j.regions.get_mut(&key) {
            // Most recently used variant first.
            for k in 0..vs.len() {
                if vs[k].gen == gen {
                    return Some(vs[k].fidx);
                }
                if words_match(code, &vs[k].words) {
                    vs[k].gen = gen;
                    j.stats.revalidated += 1;
                    if k != 0 {
                        vs.swap(0, k);
                    }
                    return Some(vs[0].fidx);
                }
            }
        }
        if j.failed.get(&key) == Some(&gen) {
            return None;
        }
        let h = j.hits.entry(key).or_insert(0);
        *h += 1;
        if *h < j.threshold {
            return None;
        }
        *h = 0;
        match self.jit_compile(key, pc, de, te) {
            Some(f) => Some(f),
            None => {
                self.jit.failed.insert(key, gen);
                None
            }
        }
    }

    fn jit_compile(&mut self, key: u32, pc: u32, de: bool, te: bool) -> Option<u32> {
        let _p = crate::sprof::enter(crate::sprof::VU1_COMPILE);
        let plan = plan::region(&self.code, pc, de, te)?;
        let mut m = crate::ee::jit::wasm::Module::new();
        let im = emit::Imports::declare(&mut m);
        let t = m.sig(&[crate::ee::jit::wasm::I32; 5], &[crate::ee::jit::wasm::I32]);
        let body = emit::emit(&plan, im, self.float_accurate);
        m.func(t, body);
        let bin = m.encode();
        let mut idx = [0u32; 1];
        let j = &mut self.jit;
        if !host_compile(&bin, &mut idx) {
            j.stats.compile_fail += 1;
            return None;
        }
        j.stats.compiles += 1;
        j.stats.wasm_bytes += bin.len() as u64;
        let pairs = plan.blocks.iter().map(|b| b.pairs.len()).sum();
        let hash = hash_words(&plan.words);
        let r = Region { fidx: idx[0], words: plan.words, hash, gen: self.code_gen, pairs };
        if j.stats.live as usize >= MAX_LIVE {
            j.flush();
        }
        // The other variants of this entry did not match micro memory; they stay (a program
        // swapped back in is found again by its words), the least recently used one is
        // dropped when the list is full.
        let vs = j.regions.entry(key).or_default();
        if vs.len() >= MAX_VARIANTS {
            let old = vs.pop().unwrap();
            host_free(old.fidx);
            j.stats.invalidated += 1;
            j.stats.live -= 1;
        }
        let f = r.fidx;
        vs.insert(0, r);
        j.stats.live += 1;
        Some(f)
    }

    /// Diagnostics: content hashes and sizes of the compiled variants for entry `pc`.
    pub fn jit_describe(&self, pc: u32) -> String {
        let mut s = String::new();
        for (k, vs) in &self.jit.regions {
            if k & 0x3FFF == pc {
                for v in vs {
                    let cur = words_match(&self.code, &v.words);
                    s += &format!("{k:x}: hash {:016x} pairs {} words {} current {cur}\n", v.hash, v.pairs, v.words.len());
                }
            }
        }
        s
    }
}

/// Pipeline queues of `vu` -> `ctx`.
fn ctx_from_vu(ctx: &mut JitCtx, vu: &Vu) {
    debug_assert!(vu.flag_pipe.len() <= 8);
    ctx.ring_head = 0;
    ctx.ring_len = vu.flag_pipe.len() as u32;
    for (k, e) in vu.flag_pipe.iter().enumerate() {
        ctx.ring[k] = RingEnt { ready: e.ready, mac: e.mac.map_or(emit::NONE, |m| m as u32), clip: e.clip.unwrap_or(emit::NONE) };
    }
    match vu.q_pending {
        Some((t, v, f)) => (ctx.q_valid, ctx.q_t, ctx.q_v, ctx.q_f) = (1, t, v, f),
        None => ctx.q_valid = 0,
    }
    match vu.p_pending {
        Some((t, v)) => (ctx.p_valid, ctx.p_t, ctx.p_v) = (1, t, v),
        None => ctx.p_valid = 0,
    }
    match vu.vi_backup_prev {
        Some((r, old)) => (ctx.vi_prev_reg, ctx.vi_prev_old) = (r as u32, old as u32),
        None => (ctx.vi_prev_reg, ctx.vi_prev_old) = (0, 0),
    }
}

/// `ctx` -> pipeline queues of `vu`.
fn ctx_to_vu(ctx: &JitCtx, vu: &mut Vu) {
    vu.flag_pipe.clear();
    for k in 0..ctx.ring_len {
        let e = ctx.ring[((ctx.ring_head + k) & 7) as usize];
        vu.flag_pipe.push_back(FlagEntry {
            ready: e.ready,
            mac: (e.mac != emit::NONE).then_some(e.mac as u16),
            clip: (e.clip != emit::NONE).then_some(e.clip),
        });
    }
    vu.q_pending = (ctx.q_valid != 0).then_some((ctx.q_t, ctx.q_v, ctx.q_f));
    vu.p_pending = (ctx.p_valid != 0).then_some((ctx.p_t, ctx.p_v));
    vu.vi_backup_prev = (ctx.vi_prev_reg != 0).then_some((ctx.vi_prev_reg as usize, ctx.vi_prev_old as u16));
}

#[cfg(target_arch = "wasm32")]
type RegionFn = extern "C" fn(*mut Vu, *mut JitCtx, *mut u8, *mut Bus, u32) -> i32;

#[cfg(target_arch = "wasm32")]
fn call_region(fidx: u32, bus: &mut Bus, ctx: *mut JitCtx) -> i32 {
    let f: RegionFn = unsafe { core::mem::transmute::<usize, RegionFn>(fidx as usize) };
    let vu: *mut Vu = &mut bus.vu1;
    let data = bus.vu1.data.as_mut_ptr();
    f(vu, ctx, data, bus as *mut Bus, 0)
}

#[cfg(not(target_arch = "wasm32"))]
fn call_region(_fidx: u32, _bus: &mut Bus, _ctx: *mut JitCtx) -> i32 {
    unreachable!("no JIT host in native builds")
}

/// Is the JIT to be used for this VU1 run?
pub(crate) fn active(bus: &Bus) -> bool {
    bus.vu1.jit.enabled
}

/// Run VU1 (already `start`ed) to completion like `Vu::execute`. Returns the stop reason
/// and whether an XGKICK happened.
pub(crate) fn execute(bus: &mut Bus, de: bool, te: bool) -> (Stop, bool) {
    let max = MAX_INSTRUCTIONS;
    let mut kicked = false;
    bus.vu1.jit.kicked = false;
    bus.vu1.jit.stats.runs += 1;
    // The compiled code relies on pipeline invariants that hold at every pair boundary of
    // VU1 micro mode (see emit.rs); anything else is left to the interpreter.
    let usable = {
        let vu = &bus.vu1;
        let c = vu.cycles;
        vu.flag_pipe.is_empty() && vu.q_pending.is_none() && vu.p_pending.is_none() && vu.vf_ready.iter().all(|r| r.iter().all(|&t| t <= c.saturating_add(3)))
    };
    if !usable {
        bus.vu1.jit.stats.bypass += 1;
        let (vu, other) = (&mut bus.vu1, &mut bus.vu0);
        let mut c = Ctx { other, gs: &mut bus.gs, macro_mode: false, kicked: false };
        let _p = crate::sprof::enter(crate::sprof::VU1_INTERP);
        let stop = vu.execute(&mut c, max, de, te);
        return (stop, c.kicked);
    }
    let cmask = (bus.vu1.code.len() - 1) as u32 & !7;
    let mut count = 0u64;
    let mut end_after = false;
    let mut stop = Stop::Cap;
    let mut force_step = false;
    while bus.vu1.running {
        if count >= max {
            break;
        }
        let vu = &mut bus.vu1;
        let normal = !end_after && vu.next_pc == (vu.pc + 8) & cmask;
        let f = if normal && !force_step { vu.jit_lookup(vu.pc & cmask, de, te) } else { None };
        force_step = false;
        if let Some(fidx) = f {
            let ctx: *mut JitCtx = &mut *vu.jit.ctx;
            {
                let c = unsafe { &mut *ctx };
                ctx_from_vu(c, vu);
                c.count = count as u32;
                c.max = max as u32;
                c.end_after = 0;
            }
            vu.jit.stats.calls += 1;
            let code = {
                let _p = crate::sprof::enter(crate::sprof::VU1_JIT);
                call_region(fidx, bus, ctx)
            };
            let vu = &mut bus.vu1;
            let c = unsafe { &*ctx };
            ctx_to_vu(c, vu);
            vu.jit.stats.pairs_jit += c.count as u64 - count;
            count = c.count as u64;
            end_after = c.end_after != 0;
            match code {
                emit::EXIT_END => {
                    stop = Stop::End;
                    vu.running = false;
                    break;
                }
                emit::EXIT_CAP => {
                    vu.jit.stats.cap_exits += 1;
                    force_step = true;
                }
                _ => {}
            }
            continue;
        }
        count += 1;
        bus.vu1.jit.stats.pairs_interp += 1;
        let (vu, other) = (&mut bus.vu1, &mut bus.vu0);
        let mut c = Ctx { other, gs: &mut bus.gs, macro_mode: false, kicked: false };
        let _p = crate::sprof::enter(crate::sprof::VU1_INTERP);
        let s = vu.step(&mut c, de, te, &mut end_after);
        drop(_p);
        kicked |= c.kicked;
        if let Some(s) = s {
            stop = s;
            break;
        }
    }
    let vu = &mut bus.vu1;
    vu.finish_run();
    (stop, kicked || vu.jit.kicked)
}

// ---- helpers called by generated code ------------------------------------------------------

/// XGKICK from compiled code.
///
/// # Safety
/// Called only by generated code with a valid bus pointer.
#[no_mangle]
pub unsafe extern "C" fn ps2vu1_xgkick(bus: *mut Bus, qaddr: u32) {
    let bus = &mut *bus;
    let (vu, other) = (&mut bus.vu1, &mut bus.vu0);
    let mut c = Ctx { other, gs: &mut bus.gs, macro_mode: false, kicked: false };
    vu.xgkick(&mut c, qaddr as u16);
    vu.jit.kicked = true;
}

/// EFU result (`lower.rs` `efu`) of VF `fs` for lower table index `idx`.
///
/// # Safety
/// Called only by generated code with a valid VU pointer.
#[no_mangle]
pub unsafe extern "C" fn ps2vu1_efu(vu: *mut Vu, idx: u32, fs: u32, fsf: u32) -> u32 {
    let vu = &*vu;
    super::lower::efu(idx, vu.vf[(fs & 31) as usize], (fsf & 3) as usize)
}
