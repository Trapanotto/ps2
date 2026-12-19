//! Exact save states: `System::save_state` / `System::load_state`.
//!
//! A small hand-written binary format (little endian, no external crates). Every device
//! implements [`Snap`]: `save` appends its state, `load` overwrites it in place. Impls are
//! written by destructuring the struct exhaustively (`snap_struct!`), so adding a field to a
//! saved struct is a compile error until it is either saved or listed under `skip`.
//!
//! Not saved (re-supplied by the caller or rebuilt after loading):
//! * the BIOS ROM (`Bus::bios`; the caller boots the same BIOS before loading) and the disc
//!   image (`Cdvd::disc`; the caller inserts the same disc; the drive state is saved);
//! * derived caches: decoded EE blocks (`Ee::blocks`, `Bus::code` page tracking), the EE and
//!   VU1 JIT code caches, the MMU's host page tables (rebuilt from the TLB), the GS texture
//!   cache and the WebGPU recorder;
//! * EE idle-skip heuristics: the per-block give-up counters live in the block cache and the
//!   polling-loop probe (`Ee::probe`) restarts. Fast-forwarding is timing-neutral by design
//!   (see `system.rs`), so this changes only which loops get skipped, never the guest state
//!   (checked by the tests below and by `examples/bios.rs --save-state / --load-state`);
//! * front-end settings and diagnostics: `System::ee_mode`, profiling, statistics, traces,
//!   recorders, the host audio output ring.
//!
//! Loading keeps allocations whose size does not change (EE RAM keeps its address, which the
//! MMU tables refer to). On error the machine is left in an unspecified state.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;

use crate::system::System;

const MAGIC: &[u8; 8] = b"PS2SNAP\0";
/// Bump when the layout changes.
const VERSION: u32 = 1;

pub type Res = Result<(), String>;

#[derive(Default)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    #[inline]
    pub fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    #[inline]
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.buf.len() - self.pos < n {
            return Err(format!("save state truncated at offset {}", self.pos));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    #[inline]
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.bytes(N)?.try_into().unwrap())
    }
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
    /// A length prefix (u64), checked against the remaining data (`min_size` bytes per item).
    fn len(&mut self, min_size: usize) -> Result<usize, String> {
        let n = u64::from_le_bytes(self.arr()?);
        if n.saturating_mul(min_size as u64) > self.remaining() as u64 {
            return Err(format!("save state: bad length {n} at offset {}", self.pos - 8));
        }
        Ok(n as usize)
    }
}

/// Serialisable state (see the module docs).
pub trait Snap {
    fn save(&self, w: &mut Writer);
    fn load(&mut self, r: &mut Reader) -> Res;
    /// Bulk variants for slices (overridden by `u8`).
    #[inline]
    fn save_slice(s: &[Self], w: &mut Writer)
    where
        Self: Sized,
    {
        for x in s {
            x.save(w);
        }
    }
    #[inline]
    fn load_slice(s: &mut [Self], r: &mut Reader) -> Res
    where
        Self: Sized,
    {
        for x in s {
            x.load(r)?;
        }
        Ok(())
    }
}

macro_rules! snap_int {
    ($($t:ty),*) => {$(
        impl Snap for $t {
            #[inline]
            fn save(&self, w: &mut Writer) {
                w.bytes(&self.to_le_bytes());
            }
            #[inline]
            fn load(&mut self, r: &mut Reader) -> Res {
                *self = <$t>::from_le_bytes(r.arr()?);
                Ok(())
            }
        }
    )*};
}
snap_int!(i8, u16, i16, u32, i32, u64, i64, u128, i128);

impl Snap for u8 {
    #[inline]
    fn save(&self, w: &mut Writer) {
        w.buf.push(*self);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        *self = r.bytes(1)?[0];
        Ok(())
    }
    fn save_slice(s: &[Self], w: &mut Writer) {
        w.bytes(s);
    }
    fn load_slice(s: &mut [Self], r: &mut Reader) -> Res {
        s.copy_from_slice(r.bytes(s.len())?);
        Ok(())
    }
}

impl Snap for usize {
    #[inline]
    fn save(&self, w: &mut Writer) {
        (*self as u64).save(w);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        let v = u64::from_le_bytes(r.arr()?);
        *self = usize::try_from(v).map_err(|_| format!("save state: usize {v} out of range"))?;
        Ok(())
    }
}

impl Snap for bool {
    #[inline]
    fn save(&self, w: &mut Writer) {
        w.buf.push(*self as u8);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        *self = match r.bytes(1)?[0] {
            0 => false,
            1 => true,
            v => return Err(format!("save state: bad bool {v}")),
        };
        Ok(())
    }
}

impl Snap for f32 {
    #[inline]
    fn save(&self, w: &mut Writer) {
        self.to_bits().save(w);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        *self = f32::from_bits(u32::from_le_bytes(r.arr()?));
        Ok(())
    }
}

impl Snap for f64 {
    #[inline]
    fn save(&self, w: &mut Writer) {
        self.to_bits().save(w);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        *self = f64::from_bits(u64::from_le_bytes(r.arr()?));
        Ok(())
    }
}

impl Snap for String {
    fn save(&self, w: &mut Writer) {
        self.len().save(w);
        w.bytes(self.as_bytes());
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        let n = r.len(1)?;
        *self = String::from_utf8(r.bytes(n)?.to_vec()).map_err(|_| "save state: bad string".to_string())?;
        Ok(())
    }
}

impl<T: Snap, const N: usize> Snap for [T; N] {
    #[inline]
    fn save(&self, w: &mut Writer) {
        T::save_slice(self, w);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        T::load_slice(self, r)
    }
}

/// Fixed-size slices (boxed slices): the length must match.
impl<T: Snap> Snap for [T] {
    fn save(&self, w: &mut Writer) {
        self.len().save(w);
        T::save_slice(self, w);
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        let n = r.len(0)?;
        if n != self.len() {
            return Err(format!("save state: slice length {n}, expected {}", self.len()));
        }
        T::load_slice(self, r)
    }
}

impl<T: Snap + ?Sized> Snap for Box<T> {
    #[inline]
    fn save(&self, w: &mut Writer) {
        (**self).save(w);
    }
    #[inline]
    fn load(&mut self, r: &mut Reader) -> Res {
        (**self).load(r)
    }
}

/// Vectors keep their allocation when the length does not change.
impl<T: Snap + Default> Snap for Vec<T> {
    fn save(&self, w: &mut Writer) {
        self.len().save(w);
        T::save_slice(self, w);
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        let n = r.len(1)?;
        if n != self.len() {
            self.clear();
            self.resize_with(n, T::default);
        }
        T::load_slice(self, r)
    }
}

impl<T: Snap + Default> Snap for VecDeque<T> {
    fn save(&self, w: &mut Writer) {
        self.len().save(w);
        for x in self {
            x.save(w);
        }
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        let n = r.len(1)?;
        self.clear();
        for _ in 0..n {
            let mut x = T::default();
            x.load(r)?;
            self.push_back(x);
        }
        Ok(())
    }
}

impl<T: Snap + Default> Snap for Option<T> {
    fn save(&self, w: &mut Writer) {
        match self {
            None => w.buf.push(0),
            Some(x) => {
                w.buf.push(1);
                x.save(w);
            }
        }
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        match r.bytes(1)?[0] {
            0 => *self = None,
            1 => self.get_or_insert_with(T::default).load(r)?,
            v => return Err(format!("save state: bad option tag {v}")),
        }
        Ok(())
    }
}

/// Maps are written sorted by key (byte-identical output for identical contents).
impl<K: Snap + Default + Ord + Hash + Eq + Clone, V: Snap + Default> Snap for HashMap<K, V> {
    fn save(&self, w: &mut Writer) {
        let mut keys: Vec<&K> = self.keys().collect();
        keys.sort();
        keys.len().save(w);
        for k in keys {
            k.save(w);
            self[k].save(w);
        }
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        let n = r.len(1)?;
        self.clear();
        for _ in 0..n {
            let mut k = K::default();
            k.load(r)?;
            let mut v = V::default();
            v.load(r)?;
            self.insert(k, v);
        }
        Ok(())
    }
}

impl<K: Snap + Default + Ord + Hash + Eq + Clone> Snap for HashSet<K> {
    fn save(&self, w: &mut Writer) {
        let mut keys: Vec<&K> = self.iter().collect();
        keys.sort();
        keys.len().save(w);
        for k in keys {
            k.save(w);
        }
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        let n = r.len(1)?;
        self.clear();
        for _ in 0..n {
            let mut k = K::default();
            k.load(r)?;
            self.insert(k);
        }
        Ok(())
    }
}

macro_rules! snap_tuple {
    ($($n:tt $t:ident),*) => {
        impl<$($t: Snap),*> Snap for ($($t,)*) {
            #[inline]
            fn save(&self, w: &mut Writer) {
                $(self.$n.save(w);)*
            }
            #[inline]
            fn load(&mut self, r: &mut Reader) -> Res {
                $(self.$n.load(r)?;)*
                Ok(())
            }
        }
    };
}
snap_tuple!(0 A, 1 B);
snap_tuple!(0 A, 1 B, 2 C);
snap_tuple!(0 A, 1 B, 2 C, 3 D);
snap_tuple!(0 A, 1 B, 2 C, 3 D, 4 E);
snap_tuple!(0 A, 1 B, 2 C, 3 D, 4 E, 5 F);
snap_tuple!(0 A, 1 B, 2 C, 3 D, 4 E, 5 F, 6 G);

/// `snap_struct!(Type { saved fields } skip { unsaved fields });` implements [`Snap`] by
/// exhaustive destructuring (every field must be listed in one of the two groups). Skipped
/// fields are left untouched by `load`. `skip_test { .. }` lists skipped fields that exist only
/// in test builds (`#[cfg(test)]`).
macro_rules! snap_struct {
    ($t:ty { $($f:ident),* $(,)? } $(skip { $($s:ident),* $(,)? })? $(skip_test { $($ts:ident),* $(,)? })?) => {
        impl $crate::savestate::Snap for $t {
            fn save(&self, w: &mut $crate::savestate::Writer) {
                let Self { $($f,)* $($($s: _,)*)? $($(#[cfg(test)] $ts: _,)*)? } = self;
                $($crate::savestate::Snap::save($f, w);)*
            }
            fn load(&mut self, r: &mut $crate::savestate::Reader) -> $crate::savestate::Res {
                let Self { $($f,)* $($($s: _,)*)? $($(#[cfg(test)] $ts: _,)*)? } = self;
                $($crate::savestate::Snap::load($f, r)?;)*
                Ok(())
            }
        }
    };
}
pub(crate) use snap_struct;

/// `snap_enum!(Type { A, B, C });` for field-less enums (all variants must be listed).
macro_rules! snap_enum {
    ($t:ty { $($v:ident),* $(,)? }) => {
        impl $crate::savestate::Snap for $t {
            fn save(&self, w: &mut $crate::savestate::Writer) {
                let mut i = 0u8;
                $(
                    if matches!(self, Self::$v) {
                        $crate::savestate::Snap::save(&i, w);
                        return;
                    }
                    i += 1;
                )*
                let _ = i;
                unreachable!()
            }
            fn load(&mut self, r: &mut $crate::savestate::Reader) -> $crate::savestate::Res {
                // Compile-time exhaustiveness check.
                match self { $(Self::$v => {})* }
                let mut tag = 0u8;
                $crate::savestate::Snap::load(&mut tag, r)?;
                let mut i = 0u8;
                $(
                    if tag == i {
                        *self = Self::$v;
                        return Ok(());
                    }
                    i += 1;
                )*
                let _ = i;
                Err(format!("save state: bad {} tag {tag}", stringify!($t)))
            }
        }
    };
}
pub(crate) use snap_enum;

// ---- types with public fields ----------------------------------------------------------------

snap_struct!(crate::bus::Bus {
    ram, scratchpad, sched, intc, timers, dmac, gif, gs, hle, iop, sif, vif, vu0, vu1, ipu, tty,
    pad_buttons, io_misc, mch_ricm, mch_drd, rdram_sdevid, iop_epoch, mmu
} skip { bios, io_unknown, code });

snap_struct!(crate::ee::Ee {
    gpr, pc, next_pc, hi, lo, sa, cop0, pcr, pcr_count, fpr, facc, fcr31, in_delay_slot, branch_pending, halted,
    cur_pc, blk_limit, blk_hard, blk_target, count_base, io_impure, blk_cont, iop_sync, trap_lo,
    trap_len
} skip { block_max, idle_skip, blocks, probe, probing, stats, hot, sample, hard_hist, io_hist, jit, jio, float_accurate });

snap_struct!(crate::ee::tlb::Tlb { mask, hi, lo0, lo1, g });
snap_struct!(crate::ee::tlb::Fault { code, tlb, refill, vaddr });
snap_enum!(crate::ee::tlb::Mode { Kernel, Supervisor, User });

snap_struct!(crate::intc::Intc { stat, mask, vblank_at });
snap_struct!(crate::sif::Sif { mscom, smcom, msflg, smflg, ctrl, bd6, fifo0, fifo1 });
snap_struct!(crate::fastboot::FastBoot { enabled, armed, debug_break, started });

snap_struct!(crate::vu::Vu {
    id, code, data, vf, vi, acc, q, p, i, r, mac, status, clip, pc, tpc, cmsar, fbrst, running,
    stopped_d, stopped_t, top, itop, cycles, xgkick_addr, next_pc, flag_pipe, q_pending, p_pending,
    vf_ready, vi_backup_prev, vi_backup_cur, code_gen
} skip { jit, float_accurate });
snap_struct!(crate::vu::FlagEntry { ready, mac, clip });

snap_struct!(crate::ipu::csc::Thresholds { th0, th1 });

snap_struct!(crate::iop::IopState {
    ram, scratch, intc, timers, dma, cdvd, spu2, sio2, tty, io_misc
} skip { io_unknown });
snap_struct!(crate::iop::intc::Intc { stat, mask, ctrl });
snap_struct!(crate::iop::dma::Dma { ch, dpcr, dicr, dpcr2, dicr2, dmacen, dmacinten });
snap_struct!(crate::iop::dma::Chan { madr, bcr, chcr, tadr, busy, pkt, words_left, tag_end, adma });
snap_struct!(crate::iop::cdvd::Drive {
    timing, tray_open, detecting, status, sticky, spinning, pos, read, stalled, break_req, fifo,
    fifo_final, retry, spindle, key, key_xor, dec_set
} skip { stats });
snap_struct!(crate::iop::cdvd::ReadOp { kind, next, left, block });
snap_struct!(crate::iop::cdvd::MagicGate { buffer, maxsize, datatype, kbit, kcon });
snap_enum!(crate::iop::cdvd::Timing { Fast, Accurate });
snap_enum!(crate::iop::cdvd::ReadKind { Cd, Cdda, Dvd });
snap_struct!(crate::iop::spu2::Spu2 { regs, sram, irq_flag, mix } skip { acc });
snap_struct!(crate::iop::spu2::mixer::IrqWatch { addr, hits });
snap_enum!(crate::iop::spu2::envelope::Phase { Off, Attack, Decay, Sustain, Release });
snap_struct!(crate::iop::sio2::Sio2 {
    send3, send1, send2, fifo_in, fifo_out, ctrl, recv1, recv2, recv3, istat, pads, cards,
    dma_in_len, pending_out, sio0
} skip { trace_on, trace });
snap_struct!(crate::iop::pad::Pad { connected, config, analog, locked, mask, mapping, rumble, rx, ry, lx, ly });

impl Default for crate::iop::cdvd::ReadOp {
    fn default() -> Self {
        Self { kind: crate::iop::cdvd::ReadKind::Cd, next: 0, left: 0, block: 0 }
    }
}
impl Default for crate::vu::FlagEntry {
    fn default() -> Self {
        Self { ready: 0, mac: None, clip: None }
    }
}

impl Default for crate::scheduler::Event {
    fn default() -> Self {
        Self::HBlank
    }
}

impl Snap for crate::scheduler::Event {
    fn save(&self, w: &mut Writer) {
        use crate::scheduler::Event as E;
        let (tag, arg): (u8, u32) = match *self {
            E::HBlank => (0, 0),
            E::Timer(n) => (1, n as u32),
            E::Dmac(n) => (2, n as u32),
            E::Hle(n) => (3, n),
            E::IopTimer(n) => (4, n as u32),
            E::IopDma(n) => (5, n as u32),
            E::Sif(n) => (6, n as u32),
            E::Cdvd(n) => (7, n as u32),
            E::Spu2(n) => (8, n as u32),
            E::Sio2(n) => (9, n as u32),
            E::Vif(n) => (10, n as u32),
            E::Ipu => (11, 0),
        };
        tag.save(w);
        arg.save(w);
    }
    fn load(&mut self, r: &mut Reader) -> Res {
        use crate::scheduler::Event as E;
        let (mut tag, mut arg) = (0u8, 0u32);
        tag.load(r)?;
        arg.load(r)?;
        let b = arg as u8;
        *self = match tag {
            0 => E::HBlank,
            1 => E::Timer(b),
            2 => E::Dmac(b),
            3 => E::Hle(arg),
            4 => E::IopTimer(b),
            5 => E::IopDma(b),
            6 => E::Sif(b),
            7 => E::Cdvd(b),
            8 => E::Spu2(b),
            9 => E::Sio2(b),
            10 => E::Vif(b),
            11 => E::Ipu,
            _ => return Err(format!("save state: bad event tag {tag}")),
        };
        Ok(())
    }
}

impl crate::ee::Ee {
    /// After `load_state`: drop decoded blocks and compiled code (they are rebuilt from
    /// memory on demand) and any polling-loop probe in progress (it restarts; skipping is
    /// timing-neutral, see `system.rs`).
    fn after_state_load(&mut self, bus: &mut crate::bus::Bus) {
        self.probing = false;
        bus.code.probe = false;
        bus.code.probe_dirty = false;
        bus.code.probe_ext = false;
        let mut arena = std::mem::take(&mut self.blocks.arena);
        self.flush_blocks(bus, &mut arena);
        self.blocks.arena = arena;
        self.jit.flush();
    }
}

// ---- System ----------------------------------------------------------------------------------

/// FNV-1a 64.
fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn blob<T: Snap + ?Sized>(x: &T) -> Vec<u8> {
    let mut w = Writer::default();
    x.save(&mut w);
    w.buf
}

impl System {
    /// Serialise the whole machine state (see the module docs for what is not included).
    pub fn save_state(&self) -> Vec<u8> {
        let mut w = Writer { buf: Vec::with_capacity(48 << 20) };
        w.bytes(MAGIC);
        VERSION.save(&mut w);
        self.save(&mut w);
        w.buf
    }

    /// Restore a state written by `save_state`. Boot the same BIOS (`boot_bios`) and insert
    /// the same disc first: neither is part of the state. Front-end settings (`ee_mode`, JIT
    /// switches, profiling, traces, recorders) are kept. On error the machine state is
    /// unspecified (boot again).
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        let mut r = Reader::new(data);
        if r.bytes(8)? != MAGIC {
            return Err("not a save state".into());
        }
        let mut v = 0u32;
        v.load(&mut r)?;
        if v != VERSION {
            return Err(format!("save state version {v}, expected {VERSION}"));
        }
        self.load(&mut r)?;
        if r.remaining() != 0 {
            return Err(format!("save state: {} trailing bytes", r.remaining()));
        }
        self.after_state_load();
        Ok(())
    }

    /// Rebuild or drop everything derived from the loaded state.
    fn after_state_load(&mut self) {
        let bus = &mut self.bus;
        bus.mmu.after_state_load();
        bus.code.invalidate_all();
        self.ee.after_state_load(bus);
        bus.vu0.jit.flush();
        bus.vu1.jit.flush();
        bus.gs.after_state_load();
    }

    /// Per-component hashes of the serialised state (diagnostics: find what diverges).
    pub fn state_components(&self) -> Vec<(&'static str, u64)> {
        let b = &self.bus;
        let i = &b.iop;
        vec![
            ("ee", fnv(&blob(&self.ee))),
            ("ee_regs", {
                let e = &self.ee;
                fnv(&blob(&((&e.gpr, &e.pc, &e.next_pc, &e.hi, &e.lo, &e.sa), (&e.cop0, &e.fpr, &e.facc, &e.fcr31, &e.in_delay_slot, &e.branch_pending, &e.halted))))
            }),
            ("ee_blk", {
                let e = &self.ee;
                fnv(&blob(&(&e.cur_pc, &e.blk_limit, &e.blk_hard, &e.blk_target, &e.count_base, &e.io_impure, &e.blk_cont)))
            }),
            ("iop_cpu", fnv(&blob(&self.iop))),
            ("ee_ram", fnv(&b.ram)),
            ("scratchpad", fnv(&b.scratchpad)),
            ("sched", fnv(&blob(&b.sched))),
            ("intc", fnv(&blob(&b.intc))),
            ("timers", fnv(&blob(&b.timers))),
            ("dmac", fnv(&blob(&b.dmac))),
            ("gif", fnv(&blob(&b.gif))),
            ("gs", fnv(&blob(&b.gs))),
            ("hle", fnv(&blob(&b.hle))),
            ("sif", fnv(&blob(&b.sif))),
            ("vif", fnv(&blob(&b.vif))),
            ("vu0", fnv(&blob(&b.vu0))),
            ("vu1", fnv(&blob(&b.vu1))),
            ("ipu", fnv(&blob(&b.ipu))),
            ("mmu", fnv(&blob(&b.mmu))),
            ("bus_misc", fnv(&blob(&(&b.pad_buttons, &b.io_misc, &b.mch_ricm, &b.mch_drd, &b.rdram_sdevid, &b.iop_epoch)))),
            ("iop_ram", fnv(&i.ram)),
            ("iop_dev", fnv(&blob(&(&i.scratch, &i.intc, &i.timers, &i.dma, &i.sio2, &i.io_misc)))),
            ("cdvd", fnv(&blob(&i.cdvd))),
            ("spu2", fnv(&blob(&i.spu2))),
            ("tty", fnv(&blob(&(&b.tty, &i.tty)))),
            ("system", fnv(&blob(&(&self.scanline, &self.frame, &self.fast_boot)))),
            ("fb", fnv(&self.fb)),
            ("all", fnv(&self.save_state())),
        ]
    }
}

impl<T: Snap + ?Sized> Snap for &T {
    fn save(&self, w: &mut Writer) {
        (**self).save(w);
    }
    fn load(&mut self, _r: &mut Reader) -> Res {
        Err("save state: cannot load into a shared reference".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo() -> System {
        let elf = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/web/demo.elf")).expect("web/demo.elf");
        let mut sys = System::new();
        sys.load_elf(&elf).expect("load");
        sys
    }

    fn fb_hash(sys: &System) -> u64 {
        fnv(&sys.fb)
    }

    /// Run N frames, save, run M more; a fresh machine loaded from the state and run M frames
    /// must end in exactly the same state.
    #[test]
    fn demo_save_load_is_exact() {
        let (n, m) = (40, 50);
        let mut a = demo();
        for _ in 0..n {
            a.run_frame();
        }
        let st = a.save_state();
        // Saving is pure: a second save is identical.
        assert!(st == a.save_state());
        for _ in 0..m {
            a.run_frame();
        }
        let mut b = System::new();
        b.load_state(&st).expect("load_state");
        // A loaded machine saves back to the same bytes.
        assert!(b.save_state() == st, "load/save round trip");
        for _ in 0..m {
            b.run_frame();
        }
        assert_eq!(a.frame, b.frame);
        assert_eq!(a.state_hash(), b.state_hash(), "state hash");
        assert_eq!(fb_hash(&a), fb_hash(&b), "framebuffer");
        let (ca, cb) = (a.state_components(), b.state_components());
        for (x, y) in ca.iter().zip(&cb) {
            assert_eq!(x, y, "component {}", x.0);
        }
        assert!(a.save_state() == b.save_state(), "whole state");
    }

    /// Loading over a machine that already ran (not a fresh one) gives the same result.
    #[test]
    fn demo_load_over_running_machine() {
        let mut a = demo();
        for _ in 0..30 {
            a.run_frame();
        }
        let st = a.save_state();
        for _ in 0..20 {
            a.run_frame();
        }
        let mut b = demo();
        for _ in 0..55 {
            b.run_frame();
        }
        b.load_state(&st).expect("load_state");
        for _ in 0..20 {
            b.run_frame();
        }
        assert!(a.save_state() == b.save_state(), "whole state");
    }

    #[test]
    fn rejects_garbage() {
        let mut s = System::new();
        assert!(s.load_state(b"nope").is_err());
        let mut st = demo().save_state();
        st.truncate(st.len() - 1);
        assert!(System::new().load_state(&st).is_err());
    }
}
