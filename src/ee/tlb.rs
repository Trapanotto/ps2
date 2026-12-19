//! R5900 TLB and the virtual-page lookup tables used by every EE execution path.
//!
//! # Architecture (EE Core User's Manual, ch. 5)
//!
//! 48 fully associative entries, each mapping an even/odd pair of pages (4 KiB .. 16 MiB,
//! `PageMask`) of one ASID (or all, `G`). kuseg (0x0000_0000..0x7FFF_FFFF), ksseg
//! (0xC000_0000..) and kseg3 (0xE000_0000..) are mapped; kseg0 / kseg1 (0x8000_0000..
//! 0xBFFF_FFFF) are unmapped windows on the first 512 MiB of the physical space. With
//! `Status.ERL` set kuseg is unmapped as well (identity). User mode may only use kuseg,
//! supervisor mode kuseg and ksseg; anything else is an address error. R5900 specific: the
//! `S` bit (EntryLo0 bit 31) makes the entry's even page the 16 KiB scratchpad.
//!
//! # Lookup tables
//!
//! The architectural TLB (`Mmu::tlb`) is authoritative; `translate` implements it with all
//! its exceptions. For speed, every 4 KiB virtual page has a word in a read table and a
//! write table: the *host address delta* (`host page address - virtual page address`) when
//! the page is plain RAM or scratchpad and accessible, or 0 ("slow path": I/O, ROM, VU
//! memory, unmapped, invalid, not dirty for writes, kernel-only). A fast access is therefore
//! one table load plus one test: `host = vaddr + table[vaddr >> 12]`. (A real delta of 0 is
//! stored as 0 too: the slow path handles that page, correctly but slower.) There are two
//! table sets: kernel (all segments) and user/supervisor (kuseg only, the upper half stays
//! 0 so that `translate` raises the address errors); `rt` / `wt` point at the active pair.
//!
//! The tables are updated incrementally: TLBWI / TLBWR recompute the pages of the old and
//! the new entry, an ASID change (only if a non-global entry exists) and an ERL change
//! recompute the mapped segments. The execution engines read them directly (the JIT reads
//! the active table addresses once per region call; mode changes always end a region).
//!
//! # Decoded code
//!
//! Blocks and JIT regions are keyed by virtual pc and validated against the generation of
//! the physical RAM page they were decoded from. Virtual pages whose translation depends on
//! the TLB and that hold decoded code are remembered (`code`); when a TLB change gives such
//! a page a different translation, `code_flush` asks the EE to drop all decoded code (block
//! cache and JIT) before it looks up the next block. Instructions that change translations
//! (TLBWI/TLBWR/TLBR, MTC0 EntryHi with a new ASID) end the block they are in.

use crate::bus::RAM_SIZE;

pub const ENTRIES: usize = 48;
/// Number of 4 KiB virtual pages.
pub const VPAGES: usize = 1 << 20;
/// First vpage above kuseg / first vpage of ksseg.
const KUSEG_END: u32 = 0x8_0000;
const KSSEG: u32 = 0xC_0000;
/// "Physical" address of the scratchpad (as understood by `Bus::read_phys*`).
pub const SPR_PHYS: u32 = 0x7000_0000;

/// Exception codes (Cause.ExcCode) raised by the MMU.
pub const EXC_MOD: u8 = 1;
pub const EXC_TLBL: u8 = 2;
pub const EXC_TLBS: u8 = 3;
pub const EXC_ADEL: u8 = 4;
pub const EXC_ADES: u8 = 5;

/// One TLB entry as written by TLBWI / TLBWR (`g`: EntryLo0.G & EntryLo1.G).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tlb {
    pub mask: u32,
    pub hi: u32,
    pub lo0: u32,
    pub lo1: u32,
    pub g: bool,
}

impl Tlb {
    /// An entry that never matches (VPN2 in kseg0, which is not translated).
    pub const fn unused(i: usize) -> Self {
        Tlb { mask: 0, hi: 0x8000_0000 + ((i as u32) << 13), lo0: 0, lo1: 0, g: false }
    }
    /// The scratchpad entry (EntryLo0.S).
    #[inline]
    fn spr(&self) -> bool {
        self.lo0 & 0x8000_0000 != 0
    }
    /// Page size (half of the even + odd pair; covers non-contiguous masks too).
    #[inline]
    fn half(&self) -> u32 {
        // round up to a power of two (a valid PageMask already is one minus 1)
        (((self.mask | 0x1FFF) as u64 + 1).next_power_of_two() >> 1) as u32
    }
    /// Address bits inside the region the entry covers. A scratchpad entry always covers the
    /// whole 16 KiB scratchpad, whatever PageMask says: the PS2 kernel maps it with
    /// PageMask 0 (4 KiB pages) and then uses all of 0x7000_0000..0x7000_3FFF (its boot
    /// stack is at 0x7000_3FF0).
    #[inline]
    fn amask(&self) -> u32 {
        (self.mask | 0x1FFF) | if self.spr() { 0x3FFF } else { 0 }
    }
    /// Size of the covered region.
    #[inline]
    fn span(&self) -> u32 {
        ((self.amask() as u64 + 1).next_power_of_two().min(1 << 31)) as u32
    }
    #[inline]
    fn vmask(&self) -> u32 {
        !self.amask()
    }
    /// EntryLo (V / D flags) and physical address (`SPR_PHYS + offset` for the scratchpad)
    /// of `va`, which this entry hits.
    #[inline]
    fn map(&self, va: u32) -> (u32, u32) {
        let off = va & self.amask();
        if self.spr() && off < 0x4000 {
            return (self.lo0, SPR_PHYS | off);
        }
        let half = self.half();
        let lo = if va & half != 0 { self.lo1 } else { self.lo0 };
        (lo, ((((lo >> 6) & 0xF_FFFF) << 12) & !(half - 1) | (va & (half - 1))) & 0x1FFF_FFFF)
    }
    /// Does this entry translate `va` for `asid`?
    #[inline]
    fn hit(&self, va: u32, asid: u8) -> bool {
        (va & self.vmask()) == (self.hi & self.vmask()) && (self.g || (self.hi & 0xFF) as u8 == asid)
    }
    /// Virtual address range [base, base + span) if the entry can map anything.
    fn range(&self) -> Option<(u32, u64)> {
        let span = self.span() as u64;
        let base = self.hi & !(span as u32).wrapping_sub(1) & 0xFFFF_E000;
        let seg = base >> 29;
        // VPN2 entirely in kseg0 / kseg1: never consulted.
        if (seg == 4 || seg == 5) && base as u64 + span <= 0xC000_0000 {
            return None;
        }
        Some((base, span))
    }
}

/// Privilege level (Status.KSU unless EXL/ERL force kernel mode).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Kernel,
    Supervisor,
    User,
}

/// A failed translation: exception code, faulting address and whether it is a TLB
/// exception (EntryHi / Context are updated) and a refill (no matching entry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub code: u8,
    pub tlb: bool,
    pub refill: bool,
    pub vaddr: u32,
}

/// Diagnostics counters.
#[derive(Default, Clone, Copy, Debug)]
pub struct TlbStats {
    pub writes: u64,
    pub reads: u64,
    pub probes: u64,
    pub refills: u64,
    pub invalid: u64,
    pub modified: u64,
    pub addr_errors: u64,
    /// Full recomputations of the mapped segments (ASID / ERL / mode tables).
    pub rebuilds: u64,
    /// Decoded-code flushes caused by translation changes.
    pub code_flushes: u64,
    /// Slow-path translations through the TLB (I/O through kuseg, misses).
    pub slow: u64,
}

pub struct Mmu {
    pub tlb: [Tlb; ENTRIES],
    /// Active read / write tables (addresses of the first element, see the module docs).
    pub(crate) rt: usize,
    pub(crate) wt: usize,
    kr: Vec<usize>,
    kw: Vec<usize>,
    ur: Vec<usize>,
    uw: Vec<usize>,
    /// Host addresses of EE RAM and scratchpad the deltas refer to.
    ram: usize,
    spr: usize,
    pub asid: u8,
    pub mode: Mode,
    pub erl: bool,
    /// Status / EntryHi bits the state above was derived from (`Ee::sync_mmu`).
    pub(crate) key: u32,
    /// Virtual pages with TLB-dependent translation that hold decoded code.
    code: Vec<u64>,
    code_any: bool,
    /// Decoded code must be dropped before the next block lookup.
    pub code_flush: bool,
    /// Recent slow-path translations (I/O through mapped segments, ROM ...): direct-mapped
    /// by virtual page, `(tag, physical page)` with tag `(vpage << 1 | write) + 1` (0: empty).
    /// Cleared whenever any translation may change.
    tc: Box<[(u32, u32); TC_SIZE]>,
    tc_used: bool,
    /// Last fault (read by the exception entry).
    pub fault: Fault,
    pub stats: TlbStats,
}

/// `Ee::sync_mmu` key: Status EXL/ERL/KSU and EntryHi.ASID.
#[inline(always)]
pub fn state_key(status: u32, entryhi: u32) -> u32 {
    (status & 0x1E) | (entryhi & 0xFF) << 8
}

const RESET_KEY: u32 = 0x4; // ERL set, ASID 0
const TC_SIZE: usize = 256;

impl Mmu {
    /// Reset state: no valid entry, kernel mode with ERL set (as `Ee::reset`).
    pub fn new(ram: usize, spr: usize) -> Self {
        let mut m = Mmu {
            tlb: core::array::from_fn(Tlb::unused),
            rt: 0,
            wt: 0,
            kr: vec![0; VPAGES],
            kw: vec![0; VPAGES],
            ur: Vec::new(),
            uw: Vec::new(),
            ram,
            spr,
            asid: 0,
            mode: Mode::Kernel,
            erl: true,
            key: RESET_KEY,
            code: vec![0; VPAGES / 64],
            code_any: false,
            code_flush: false,
            tc: Box::new([(0, 0); TC_SIZE]),
            tc_used: false,
            fault: Fault::default(),
            stats: TlbStats::default(),
        };
        // kseg0 / kseg1: fixed windows on RAM.
        for vp in 0x8_0000..0xC_0000u32 {
            let d = m.direct((vp << 12) & 0x1FFF_FFFF, vp);
            m.kr[vp as usize] = d;
            m.kw[vp as usize] = d;
        }
        m.fill_erl_kuseg();
        m.select();
        m
    }

    /// Host delta for virtual page `vp` mapped to physical `phys` (0 if not RAM).
    #[inline]
    fn direct(&self, phys: u32, vp: u32) -> usize {
        if (phys as usize) < RAM_SIZE {
            (self.ram + phys as usize).wrapping_sub((vp as usize) << 12)
        } else {
            0
        }
    }

    fn fill_erl_kuseg(&mut self) {
        self.tc_clear();
        for vp in 0..KUSEG_END {
            let d = self.direct((vp << 12) & 0x1FFF_FFFF, vp);
            self.kr[vp as usize] = d;
            self.kw[vp as usize] = d;
        }
    }

    fn select(&mut self) {
        self.tc_clear();
        if self.mode == Mode::Kernel {
            self.rt = self.kr.as_ptr() as usize;
            self.wt = self.kw.as_ptr() as usize;
        } else {
            if self.ur.is_empty() {
                self.ur = vec![0; VPAGES];
                self.uw = vec![0; VPAGES];
                self.refill(0, KUSEG_END);
            }
            self.rt = self.ur.as_ptr() as usize;
            self.wt = self.uw.as_ptr() as usize;
        }
    }

    /// Host base of EE RAM the tables were built for.
    #[inline(always)]
    pub fn ram_base(&self) -> usize {
        self.ram
    }

    /// Read-table word for `va` (0: slow path).
    #[inline(always)]
    pub fn rlook(&self, va: u32) -> usize {
        // SAFETY: `rt` points at a live table of VPAGES words.
        unsafe { *(self.rt as *const usize).add((va >> 12) as usize) }
    }
    #[inline(always)]
    pub fn wlook(&self, va: u32) -> usize {
        // SAFETY: as `rlook`.
        unsafe { *(self.wt as *const usize).add((va >> 12) as usize) }
    }

    /// Apply a new Status / EntryHi state (`state_key`).
    #[cold]
    #[inline(never)]
    pub fn set_state(&mut self, key: u32) {
        let erl = key & 4 != 0;
        let exl = key & 2 != 0;
        let mode = match (key >> 3) & 3 {
            _ if erl || exl => Mode::Kernel,
            0 => Mode::Kernel,
            1 => Mode::Supervisor,
            _ => Mode::User,
        };
        let asid = (key >> 8) as u8;
        self.key = key;
        if asid != self.asid {
            self.set_asid(asid);
        }
        if erl != self.erl {
            // Decoded code in kuseg stays valid where the page translates to the same
            // physical page both ways (e.g. the kernel's identity mapping of main RAM, while
            // it toggles ERL); anything else drops all decoded code.
            let mut watched = Vec::new();
            self.watch_range(0, (KUSEG_END as u64) << 12, &mut watched);
            self.erl = erl;
            self.stats.rebuilds += 1;
            if erl {
                self.fill_erl_kuseg();
            } else {
                self.refill(0, KUSEG_END);
            }
            self.check_watch(&watched);
        }
        if mode != self.mode {
            self.mode = mode;
            self.select();
        }
    }

    /// New current ASID (MTC0 EntryHi, TLBR): recompute the mapped segments if any entry is
    /// not global.
    pub fn set_asid(&mut self, asid: u8) {
        if asid == self.asid {
            return;
        }
        self.key = (self.key & 0xFF) | (asid as u32) << 8;
        if self.tlb.iter().all(|e| e.g || e.range().is_none()) {
            self.asid = asid;
            return;
        }
        // Only pages covered by a non-global entry can translate differently.
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for e in self.tlb.iter().filter(|e| !e.g) {
            if let Some((b, s)) = e.range() {
                ranges.push((b >> 12, ((b as u64 + s) >> 12).min(VPAGES as u64) as u32));
            }
        }
        let mut watched = Vec::new();
        for &(lo, hi) in &ranges {
            self.watch_range(lo << 12, ((hi - lo) as u64) << 12, &mut watched);
        }
        self.asid = asid;
        self.stats.rebuilds += 1;
        for &(lo, hi) in &ranges {
            self.refill(lo, hi);
        }
        self.check_watch(&watched);
    }

    #[cold]
    fn request_code_flush(&mut self) {
        if !self.code_flush {
            self.code_flush = true;
            self.stats.code_flushes += 1;
        }
    }

    /// The EE dropped all decoded code.
    pub fn code_flushed(&mut self) {
        self.code_flush = false;
        if self.code_any {
            self.code.fill(0);
            self.code_any = false;
        }
    }

    /// Does the translation of `va` currently depend on the TLB?
    #[inline]
    pub fn tlb_mapped(&self, va: u32) -> bool {
        let seg = va >> 29;
        seg >= 6 || (seg < 4 && !self.erl)
    }

    /// A block was decoded at virtual address `va`. Remembered for every page whose
    /// translation can change: TLB-mapped segments, and kuseg whatever ERL is now (an ERL
    /// change switches kuseg between the TLB and the identity mapping).
    #[inline]
    pub fn note_code(&mut self, va: u32) {
        let seg = va >> 29;
        if seg >= 6 || seg < 4 {
            let vp = (va >> 12) as usize;
            self.code[vp >> 6] |= 1 << (vp & 63);
            self.code_any = true;
        }
    }

    fn watch_range(&self, base: u32, span: u64, out: &mut Vec<(u32, Option<u32>)>) {
        if !self.code_any {
            return;
        }
        let first = base >> 12;
        let end = first.saturating_add((span >> 12) as u32).min(VPAGES as u32);
        let mut vp = first;
        while vp < end {
            let w = self.code[(vp >> 6) as usize] >> (vp & 63);
            if w == 0 {
                // No code in the rest of this 64-page word.
                vp = (vp | 63) + 1;
                continue;
            }
            vp += w.trailing_zeros();
            if vp < end {
                out.push((vp, self.page_sig(vp)));
            }
            vp += 1;
        }
    }
    fn check_watch(&mut self, w: &[(u32, Option<u32>)]) {
        if w.iter().any(|&(vp, s)| self.page_sig(vp) != s) {
            self.request_code_flush();
        }
    }
    /// Translation signature of a virtual page for code validity (physical page or none).
    fn page_sig(&self, vp: u32) -> Option<u32> {
        self.translate_kernel(vp << 12, false).ok().map(|p| p >> 12)
    }

    /// TLBWI / TLBWR: write entry `i` (< 48) and update the tables.
    pub fn write(&mut self, i: usize, mask: u32, hi: u32, lo0: u32, lo1: u32) {
        if i >= ENTRIES {
            return;
        }
        self.stats.writes += 1;
        let new = Tlb { mask: mask & 0x01FF_E000, hi: hi & 0xFFFF_E0FF, lo0: lo0 & 0x83FF_FFFF, lo1: lo1 & 0x03FF_FFFF, g: lo0 & lo1 & 1 != 0 };
        let old = self.tlb[i];
        if old == new {
            return;
        }
        let mut watched = Vec::new();
        let ranges = [old.range(), new.range()];
        for &(b, s) in ranges.iter().flatten() {
            self.watch_range(b, s, &mut watched);
        }
        self.tlb[i] = new;
        for &(b, s) in ranges.iter().flatten() {
            let lo = b >> 12;
            let hi = ((b as u64 + s) >> 12).min(VPAGES as u64) as u32;
            self.refill(lo, hi);
        }
        self.check_watch(&watched);
    }

    /// Recompute the TLB-mapped table words of virtual pages [lo, hi).
    fn refill(&mut self, lo: u32, hi: u32) {
        self.tc_clear();
        let user = !self.ur.is_empty();
        // Clear what the TLB decides.
        for vp in lo..hi {
            let k = vp as usize;
            if (vp < KUSEG_END && !self.erl) || vp >= KSSEG {
                self.kr[k] = 0;
                self.kw[k] = 0;
            }
            if user && vp < KUSEG_END {
                self.ur[k] = 0;
                self.uw[k] = 0;
            }
        }
        // Lowest index wins: apply in reverse order.
        for i in (0..ENTRIES).rev() {
            let e = self.tlb[i];
            if !(e.g || (e.hi & 0xFF) as u8 == self.asid) {
                continue;
            }
            let Some((b, s)) = e.range() else { continue };
            let a = (b >> 12).max(lo);
            let z = (((b as u64 + s) >> 12).min(hi as u64)) as u32;
            for vp in a..z {
                if (KUSEG_END..KSSEG).contains(&vp) {
                    continue;
                }
                if !e.hit(vp << 12, self.asid) {
                    continue; // non-contiguous mask hole
                }
                let (r, w) = self.page_delta(&e, vp);
                let k = vp as usize;
                if (vp < KUSEG_END && !self.erl) || vp >= KSSEG {
                    self.kr[k] = r;
                    self.kw[k] = w;
                }
                if user && vp < KUSEG_END {
                    self.ur[k] = r;
                    self.uw[k] = w;
                }
            }
        }
    }

    /// Table words (read, write) for virtual page `vp` translated by entry `e`.
    fn page_delta(&self, e: &Tlb, vp: u32) -> (usize, usize) {
        let va = vp << 12;
        let (lo, p) = e.map(va);
        if lo & 2 == 0 {
            return (0, 0);
        }
        let host = if p >= SPR_PHYS {
            self.spr + (p - SPR_PHYS) as usize
        } else if (p as usize) < RAM_SIZE {
            self.ram + p as usize
        } else {
            return (0, 0);
        };
        let d = host.wrapping_sub(va as usize);
        (d, if lo & 4 != 0 { d } else { 0 })
    }

    #[inline]
    fn tc_clear(&mut self) {
        if self.tc_used {
            self.tc.fill((0, 0));
            self.tc_used = false;
        }
    }

    /// `translate` for CPU accesses that missed the page tables, with a small cache.
    #[inline]
    pub fn translate_cached(&mut self, va: u32, write: bool) -> Result<u32, Fault> {
        let vp = va >> 12;
        let tag = (vp << 1 | write as u32) + 1;
        let slot = (vp as usize ^ write as usize) & (TC_SIZE - 1);
        let (t, p) = self.tc[slot];
        if t == tag {
            return Ok(p | (va & 0xFFF));
        }
        self.stats.slow += 1;
        let p = self.translate(va, write)?;
        self.tc[slot] = (tag, p & !0xFFF);
        self.tc_used = true;
        Ok(p)
    }

    /// Lowest-index entry translating `va` for the current ASID.
    #[inline]
    pub fn find(&self, va: u32) -> Option<usize> {
        self.tlb.iter().position(|e| e.hit(va, self.asid))
    }

    /// Full architectural translation (no side effects): physical address (`SPR_PHYS + off`
    /// for the scratchpad) or the fault.
    pub fn translate(&self, va: u32, write: bool) -> Result<u32, Fault> {
        if self.mode != Mode::Kernel {
            let ok = va < 0x8000_0000 || (self.mode == Mode::Supervisor && va >> 29 == 6);
            if !ok {
                return Err(Fault { code: if write { EXC_ADES } else { EXC_ADEL }, tlb: false, refill: false, vaddr: va });
            }
        }
        self.translate_kernel(va, write)
    }

    pub(crate) fn translate_kernel(&self, va: u32, write: bool) -> Result<u32, Fault> {
        let seg = va >> 29;
        if seg == 4 || seg == 5 || (self.erl && seg < 4) {
            return Ok(va & 0x1FFF_FFFF);
        }
        let miss = if write { EXC_TLBS } else { EXC_TLBL };
        let Some(i) = self.find(va) else {
            return Err(Fault { code: miss, tlb: true, refill: true, vaddr: va });
        };
        let (lo, p) = self.tlb[i].map(va);
        if lo & 2 == 0 {
            return Err(Fault { code: miss, tlb: true, refill: false, vaddr: va });
        }
        if write && lo & 4 == 0 {
            return Err(Fault { code: EXC_MOD, tlb: true, refill: false, vaddr: va });
        }
        Ok(p)
    }

    /// TLBP: index of the entry matching EntryHi (VPN2 and ASID), or `None`.
    pub fn probe(&mut self, entryhi: u32) -> Option<usize> {
        self.stats.probes += 1;
        let asid = (entryhi & 0xFF) as u8;
        self.tlb.iter().position(|e| {
            let m = e.vmask();
            (entryhi & m) == (e.hi & m) && (e.g || (e.hi & 0xFF) as u8 == asid)
        })
    }

    /// TLBR: (PageMask, EntryHi, EntryLo0, EntryLo1) of entry `i`.
    pub fn read(&mut self, i: usize) -> Option<(u32, u32, u32, u32)> {
        self.stats.reads += 1;
        let e = self.tlb.get(i)?;
        let g = e.g as u32;
        Some((e.mask, e.hi, (e.lo0 & !1) | g, (e.lo1 & !1) | g))
    }

    /// The mapping the PS2 kernel installs at boot (TTY "# TLB spad=0 kernel=1:12
    /// default=13:30 extended=31:38"); used by the HLE kernel so that ELFs see the same
    /// address space as under the BIOS.
    pub fn install_default(&mut self) {
        for i in DEFAULT_TLB.len()..ENTRIES {
            self.write(i, 0, 0x8000_0000 + ((i as u32) << 13), 0, 0);
        }
        for (i, &(mask, hi, lo0, lo1)) in DEFAULT_TLB.iter().enumerate() {
            self.write(i, mask, hi, lo0, lo1);
        }
    }

    /// Tests and tools: the kernel's default mapping plus kuseg 0..512 KiB (which the kernel
    /// leaves unmapped), so that all of kuseg 0..32 MiB is identity-mapped RAM, and kernel
    /// mode with ERL clear (what `Ee::sync_mmu` sets for Status = 0, EntryHi = 0).
    pub fn install_flat(&mut self) {
        self.install_default();
        self.write(39, 0x0007_E000, 0, 0x1F, (0x40 << 6) | 0x1F);
        self.set_state(state_key(0, 0));
    }

    /// Human-readable list of the entries that can map something.
    pub fn dump(&self) -> String {
        let mut s = format!("TLB (asid {:02x}, mode {:?}, erl {}):\n", self.asid, self.mode, self.erl);
        for (i, e) in self.tlb.iter().enumerate() {
            let Some((b, span)) = e.range() else { continue };
            let half = e.half();
            let pg = |lo: u32, even: bool| -> String {
                if even && e.lo0 & 0x8000_0000 != 0 {
                    return format!("SPR      {}{}", if lo & 4 != 0 { 'D' } else { '-' }, if lo & 2 != 0 { 'V' } else { '-' });
                }
                let p = (((lo >> 6) & 0xF_FFFF) << 12) & !(half - 1);
                format!("{:08x} c{}{}{}", p, (lo >> 3) & 7, if lo & 4 != 0 { 'D' } else { '-' }, if lo & 2 != 0 { 'V' } else { '-' })
            };
            s += &format!(
                "  {i:2}: {:08x}-{:08x} page {:>5}K {} | even {} | odd {} | raw {:08x} {:08x} {:08x} {:08x}\n",
                b,
                (b as u64 + span - 1) as u32,
                half >> 10,
                if e.g { "G   ".to_string() } else { format!("a{:02x}", e.hi & 0xFF) },
                pg(e.lo0, true),
                pg(e.lo1, false),
                e.mask,
                e.hi,
                e.lo0 & !1 | e.g as u32,
                e.lo1 & !1 | e.g as u32
            );
        }
        s
    }

    /// Table words for diagnostics / tests: (read, write) of `va` in the active tables.
    pub fn table_words(&self, va: u32) -> (usize, usize) {
        (self.rlook(va), self.wlook(va))
    }
}

/// (PageMask, EntryHi, EntryLo0, EntryLo1) of TLB entries 0.. as set up by the PS2 kernel.
/// (Identical for SCPH-10000 and SCPH-77004; entries 39..47 are the invalid placeholders the
/// kernel writes.)
pub const DEFAULT_TLB: [(u32, u32, u32, u32); 48] = [
    (0x00000000, 0x70000000, 0x80000007, 0x00000007),
    (0x00006000, 0xFFFF8000, 0x00001E1F, 0x00001F1F),
    (0x00000000, 0x10000000, 0x00400017, 0x00400053),
    (0x00000000, 0x10002000, 0x00400097, 0x004000D7),
    (0x00000000, 0x10004000, 0x00400117, 0x00400157),
    (0x00000000, 0x10006000, 0x00400197, 0x004001D7),
    (0x00000000, 0x10008000, 0x00400217, 0x00400257),
    (0x00000000, 0x1000A000, 0x00400297, 0x004002D7),
    (0x00000000, 0x1000C000, 0x00400313, 0x00400357),
    (0x00000000, 0x1000E000, 0x00400397, 0x004003D7),
    (0x0001E000, 0x11000000, 0x00440017, 0x00440415),
    (0x0001E000, 0x12000000, 0x00480017, 0x00480415),
    (0x01FFE000, 0x1E000000, 0x00780017, 0x007C0017),
    (0x0007E000, 0x00080000, 0x0000201F, 0x0000301F),
    (0x0007E000, 0x00100000, 0x0000401F, 0x0000501F),
    (0x0007E000, 0x00180000, 0x0000601F, 0x0000701F),
    (0x001FE000, 0x00200000, 0x0000801F, 0x0000C01F),
    (0x001FE000, 0x00400000, 0x0001001F, 0x0001401F),
    (0x001FE000, 0x00600000, 0x0001801F, 0x0001C01F),
    (0x007FE000, 0x00800000, 0x0002001F, 0x0003001F),
    (0x007FE000, 0x01000000, 0x0004001F, 0x0005001F),
    (0x007FE000, 0x01800000, 0x0006001F, 0x0007001F),
    (0x0007E000, 0x20080000, 0x00002017, 0x00003017),
    (0x0007E000, 0x20100000, 0x00004017, 0x00005017),
    (0x0007E000, 0x20180000, 0x00006017, 0x00007017),
    (0x001FE000, 0x20200000, 0x00008017, 0x0000C017),
    (0x001FE000, 0x20400000, 0x00010017, 0x00014017),
    (0x001FE000, 0x20600000, 0x00018017, 0x0001C017),
    (0x007FE000, 0x20800000, 0x00020017, 0x00030017),
    (0x007FE000, 0x21000000, 0x00040017, 0x00050017),
    (0x007FE000, 0x21800000, 0x00060017, 0x00070017),
    (0x0007E000, 0x30100000, 0x0000403F, 0x0000503F),
    (0x0007E000, 0x30180000, 0x0000603F, 0x0000703F),
    (0x001FE000, 0x30200000, 0x0000803F, 0x0000C03F),
    (0x001FE000, 0x30400000, 0x0001003F, 0x0001403F),
    (0x001FE000, 0x30600000, 0x0001803F, 0x0001C03F),
    (0x007FE000, 0x30800000, 0x0002003F, 0x0003003F),
    (0x007FE000, 0x31000000, 0x0004003F, 0x0005003F),
    (0x007FE000, 0x31800000, 0x0006003F, 0x0007003F),
    (0x00000000, 0xE004C000, 0x00000000, 0x00000000),
    (0x00000000, 0xE004E000, 0x00000000, 0x00000000),
    (0x00000000, 0xE0050000, 0x00000000, 0x00000000),
    (0x00000000, 0xE0052000, 0x00000000, 0x00000000),
    (0x00000000, 0xE0054000, 0x00000000, 0x00000000),
    (0x00000000, 0xE0056000, 0x00000000, 0x00000000),
    (0x00000000, 0xE0058000, 0x00000000, 0x00000000),
    (0x00000000, 0xE005A000, 0x00000000, 0x00000000),
    (0x00000000, 0xE005C000, 0x00000000, 0x00000000),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Bus;
    use crate::ee::cop0::{CAUSE, CONTEXT, ENTRYHI, EPC, STATUS};
    use crate::ee::Ee;

    fn mmu() -> Bus {
        let mut b = Bus::new();
        b.mmu.set_state(state_key(0, 0)); // kernel, ERL clear
        b
    }

    #[test]
    fn page_sizes_even_odd() {
        for mask in [0, 0x6000, 0x1_E000, 0x7_E000, 0x1F_E000, 0x7F_E000, 0x1FF_E000] {
            let mut b = mmu();
            let half = (mask | 0x1FFF) / 2 + 1;
            let base = 0x4000_0000;
            // even -> physical 0, odd -> physical `half` (both RAM).
            b.mmu.write(3, mask, base, 0x7, ((half >> 12) << 6) | 0x7);
            let m = &b.mmu;
            assert_eq!(m.translate(base + 4, false), Ok(4), "mask {mask:x}");
            assert_eq!(m.translate(base + half + 8, true), Ok(half + 8), "mask {mask:x}");
            assert_eq!(m.translate(base + 2 * half - 4, false), Ok(2 * half - 4));
            let f = m.translate(base + 2 * half, false).unwrap_err();
            assert!(f.refill && f.tlb && f.code == EXC_TLBL);
            // Fast tables agree.
            let (rd, wr) = m.table_words(base + half + 0x10);
            assert_eq!((base + half + 0x10) as usize + rd, m.ram_base() + (half + 0x10) as usize);
            assert_eq!(rd, wr);
        }
    }

    #[test]
    fn asid_and_global() {
        let mut b = mmu();
        b.mmu.write(0, 0, 0x0010_0005, (0x100 << 6) | 0x6, 0); // ASID 5, not global
        b.mmu.write(1, 0, 0x0020_0000, (0x200 << 6) | 0x7, 0x1); // global (even)
        assert!(b.mmu.translate(0x0010_0000, false).unwrap_err().refill);
        assert_eq!(b.mmu.translate(0x0020_0010, false), Ok(0x20_0010));
        b.mmu.set_asid(5);
        assert_eq!(b.mmu.translate(0x0010_0010, false), Ok(0x10_0010));
        assert_ne!(b.mmu.rlook(0x0010_0010), 0);
        assert_eq!(b.mmu.translate(0x0020_0010, false), Ok(0x20_0010));
        b.mmu.set_asid(6);
        assert_eq!(b.mmu.rlook(0x0010_0010), 0, "table rebuilt on ASID change");
        assert!(b.mmu.translate(0x0010_0010, false).unwrap_err().refill);
    }

    #[test]
    fn valid_dirty_and_modes() {
        let mut b = mmu();
        b.mmu.write(0, 0, 0x0010_0000, (0x100 << 6) | 0x3, (0x101 << 6) | 0x1); // even V, odd invalid
        let f = b.mmu.translate(0x0010_0000, true).unwrap_err();
        assert_eq!((f.code, f.refill, f.tlb), (EXC_MOD, false, true));
        assert_ne!(b.mmu.rlook(0x0010_0000), 0);
        assert_eq!(b.mmu.wlook(0x0010_0000), 0, "clean page: stores take the slow path");
        let f = b.mmu.translate(0x0010_1000, false).unwrap_err();
        assert_eq!((f.code, f.refill), (EXC_TLBL, false));
        let f = b.mmu.translate(0x0010_1000, true).unwrap_err();
        assert_eq!((f.code, f.refill), (EXC_TLBS, false));
        // kseg0 / kseg1 unmapped, kseg3 mapped.
        assert_eq!(b.mmu.translate(0xA010_0000, true), Ok(0x10_0000));
        assert!(b.mmu.translate(0xFFFF_8000, false).unwrap_err().refill);
        // User mode: only kuseg; supervisor: kuseg and ksseg.
        b.mmu.set_state(state_key(0x10, 0));
        assert_eq!(b.mmu.mode, Mode::User);
        let f = b.mmu.translate(0x8000_0000, false).unwrap_err();
        assert_eq!((f.code, f.tlb), (EXC_ADEL, false));
        assert_eq!(b.mmu.translate(0xC000_0000, true).unwrap_err().code, EXC_ADES);
        assert_eq!(b.mmu.rlook(0x8000_0000), 0);
        assert_eq!(b.mmu.translate(0x0010_0004, false), Ok(0x10_0004));
        b.mmu.set_state(state_key(0x08, 0));
        assert_eq!(b.mmu.mode, Mode::Supervisor);
        assert!(b.mmu.translate(0xC000_0000, false).unwrap_err().tlb);
        assert_eq!(b.mmu.translate(0xE000_0000, false).unwrap_err().code, EXC_ADEL);
        // EXL forces kernel mode.
        b.mmu.set_state(state_key(0x12, 0));
        assert_eq!(b.mmu.mode, Mode::Kernel);
    }

    #[test]
    fn scratchpad_entry_and_erl() {
        let mut b = mmu();
        b.mmu.write(0, 0, 0x7000_0000, 0x8000_0007, 0x7);
        assert_eq!(b.mmu.translate(0x7000_3FFC, true), Ok(SPR_PHYS | 0x3FFC));
        b.write32(0x7000_2000, 0x1234_5678);
        assert_eq!(u32::from_le_bytes(b.scratchpad[0x2000..0x2004].try_into().unwrap()), 0x1234_5678);
        // ERL: kuseg is an identity window.
        b.mmu.set_state(state_key(0x4, 0));
        assert_eq!(b.mmu.translate(0x0010_0000, false), Ok(0x10_0000));
        assert_eq!(b.mmu.translate(0x7000_0000, false), Ok(0x1000_0000));
    }

    #[test]
    fn tlbr_tlbp_round_trip() {
        let mut b = mmu();
        b.mmu.write(7, 0x7_E000, 0x0040_0000, 0x1F, 0x101F);
        assert_eq!(b.mmu.read(7), Some((0x7_E000, 0x0040_0000, 0x1F, 0x101F)));
        assert_eq!(b.mmu.probe(0x0045_0000), Some(7), "same pair (256 KiB pages)");
        assert_eq!(b.mmu.probe(0x0048_0000), None);
        assert_eq!(DEFAULT_TLB.len(), ENTRIES);
    }

    // ---- CPU-level exceptions (`Ee::step`) ----

    const BASE: u32 = 0x8000_1000;
    fn lw(rt: u32, off: u16, base: u32) -> u32 {
        (0x23 << 26) | (base << 21) | (rt << 16) | off as u32
    }
    fn lui(rt: u32, imm: u32) -> u32 {
        (0x0F << 26) | (rt << 16) | imm
    }

    fn cpu(prog: &[u32], status: u32) -> (Ee, Bus) {
        let mut ee = Ee::new();
        let mut bus = Bus::new();
        bus.mmu.install_flat();
        for (k, w) in prog.iter().enumerate() {
            bus.write32(BASE + 4 * k as u32, *w);
        }
        ee.cop0[STATUS] = status;
        ee.cop0[ENTRYHI] = 0x22; // ASID kept by the fault
        ee.set_pc(BASE);
        (ee, bus)
    }

    #[test]
    fn refill_vectors_and_logged_state() {
        // lui t0, 0x4000; lw t1, 0x10(t0)
        let prog = [lui(8, 0x4000), lw(9, 0x10, 8)];
        for (status, vec) in [(0, 0x8000_0000), (0x2, 0x8000_0180), (1 << 22, 0xBFC0_0200)] {
            let (mut ee, mut bus) = cpu(&prog, status);
            ee.step(&mut bus);
            ee.step(&mut bus);
            assert_eq!(ee.pc, vec, "status {status:x}");
            assert_eq!((ee.cop0[CAUSE] >> 2) & 31, EXC_TLBL as u32);
            assert_eq!(ee.cop0[8], 0x4000_0010);
            assert_eq!(ee.cop0[ENTRYHI], 0x4000_0022);
            assert_eq!(ee.cop0[CONTEXT], (0x4000_0010 >> 13) << 4);
            if status & 2 == 0 {
                assert_eq!(ee.cop0[EPC], BASE + 4);
            }
            assert_eq!(bus.mmu.stats.refills, 1);
        }
    }

    #[test]
    fn delay_slot_and_fetch_faults() {
        // beq zero, zero, +2; lw t1, 0(t0) [delay slot]
        let prog = [lui(8, 0x4000), 0x1000_0002, lw(9, 0, 8)];
        let (mut ee, mut bus) = cpu(&prog, 0);
        for _ in 0..3 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.pc, 0x8000_0000);
        assert_eq!(ee.cop0[EPC], BASE + 4);
        assert_ne!(ee.cop0[CAUSE] & (1 << 31), 0, "BD");
        // jr t0 to an unmapped page: the fetch faults (BadVAddr = EPC = target, no BD).
        let prog = [lui(8, 0x5000), 0x0100_0008, 0];
        let (mut ee, mut bus) = cpu(&prog, 0);
        for _ in 0..4 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.pc, 0x8000_0000);
        assert_eq!((ee.cop0[EPC], ee.cop0[8]), (0x5000_0000, 0x5000_0000));
        assert_eq!(ee.cop0[CAUSE] & (1 << 31), 0);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 31, EXC_TLBL as u32);
    }

    #[test]
    fn modified_and_invalid_use_the_common_vector() {
        // sw t1, 0(t0) to a clean page; lw from an invalid page.
        let sw = (0x2B << 26) | (8 << 21) | (9 << 16);
        let (mut ee, mut bus) = cpu(&[lui(8, 0x4000), sw], 0);
        bus.mmu.write(30, 0, 0x4000_0000, (0x100 << 6) | 0x3, 0x1);
        ee.step(&mut bus);
        ee.step(&mut bus);
        assert_eq!(ee.pc, 0x8000_0180);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 31, EXC_MOD as u32);
        let (mut ee, mut bus) = cpu(&[lui(8, 0x4000), lw(9, 0x1000, 8)], 0);
        bus.mmu.write(30, 0, 0x4000_0000, (0x100 << 6) | 0x3, 0x1);
        ee.step(&mut bus);
        ee.step(&mut bus);
        assert_eq!(ee.pc, 0x8000_0180);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 31, EXC_TLBL as u32);
        assert_eq!(bus.mmu.stats.invalid, 1);
    }
}

// ---- save states (`crate::savestate`) ----
// Only the architectural state is saved; the host page tables are rebuilt by
// `after_state_load`.
crate::savestate::snap_struct!(Mmu { tlb, asid, mode, erl, key, code_flush, fault }
    skip { rt, wt, kr, kw, ur, uw, ram, spr, code, code_any, tc, tc_used, stats });
impl Mmu {
    /// After `load_state` (`tlb`, `asid`, `mode`, `erl`, `key` loaded): rebuild every table
    /// from scratch for the same RAM / scratchpad.
    pub(crate) fn after_state_load(&mut self) {
        let mut m = Mmu::new(self.ram, self.spr);
        m.tlb = self.tlb;
        m.asid = self.asid;
        m.erl = self.erl;
        m.refill(0, VPAGES as u32);
        m.mode = self.mode;
        m.select();
        m.key = self.key;
        m.fault = self.fault;
        m.code_flush = self.code_flush;
        m.stats = self.stats;
        *self = m;
    }
}
