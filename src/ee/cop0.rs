//! COP0 (system control coprocessor): MFC0/MTC0, ERET, EI/DI, BC0x, TLB instructions
//! (`tlb.rs` holds the TLB itself), Count/Compare, interrupt detection and level-1
//! exception entry.

use super::interpreter::cost;
use super::tlb;
use super::Ee;
use crate::bus::Bus;

// ---- register indices ---------------------------------------------------------
pub const INDEX: usize = 0;
pub const RANDOM: usize = 1;
pub const ENTRYLO0: usize = 2;
pub const ENTRYLO1: usize = 3;
pub const CONTEXT: usize = 4;
pub const PAGEMASK: usize = 5;
pub const WIRED: usize = 6;
pub const BADVADDR: usize = 8;
pub const COUNT: usize = 9;
pub const ENTRYHI: usize = 10;
pub const COMPARE: usize = 11;
pub const STATUS: usize = 12;
pub const CAUSE: usize = 13;
pub const EPC: usize = 14;
pub const PRID: usize = 15;
pub const CONFIG: usize = 16;
pub const ERROREPC: usize = 30;

// ---- Status bits ---------------------------------------------------------------
pub const ST_IE: u32 = 1 << 0;
pub const ST_EXL: u32 = 1 << 1;
pub const ST_ERL: u32 = 1 << 2;
pub const ST_IM2: u32 = 1 << 10; // INT0 (INTC)
pub const ST_IM3: u32 = 1 << 11; // INT1 (DMAC)
pub const ST_IM7: u32 = 1 << 15; // Count/Compare timer
pub const ST_EIE: u32 = 1 << 16;
pub const ST_BEV: u32 = 1 << 22;

// ---- Cause bits ----------------------------------------------------------------
pub const CAUSE_IP2: u32 = 1 << 10;
pub const CAUSE_IP3: u32 = 1 << 11;
pub const CAUSE_IP7: u32 = 1 << 15;
pub const CAUSE_BD: u32 = 1 << 31;
const CAUSE_EXC_MASK: u32 = 0x1F << 2;

/// Exception codes (Cause.ExcCode).
pub mod exc {
    pub const INT: u32 = 0;
    pub const MOD: u32 = 1;
    pub const TLBL: u32 = 2;
    pub const TLBS: u32 = 3;
    pub const ADEL: u32 = 4;
    pub const ADES: u32 = 5;
    pub const SYS: u32 = 8;
    pub const BP: u32 = 9;
    pub const RI: u32 = 10;
    pub const OV: u32 = 12;
    pub const TR: u32 = 13;
}

pub const PRID_VALUE: u32 = 0x2E20;

impl Ee {

    /// Advance the performance counters to the current COP0 Count. A counter counts while
    /// PCCR.CTE (bit 31) is set, its event is 1 (processor cycle) and any of its mode bits
    /// (EXL / K / S / U) is set; the mode is not tracked per cycle and other events (issue,
    /// cache, TLB, ...) do not count. Overflow interrupts are not raised.
    pub(crate) fn pc_sync(&mut self) {
        let now = self.cop0[COUNT];
        let d = now.wrapping_sub(self.pcr_count);
        self.pcr_count = now;
        let pccr = self.cop0[25];
        if pccr & 0x8000_0000 == 0 {
            return;
        }
        for i in 0..2 {
            let modes = (pccr >> (1 + 10 * i)) & 0xF;
            let event = (pccr >> (5 + 10 * i)) & 0x1F;
            if event == 1 && modes != 0 {
                self.pcr[i] = self.pcr[i].wrapping_add(d);
            }
        }
    }
    pub(super) fn cop0_reset(&mut self) {
        self.cop0 = [0; 32];
        self.cop0[STATUS] = ST_BEV | ST_ERL;
        self.cop0[PRID] = PRID_VALUE;
        // Config: 16K I$/8K D$ sizes, BPE/NBE/DCE/ICE enabled as the BIOS leaves it.
        self.cop0[CONFIG] = 0x0000_0440;
        self.cop0[RANDOM] = 47;
        self.pcr = [0; 2];
        self.pcr_count = 0;
    }

    /// Bring the MMU's mode / ERL / ASID in line with Status and EntryHi. Called at the
    /// start of `step` and `run` (everything that changes them within a block ends it, and
    /// MTC0 EntryHi applies the ASID itself).
    #[inline(always)]
    pub(crate) fn sync_mmu(&self, bus: &mut Bus) {
        let key = tlb::state_key(self.cop0[STATUS], self.cop0[ENTRYHI]);
        if key != bus.mmu.key {
            bus.mmu.set_state(key);
        }
    }

    /// Advance Count by `cycles`; flag Cause.IP7 when Count passes Compare.
    #[inline(always)]
    pub(super) fn tick_count(&mut self, cycles: u32) {
        let old = self.cop0[COUNT];
        self.cop0[COUNT] = old.wrapping_add(cycles);
        // Match when Compare lies in (old, old + cycles].
        if self.cop0[COMPARE].wrapping_sub(old).wrapping_sub(1) < cycles {
            self.cop0[CAUSE] |= CAUSE_IP7;
        }
    }

    /// Interrupt check at an instruction boundary. Returns `Some(cost)` when an
    /// interrupt was taken (vectored or dispatched to HLE). Cheap common path: a single
    /// mask test on Status.
    #[inline(always)]
    pub(super) fn check_interrupts(&mut self, bus: &mut Bus) -> Option<u32> {
        let st = self.cop0[STATUS];
        if st & (ST_IE | ST_EXL | ST_ERL | ST_EIE) != (ST_IE | ST_EIE) || self.branch_pending {
            return None;
        }
        // Fast reject: no line asserted (and, outside HLE, no pending Count/Compare match).
        if !(bus.int0() | bus.int1()) && (bus.hle.enabled || self.cop0[CAUSE] & CAUSE_IP7 == 0) {
            return None;
        }
        self.check_interrupts_slow(bus, st)
    }

    #[inline(never)]
    fn check_interrupts_slow(&mut self, bus: &mut Bus, st: u32) -> Option<u32> {
        let mut lines = 0;
        if bus.int0() {
            lines |= CAUSE_IP2;
        }
        if bus.int1() {
            lines |= CAUSE_IP3;
        }
        let cause = (self.cop0[CAUSE] & !(CAUSE_IP2 | CAUSE_IP3)) | lines;
        self.cop0[CAUSE] = cause;
        if bus.hle.enabled {
            // The HLE kernel only services INT0/INT1 (Count/Compare is not routed).
            if lines & st == 0 {
                return None;
            }
            crate::hle::interrupt(self, bus);
            return Some(cost::EXCEPTION);
        }
        if cause & st & (CAUSE_IP2 | CAUSE_IP3 | CAUSE_IP7) == 0 {
            return None;
        }
        self.cur_pc = self.pc;
        self.in_delay_slot = false;
        self.enter_exception(exc::INT);
        Some(cost::EXCEPTION)
    }

    /// Raise a synchronous exception for the instruction currently executing.
    /// In HLE mode there are no guest exception handlers: halt with a diagnostic.
    #[cold]
    pub(super) fn exception(&mut self, bus: &mut Bus, code: u32, op: u32) -> u32 {
        self.exception_vec(bus, code, op, false)
    }

    #[cold]
    fn exception_vec(&mut self, bus: &mut Bus, code: u32, op: u32, refill: bool) -> u32 {
        if code != exc::SYS && code != exc::BP && code != 0 && FAULT_TRACE.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            FAULT_TRACE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            let g: Vec<String> = (0..32).map(|r| format!("r{r}={:08x}", self.gpr[r] as u32)).collect();
            eprintln!("[fault] t={} code {code} refill {refill} pc={:08x} op={op:08x} badvaddr={:08x} | {}", bus.sched.now(), self.cur_pc, self.cop0[BADVADDR], g.join(" "));
        }
        if code == exc::SYS {
            let from = SYSCALL_TRACE.load(std::sync::atomic::Ordering::Relaxed);
            if from != 0 && bus.sched.now() >= from {
                eprintln!(
                    "[sys] t={} #{} pc={:08x} ra={:08x} a0={:08x} a1={:08x}",
                    bus.sched.now(),
                    self.gpr[3] as u32 as i32,
                    self.cur_pc,
                    self.gpr[31] as u32,
                    self.gpr[4] as u32,
                    self.gpr[5] as u32
                );
            }
        }
        if bus.hle.enabled {
            let what = match code {
                exc::MOD => "TLB modified (store to a read-only page)",
                exc::TLBL if refill => "TLB refill (load/fetch: no mapping)",
                exc::TLBS if refill => "TLB refill (store: no mapping)",
                exc::TLBL => "TLB invalid (load/fetch)",
                exc::TLBS => "TLB invalid (store)",
                exc::ADEL => "address error (load/fetch)",
                exc::ADES => "address error (store)",
                exc::SYS => "syscall",
                exc::BP => "break",
                exc::RI => "reserved instruction",
                exc::OV => "integer overflow",
                exc::TR => "trap",
                _ => "exception",
            };
            let msg = format!(
                "\n[EE] fatal: {} at pc={:08X} op={:08X} badvaddr={:08X}\n",
                what, self.cur_pc, op, self.cop0[BADVADDR]
            );
            bus.tty.extend_from_slice(msg.as_bytes());
            self.halted = true;
            return cost::EXCEPTION;
        }
        self.enter_exception_at(code, refill);
        cost::EXCEPTION
    }

    /// Address-error variant: records BadVAddr first.
    #[cold]
    pub(super) fn address_error(&mut self, bus: &mut Bus, store: bool, addr: u32, op: u32) -> u32 {
        self.cop0[BADVADDR] = addr;
        bus.mmu.stats.addr_errors += 1;
        self.exception(bus, if store { exc::ADES } else { exc::ADEL }, op)
    }

    /// Exception for the memory access (or instruction fetch) that just failed to
    /// translate (`bus.mmu.fault`): BadVAddr, and for TLB exceptions Context.BadVPN2 and
    /// EntryHi.VPN2; refills use the TLB refill vector unless EXL is already set.
    #[cold]
    #[inline(never)]
    pub(crate) fn mem_fault(&mut self, bus: &mut Bus, op: u32) -> u32 {
        let f = bus.mmu.fault;
        self.cop0[BADVADDR] = f.vaddr;
        let s = &mut bus.mmu.stats;
        match f.code {
            tlb::EXC_MOD => s.modified += 1,
            tlb::EXC_ADEL | tlb::EXC_ADES => s.addr_errors += 1,
            _ if f.refill => s.refills += 1,
            _ => s.invalid += 1,
        }
        if f.tlb {
            self.cop0[CONTEXT] = (self.cop0[CONTEXT] & 0xFF80_0000) | ((f.vaddr >> 13) << 4);
            self.cop0[ENTRYHI] = (f.vaddr & 0xFFFF_E000) | (self.cop0[ENTRYHI] & 0xFF);
        }
        self.exception_vec(bus, f.code as u32, op, f.refill)
    }

    /// Level-1 exception entry. `cur_pc`/`in_delay_slot` describe the faulting instruction.
    pub(super) fn enter_exception(&mut self, code: u32) {
        self.enter_exception_at(code, false);
    }

    fn enter_exception_at(&mut self, code: u32, refill: bool) {
        let mut st = self.cop0[STATUS];
        let mut cause = (self.cop0[CAUSE] & !CAUSE_EXC_MASK) | (code << 2);
        let exl = st & ST_EXL != 0;
        if !exl {
            if self.in_delay_slot {
                self.cop0[EPC] = self.cur_pc.wrapping_sub(4);
                cause |= CAUSE_BD;
            } else {
                self.cop0[EPC] = self.cur_pc;
                cause &= !CAUSE_BD;
            }
        }
        st |= ST_EXL;
        self.cop0[CAUSE] = cause;
        self.cop0[STATUS] = st;
        let base = if st & ST_BEV != 0 { 0xBFC0_0200 } else { 0x8000_0000 };
        let off = if code == exc::INT {
            0x200
        } else if refill && !exl {
            0x000
        } else {
            0x180
        };
        self.set_pc(base + off);
    }

    /// COP0 Random: decrements once per cycle between 47 and Wired; derived from Count
    /// (deterministic in every execution mode).
    fn random(&self) -> u32 {
        let wired = self.cop0[WIRED] & 63;
        if wired >= 47 {
            return 47;
        }
        47 - self.cop0[COUNT] % (48 - wired)
    }

    /// COP0 instruction (primary opcode 0x10).
    pub(super) fn op_cop0(&mut self, bus: &mut Bus, op: u32) -> u32 {
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        match (op >> 21) & 31 {
            // MFC0
            0x00 => {
                let v = match rd {
                    CAUSE => {
                        let mut lines = 0;
                        if bus.int0() {
                            lines |= CAUSE_IP2;
                        }
                        if bus.int1() {
                            lines |= CAUSE_IP3;
                        }
                        let c = (self.cop0[CAUSE] & !(CAUSE_IP2 | CAUSE_IP3)) | lines;
                        self.cop0[CAUSE] = c;
                        c
                    }
                    // MFPS (PCCR) / MFPC (PCR0 / PCR1, selected by bit 1 of the instruction).
                    25 if op & 1 != 0 => {
                        self.pc_sync();
                        self.pcr[((op >> 1) & 1) as usize]
                    }
                    RANDOM => self.random(),
                    _ => self.cop0[rd],
                };
                self.set32(rt, v);
                cost::COP0
            }
            // MTC0
            0x04 => {
                let v = self.gpr[rt] as u32;
                match rd {
                    PRID | RANDOM | BADVADDR => {}
                    // MTPS (PCCR) / MTPC (PCR0 / PCR1).
                    25 => {
                        self.pc_sync();
                        if op & 1 != 0 {
                            self.pcr[((op >> 1) & 1) as usize] = v;
                        } else {
                            self.cop0[25] = v;
                        }
                    }
                    CAUSE => {
                        self.cop0[CAUSE] = (self.cop0[CAUSE] & !0x300) | (v & 0x300);
                    }
                    COMPARE => {
                        self.cop0[COMPARE] = v;
                        self.cop0[CAUSE] &= !CAUSE_IP7;
                    }
                    INDEX => self.cop0[INDEX] = (self.cop0[INDEX] & 0x8000_0000) | (v & 0x3F),
                    ENTRYLO0 => self.cop0[ENTRYLO0] = v & 0x83FF_FFFF,
                    ENTRYLO1 => self.cop0[ENTRYLO1] = v & 0x03FF_FFFF,
                    CONTEXT => self.cop0[CONTEXT] = (self.cop0[CONTEXT] & 0x007F_FFF0) | (v & 0xFF80_0000),
                    PAGEMASK => self.cop0[PAGEMASK] = v & 0x01FF_E000,
                    WIRED => self.cop0[WIRED] = v & 0x3F,
                    ENTRYHI => {
                        self.cop0[ENTRYHI] = v & 0xFFFF_E0FF;
                        self.apply_asid(bus);
                    }
                    COUNT => {
                        self.pc_sync();
                        self.cop0[COUNT] = v;
                        self.pcr_count = v;
                    }
                    _ => self.cop0[rd] = v,
                }
                cost::COP0
            }
            // BC0F / BC0T / BC0FL / BC0TL: CPCOND0 is set when every DMA channel selected in
            // D_PCR.CPC (bits 0-9) has its D_STAT.CIS bit set.
            0x08 => {
                let off = op as i16;
                let cond = ((!bus.dmac.pcr | bus.dmac.stat) & 0x3FF) == 0x3FF;
                match rt {
                    0 => self.branch(!cond, off, false),
                    1 => self.branch(cond, off, false),
                    2 => self.branch(!cond, off, true),
                    3 => self.branch(cond, off, true),
                    _ => return self.exception(bus, exc::RI, op),
                }
                cost::BRANCH
            }
            // CO
            0x10 => match op & 63 {
                0x01 => {
                    // TLBR
                    if let Some((m, hi, lo0, lo1)) = bus.mmu.read((self.cop0[INDEX] & 63) as usize) {
                        self.cop0[PAGEMASK] = m;
                        self.cop0[ENTRYHI] = hi;
                        self.cop0[ENTRYLO0] = lo0;
                        self.cop0[ENTRYLO1] = lo1;
                        self.apply_asid(bus);
                    }
                    cost::COP0
                }
                0x02 | 0x06 => {
                    // TLBWI / TLBWR
                    let i = if op & 63 == 0x02 { self.cop0[INDEX] & 63 } else { self.random() };
                    let c = &self.cop0;
                    bus.mmu.write(i as usize, c[PAGEMASK], c[ENTRYHI], c[ENTRYLO0], c[ENTRYLO1]);
                    cost::COP0
                }
                0x08 => {
                    // TLBP
                    self.cop0[INDEX] = match bus.mmu.probe(self.cop0[ENTRYHI]) {
                        Some(i) => i as u32,
                        None => 0x8000_0000,
                    };
                    cost::COP0
                }
                0x18 => {
                    // ERET
                    let st = self.cop0[STATUS];
                    if st & ST_ERL != 0 {
                        self.cop0[STATUS] = st & !ST_ERL;
                        self.set_pc(self.cop0[ERROREPC]);
                    } else {
                        self.cop0[STATUS] = st & !ST_EXL;
                        self.set_pc(self.cop0[EPC]);
                    }
                    cost::ERET
                }
                0x38 => {
                    self.cop0[STATUS] |= ST_EIE; // EI
                    cost::COP0
                }
                0x39 => {
                    self.cop0[STATUS] &= !ST_EIE; // DI
                    cost::COP0
                }
                _ => self.exception(bus, exc::RI, op),
            },
            _ => self.exception(bus, exc::RI, op),
        }
    }

    /// EntryHi.ASID changed (MTC0 / TLBR): new translations from the next access on; if
    /// decoded code is affected, the block ends here.
    fn apply_asid(&mut self, bus: &mut Bus) {
        let asid = (self.cop0[ENTRYHI] & 0xFF) as u8;
        if asid != bus.mmu.asid {
            bus.mmu.set_asid(asid);
            if bus.mmu.code_flush {
                super::block::soft_exit(self);
            }
        }
    }
}

/// Diagnostics: print every SYSCALL exception from this EE cycle on (0 = off).
pub static SYSCALL_TRACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Diagnostics: print the GPRs at the next N exceptions that are not interrupts, syscalls or
/// breaks (`examples/bios.rs --fault-trace <n>`).
pub static FAULT_TRACE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Diagnostics (step mode only): print v0/a0..a3/ra whenever the EE reaches one of these pcs.
pub static WATCH_PCS: [std::sync::atomic::AtomicU32; 4] = [const { std::sync::atomic::AtomicU32::new(0) }; 4];

/// Step-mode hook for `WATCH_PCS`.
#[inline]
pub fn watch(ee: &super::Ee, bus: &Bus) {
    let pc = ee.pc;
    for w in &WATCH_PCS {
        let v = w.load(std::sync::atomic::Ordering::Relaxed);
        if v == 0 {
            break;
        }
        if v == pc {
            eprintln!(
                "[watch] t={} pc={pc:08x} v0={:08x} v1={:08x} a0={:08x} a1={:08x} a2={:08x} a3={:08x} s0={:08x} ra={:08x}",
                bus.sched.now(),
                ee.gpr[2] as u32,
                ee.gpr[3] as u32,
                ee.gpr[4] as u32,
                ee.gpr[5] as u32,
                ee.gpr[6] as u32,
                ee.gpr[7] as u32,
                ee.gpr[16] as u32,
                ee.gpr[31] as u32
            );
        }
    }
}
