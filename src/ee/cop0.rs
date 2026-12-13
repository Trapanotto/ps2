//! COP0 (system control coprocessor): MFC0/MTC0, ERET, EI/DI, BC0x, TLB stubs,
//! Count/Compare, interrupt detection and level-1 exception entry.

use super::interpreter::cost;
use super::Ee;
use crate::bus::Bus;

// ---- register indices ---------------------------------------------------------
pub const BADVADDR: usize = 8;
pub const COUNT: usize = 9;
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
    pub(super) fn cop0_reset(&mut self) {
        self.cop0 = [0; 32];
        self.cop0[STATUS] = ST_BEV | ST_ERL;
        self.cop0[PRID] = PRID_VALUE;
        // Config: 16K I$/8K D$ sizes, BPE/NBE/DCE/ICE enabled as the BIOS leaves it.
        self.cop0[CONFIG] = 0x0000_0440;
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
        if bus.hle.enabled {
            let what = match code {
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
        self.enter_exception(code);
        cost::EXCEPTION
    }

    /// Address-error variant: records BadVAddr first.
    #[cold]
    pub(super) fn address_error(&mut self, bus: &mut Bus, store: bool, addr: u32, op: u32) -> u32 {
        self.cop0[BADVADDR] = addr;
        self.exception(bus, if store { exc::ADES } else { exc::ADEL }, op)
    }

    /// Level-1 exception entry. `cur_pc`/`in_delay_slot` describe the faulting instruction.
    pub(super) fn enter_exception(&mut self, code: u32) {
        let mut st = self.cop0[STATUS];
        let mut cause = (self.cop0[CAUSE] & !CAUSE_EXC_MASK) | (code << 2);
        if st & ST_EXL == 0 {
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
        let off = if code == exc::INT { 0x200 } else { 0x180 };
        self.set_pc(base + off);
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
                    _ => self.cop0[rd],
                };
                self.set32(rt, v);
                cost::COP0
            }
            // MTC0
            0x04 => {
                let v = self.gpr[rt] as u32;
                match rd {
                    PRID => {}
                    CAUSE => {
                        self.cop0[CAUSE] = (self.cop0[CAUSE] & !0x300) | (v & 0x300);
                    }
                    COMPARE => {
                        self.cop0[COMPARE] = v;
                        self.cop0[CAUSE] &= !CAUSE_IP7;
                    }
                    _ => self.cop0[rd] = v,
                }
                cost::COP0
            }
            // BC0F / BC0T / BC0FL / BC0TL (CPCOND0 treated as always true)
            0x08 => {
                let off = op as i16;
                match rt {
                    0 => self.branch(false, off, false),
                    1 => self.branch(true, off, false),
                    2 => self.branch(false, off, true),
                    3 => self.branch(true, off, true),
                    _ => return self.exception(bus, exc::RI, op),
                }
                cost::BRANCH
            }
            // CO
            0x10 => match op & 63 {
                0x01 | 0x02 | 0x06 | 0x08 => cost::COP0, // TLBR/TLBWI/TLBWR/TLBP: no TLB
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
}
