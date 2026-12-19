//! R5900 interpreter core: fetch/decode/execute of the base MIPS III/IV + R5900
//! integer instruction set. COP1 is delegated to `fpu`, MMI to `mmi`, COP0 lives in `cop0`.

use super::cop0::{exc, COUNT};
use super::{mem, Ee};
use crate::bus::Bus;

/// Cycle cost table (EE core cycles per instruction).
///
/// The R5900 is a 2-way superscalar in-order core; a single-issue interpreter cannot model
/// pairing, so these are average costs assuming mostly-hitting caches:
///
/// | class                                   | cost | rationale                                   |
/// |-----------------------------------------|------|---------------------------------------------|
/// | ALU / shift / logic / LUI / SLT / MOVx  | 1    | single-cycle pipe                           |
/// | branch / jump (incl. likely)            | 1    | BTAC predicts loops; penalty averaged in     |
/// | load (LB..LD, LQ, LWC1, LxL/LxR)        | 2    | D$ hit + 1-cycle load-use interlock average |
/// | store (SB..SD, SQ, SWC1, SxL/SxR)       | 2    | write-back buffer, occasional stall         |
/// | MULT/MULTU                              | 4    | LO/HI ready after 4 cycles (pipelined)      |
/// | DIV/DIVU                                | 37   | non-pipelined divider                       |
/// | MFHI/MFLO/MTHI/MTLO/MFSA/MTSA           | 1    |                                             |
/// | COP0 moves / EI / DI / TLB ops          | 2    | COP0 interlocks                             |
/// | ERET                                    | 4    | pipeline flush                              |
/// | SYNC                                    | 2    |                                             |
/// | exception / interrupt entry, SYSCALL    | 4    | pipeline flush + vector fetch               |
/// | COP2 / LQC2 / SQC2 (VU0 not emulated)   | 1    |                                             |
///
/// COP1 and MMI return their own costs from `fpu::execute` / `mmi::execute`.
pub mod cost {
    pub const ALU: u32 = 1;
    pub const BRANCH: u32 = 1;
    pub const LOAD: u32 = 2;
    pub const STORE: u32 = 2;
    pub const MULT: u32 = 4;
    pub const DIV: u32 = 37;
    pub const HILO: u32 = 1;
    pub const COP0: u32 = 2;
    pub const ERET: u32 = 4;
    pub const SYNC: u32 = 2;
    pub const EXCEPTION: u32 = 4;
    pub const COP2: u32 = 1;
}

/// Value of a memory access, or raise the exception for the fault it reported.
macro_rules! m {
    ($self:ident, $bus:ident, $op:ident, $e:expr) => {
        match $e {
            Some(v) => v,
            None => return $self.mem_fault($bus, $op),
        }
    };
}

const LO64: u128 = u64::MAX as u128;
const HI64: u128 = !LO64;

#[inline(always)]
fn f_rs(op: u32) -> usize {
    ((op >> 21) & 31) as usize
}
#[inline(always)]
fn f_rt(op: u32) -> usize {
    ((op >> 16) & 31) as usize
}
#[inline(always)]
fn f_rd(op: u32) -> usize {
    ((op >> 11) & 31) as usize
}
#[inline(always)]
fn f_sa(op: u32) -> u32 {
    (op >> 6) & 31
}
#[inline(always)]
fn simm(op: u32) -> u64 {
    op as i16 as i64 as u64
}
#[inline(always)]
fn sext32(v: u32) -> u64 {
    v as i32 as i64 as u64
}

impl Ee {
    /// Power-on reset.
    pub fn reset(&mut self) {
        self.gpr = [0; 32];
        self.hi = 0;
        self.lo = 0;
        self.sa = 0;
        self.fpr = [0; 32];
        self.facc = 0;
        self.fcr31 = 0;
        self.halted = false;
        self.cur_pc = 0xBFC0_0000;
        self.cop0_reset();
        self.set_pc(0xBFC0_0000);
    }

    // ---- register helpers -------------------------------------------------------

    #[inline(always)]
    pub(super) fn r64(&self, i: usize) -> u64 {
        self.gpr[i] as u64
    }
    #[inline(always)]
    pub(super) fn r32(&self, i: usize) -> u32 {
        self.gpr[i] as u32
    }
    /// Write the low 64 bits, preserving bits 64..128. (gpr[0] is re-zeroed by `step`.)
    #[inline(always)]
    pub(super) fn set64(&mut self, i: usize, v: u64) {
        self.gpr[i] = (self.gpr[i] & HI64) | v as u128;
    }
    /// Write a 32-bit result sign-extended into the low 64 bits.
    #[inline(always)]
    pub(super) fn set32(&mut self, i: usize, v: u32) {
        self.set64(i, sext32(v));
    }
    #[inline(always)]
    fn set_lo_hi32(&mut self, lo: u32, hi: u32) {
        self.lo = (self.lo & HI64) | sext32(lo) as u128;
        self.hi = (self.hi & HI64) | sext32(hi) as u128;
    }
    #[inline(always)]
    fn jump(&mut self, target: u32) {
        self.next_pc = target;
        self.branch_pending = true;
    }
    #[inline(always)]
    fn ea(&self, op: u32) -> u32 {
        (self.r64(f_rs(op)).wrapping_add(simm(op))) as u32
    }

    #[inline(always)]
    fn fetch(bus: &mut Bus, pc: u32) -> Option<u32> {
        mem::rd32(bus, pc)
    }

    /// Execute one instruction (including interrupt/exception entry) and return the
    /// number of EE cycles it consumed.
    pub fn step(&mut self, bus: &mut Bus) -> u32 {
        self.sync_mmu(bus);
        let cycles = match self.check_interrupts(bus) {
            Some(c) => c,
            None => {
                let pc = self.pc;
                self.cur_pc = pc;
                self.in_delay_slot = self.branch_pending;
                self.branch_pending = false;
                if pc & 3 != 0 {
                    self.address_error(bus, false, pc, 0)
                } else if let Some(op) = Self::fetch(bus, pc) {
                    self.pc = self.next_pc;
                    self.next_pc = self.pc.wrapping_add(4);
                    let c = self.execute(bus, op);
                    self.gpr[0] = 0;
                    c
                } else {
                    // Instruction fetch through an unmapped / invalid page.
                    self.mem_fault(bus, 0)
                }
            }
        };
        self.tick_count(cycles);
        cycles
    }

    /// Out-of-line `execute` for the block executor's generic handler.
    #[inline(never)]
    pub(super) fn execute_generic(&mut self, bus: &mut Bus, op: u32) -> u32 {
        self.execute(bus, op)
    }

    #[inline(always)]
    fn execute(&mut self, bus: &mut Bus, op: u32) -> u32 {
        let rs = f_rs(op);
        let rt = f_rt(op);
        match op >> 26 {
            0x00 => self.op_special(bus, op),
            0x01 => self.op_regimm(bus, op),
            0x02 => {
                // J
                self.jump((self.pc & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2));
                cost::BRANCH
            }
            0x03 => {
                // JAL
                self.set32(31, self.next_pc);
                self.jump((self.pc & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2));
                cost::BRANCH
            }
            0x04 => {
                let t = self.r64(rs) == self.r64(rt);
                self.branch(t, op as i16, false);
                cost::BRANCH
            }
            0x05 => {
                let t = self.r64(rs) != self.r64(rt);
                self.branch(t, op as i16, false);
                cost::BRANCH
            }
            0x06 => {
                let t = (self.r64(rs) as i64) <= 0;
                self.branch(t, op as i16, false);
                cost::BRANCH
            }
            0x07 => {
                let t = (self.r64(rs) as i64) > 0;
                self.branch(t, op as i16, false);
                cost::BRANCH
            }
            0x08 => {
                // ADDI
                match (self.r32(rs) as i32).checked_add(op as i16 as i32) {
                    Some(v) => {
                        self.set32(rt, v as u32);
                        cost::ALU
                    }
                    None => self.exception(bus, exc::OV, op),
                }
            }
            0x09 => {
                self.set32(rt, self.r32(rs).wrapping_add(op as i16 as i32 as u32));
                cost::ALU
            }
            0x0A => {
                self.set64(rt, ((self.r64(rs) as i64) < (simm(op) as i64)) as u64);
                cost::ALU
            }
            0x0B => {
                self.set64(rt, (self.r64(rs) < simm(op)) as u64);
                cost::ALU
            }
            0x0C => {
                self.set64(rt, self.r64(rs) & (op & 0xFFFF) as u64);
                cost::ALU
            }
            0x0D => {
                self.set64(rt, self.r64(rs) | (op & 0xFFFF) as u64);
                cost::ALU
            }
            0x0E => {
                self.set64(rt, self.r64(rs) ^ (op & 0xFFFF) as u64);
                cost::ALU
            }
            0x0F => {
                self.set32(rt, op << 16);
                cost::ALU
            }
            0x10 => self.op_cop0(bus, op),
            0x11 => super::fpu::execute(self, op),
            0x12 => crate::vu::cop2(self, bus, op),
            0x14 => {
                let t = self.r64(rs) == self.r64(rt);
                self.branch(t, op as i16, true);
                cost::BRANCH
            }
            0x15 => {
                let t = self.r64(rs) != self.r64(rt);
                self.branch(t, op as i16, true);
                cost::BRANCH
            }
            0x16 => {
                let t = (self.r64(rs) as i64) <= 0;
                self.branch(t, op as i16, true);
                cost::BRANCH
            }
            0x17 => {
                let t = (self.r64(rs) as i64) > 0;
                self.branch(t, op as i16, true);
                cost::BRANCH
            }
            0x18 => {
                // DADDI
                match (self.r64(rs) as i64).checked_add(simm(op) as i64) {
                    Some(v) => {
                        self.set64(rt, v as u64);
                        cost::ALU
                    }
                    None => self.exception(bus, exc::OV, op),
                }
            }
            0x19 => {
                self.set64(rt, self.r64(rs).wrapping_add(simm(op)));
                cost::ALU
            }
            0x1A => {
                // LDL
                let a = self.ea(op);
                let s = (a & 7) * 8;
                let d = m!(self, bus, op, mem::rd64(bus, a & !7));
                let mask = 0x00FF_FFFF_FFFF_FFFFu64 >> s;
                self.set64(rt, (self.r64(rt) & mask) | (d << (56 - s)));
                cost::LOAD
            }
            0x1B => {
                // LDR
                let a = self.ea(op);
                let s = (a & 7) * 8;
                let d = m!(self, bus, op, mem::rd64(bus, a & !7));
                let mask = if s == 0 { 0 } else { u64::MAX << (64 - s) };
                self.set64(rt, (self.r64(rt) & mask) | (d >> s));
                cost::LOAD
            }
            0x1C => super::mmi::execute(self, op),
            0x1E => {
                // LQ
                let a = self.ea(op) & !15;
                self.gpr[rt] = m!(self, bus, op, mem::rd128(bus, a));
                cost::LOAD
            }
            0x1F => {
                // SQ
                let a = self.ea(op) & !15;
                m!(self, bus, op, mem::wr128(bus, a, self.gpr[rt]));
                cost::STORE
            }
            0x20 => {
                let a = self.ea(op);
                let v = m!(self, bus, op, mem::rd8(bus, a));
                self.set64(rt, v as i8 as i64 as u64);
                cost::LOAD
            }
            0x21 => {
                let a = self.ea(op);
                if a & 1 != 0 {
                    return self.address_error(bus, false, a, op);
                }
                let v = m!(self, bus, op, mem::rd16(bus, a));
                self.set64(rt, v as i16 as i64 as u64);
                cost::LOAD
            }
            0x22 => {
                // LWL
                let a = self.ea(op);
                let s = (a & 3) * 8;
                let w = m!(self, bus, op, mem::rd32(bus, a & !3));
                let v = (self.r32(rt) & (0x00FF_FFFFu32 >> s)) | (w << (24 - s));
                self.set32(rt, v);
                cost::LOAD
            }
            0x23 => {
                let a = self.ea(op);
                if a & 3 != 0 {
                    return self.address_error(bus, false, a, op);
                }
                let v = m!(self, bus, op, mem::rd32(bus, a));
                self.set32(rt, v);
                cost::LOAD
            }
            0x24 => {
                let a = self.ea(op);
                let v = m!(self, bus, op, mem::rd8(bus, a));
                self.set64(rt, v as u64);
                cost::LOAD
            }
            0x25 => {
                let a = self.ea(op);
                if a & 1 != 0 {
                    return self.address_error(bus, false, a, op);
                }
                let v = m!(self, bus, op, mem::rd16(bus, a));
                self.set64(rt, v as u64);
                cost::LOAD
            }
            0x26 => {
                // LWR
                let a = self.ea(op);
                let s = (a & 3) * 8;
                let w = m!(self, bus, op, mem::rd32(bus, a & !3));
                if s == 0 {
                    self.set32(rt, w);
                } else {
                    let v = (self.r32(rt) & (0xFFFF_FF00u32 << (24 - s))) | (w >> s);
                    // Partial load: bits 63..32 are left unchanged.
                    self.set64(rt, (self.r64(rt) & 0xFFFF_FFFF_0000_0000) | v as u64);
                }
                cost::LOAD
            }
            0x27 => {
                // LWU
                let a = self.ea(op);
                if a & 3 != 0 {
                    return self.address_error(bus, false, a, op);
                }
                let v = m!(self, bus, op, mem::rd32(bus, a));
                self.set64(rt, v as u64);
                cost::LOAD
            }
            0x28 => {
                let a = self.ea(op);
                m!(self, bus, op, mem::wr8(bus, a, self.r32(rt) as u8));
                cost::STORE
            }
            0x29 => {
                let a = self.ea(op);
                if a & 1 != 0 {
                    return self.address_error(bus, true, a, op);
                }
                m!(self, bus, op, mem::wr16(bus, a, self.r32(rt) as u16));
                cost::STORE
            }
            0x2A => {
                // SWL
                let a = self.ea(op);
                let s = (a & 3) * 8;
                let al = a & !3;
                let m = m!(self, bus, op, mem::rd32_w(bus, al));
                let v = (self.r32(rt) >> (24 - s)) | (m & (0xFFFF_FF00u32 << s));
                m!(self, bus, op, mem::wr32(bus, al, v));
                cost::STORE
            }
            0x2B => {
                let a = self.ea(op);
                if a & 3 != 0 {
                    return self.address_error(bus, true, a, op);
                }
                m!(self, bus, op, mem::wr32(bus, a, self.r32(rt)));
                cost::STORE
            }
            0x2C => {
                // SDL
                let a = self.ea(op);
                let s = (a & 7) * 8;
                let al = a & !7;
                let m = m!(self, bus, op, mem::rd64_w(bus, al));
                let keep = if s == 56 { 0 } else { u64::MAX << (s + 8) };
                m!(self, bus, op, mem::wr64(bus, al, (self.r64(rt) >> (56 - s)) | (m & keep)));
                cost::STORE
            }
            0x2D => {
                // SDR
                let a = self.ea(op);
                let s = (a & 7) * 8;
                let al = a & !7;
                let m = m!(self, bus, op, mem::rd64_w(bus, al));
                let keep = if s == 0 { 0 } else { u64::MAX >> (64 - s) };
                m!(self, bus, op, mem::wr64(bus, al, (self.r64(rt) << s) | (m & keep)));
                cost::STORE
            }
            0x2E => {
                // SWR
                let a = self.ea(op);
                let s = (a & 3) * 8;
                let al = a & !3;
                let m = m!(self, bus, op, mem::rd32_w(bus, al));
                let v = (self.r32(rt) << s) | (m & (0x00FF_FFFFu32 >> (24 - s)));
                m!(self, bus, op, mem::wr32(bus, al, v));
                cost::STORE
            }
            0x2F => cost::ALU, // CACHE
            0x31 => {
                // LWC1
                let a = self.ea(op);
                if a & 3 != 0 {
                    return self.address_error(bus, false, a, op);
                }
                self.fpr[rt] = m!(self, bus, op, mem::rd32(bus, a));
                cost::LOAD
            }
            0x33 => cost::ALU, // PREF
            0x36 => crate::vu::lqc2(self, bus, op),
            0x37 => {
                // LD
                let a = self.ea(op);
                if a & 7 != 0 {
                    return self.address_error(bus, false, a, op);
                }
                let v = m!(self, bus, op, mem::rd64(bus, a));
                self.set64(rt, v);
                cost::LOAD
            }
            0x39 => {
                // SWC1
                let a = self.ea(op);
                if a & 3 != 0 {
                    return self.address_error(bus, true, a, op);
                }
                m!(self, bus, op, mem::wr32(bus, a, self.fpr[rt]));
                cost::STORE
            }
            0x3E => crate::vu::sqc2(self, bus, op),
            0x3F => {
                // SD
                let a = self.ea(op);
                if a & 7 != 0 {
                    return self.address_error(bus, true, a, op);
                }
                m!(self, bus, op, mem::wr64(bus, a, self.r64(rt)));
                cost::STORE
            }
            _ => self.exception(bus, exc::RI, op),
        }
    }

    #[inline(always)]
    fn op_special(&mut self, bus: &mut Bus, op: u32) -> u32 {
        let rs = f_rs(op);
        let rt = f_rt(op);
        let rd = f_rd(op);
        let sa = f_sa(op);
        match op & 63 {
            0x00 => self.set32(rd, self.r32(rt) << sa),
            0x02 => self.set32(rd, self.r32(rt) >> sa),
            0x03 => self.set32(rd, ((self.r32(rt) as i32) >> sa) as u32),
            0x04 => self.set32(rd, self.r32(rt) << (self.r32(rs) & 31)),
            0x06 => self.set32(rd, self.r32(rt) >> (self.r32(rs) & 31)),
            0x07 => self.set32(rd, ((self.r32(rt) as i32) >> (self.r32(rs) & 31)) as u32),
            0x08 => {
                // JR
                let t = self.r32(rs);
                self.jump(t);
                return cost::BRANCH;
            }
            0x09 => {
                // JALR
                let t = self.r32(rs);
                self.set32(rd, self.next_pc);
                self.jump(t);
                return cost::BRANCH;
            }
            0x0A => {
                if self.r64(rt) == 0 {
                    self.set64(rd, self.r64(rs));
                }
            }
            0x0B => {
                if self.r64(rt) != 0 {
                    self.set64(rd, self.r64(rs));
                }
            }
            0x0C => {
                // SYSCALL
                if bus.hle.enabled {
                    crate::hle::syscall(self, bus);
                    return cost::EXCEPTION;
                }
                return self.exception(bus, exc::SYS, op);
            }
            0x0D => return self.exception(bus, exc::BP, op),
            0x0F => return cost::SYNC,
            0x10 => {
                self.set64(rd, self.hi as u64);
                return cost::HILO;
            }
            0x11 => {
                self.hi = (self.hi & HI64) | self.r64(rs) as u128;
                return cost::HILO;
            }
            0x12 => {
                self.set64(rd, self.lo as u64);
                return cost::HILO;
            }
            0x13 => {
                self.lo = (self.lo & HI64) | self.r64(rs) as u128;
                return cost::HILO;
            }
            0x14 => self.set64(rd, self.r64(rt) << (self.r32(rs) & 63)),
            0x16 => self.set64(rd, self.r64(rt) >> (self.r32(rs) & 63)),
            0x17 => self.set64(rd, ((self.r64(rt) as i64) >> (self.r32(rs) & 63)) as u64),
            0x18 => {
                // MULT (R5900: also writes LO to rd)
                let p = (self.r32(rs) as i32 as i64).wrapping_mul(self.r32(rt) as i32 as i64);
                self.set_lo_hi32(p as u32, (p >> 32) as u32);
                self.set32(rd, p as u32);
                return cost::MULT;
            }
            0x19 => {
                let p = (self.r32(rs) as u64) * (self.r32(rt) as u64);
                self.set_lo_hi32(p as u32, (p >> 32) as u32);
                self.set32(rd, p as u32);
                return cost::MULT;
            }
            0x1A => {
                let n = self.r32(rs) as i32;
                let d = self.r32(rt) as i32;
                let (q, r) = if d == 0 {
                    (if n < 0 { 1 } else { -1 }, n)
                } else {
                    (n.wrapping_div(d), n.wrapping_rem(d))
                };
                self.set_lo_hi32(q as u32, r as u32);
                return cost::DIV;
            }
            0x1B => {
                let n = self.r32(rs);
                let d = self.r32(rt);
                let (q, r) = if d == 0 { (u32::MAX, n) } else { (n / d, n % d) };
                self.set_lo_hi32(q, r);
                return cost::DIV;
            }
            0x20 => match (self.r32(rs) as i32).checked_add(self.r32(rt) as i32) {
                Some(v) => self.set32(rd, v as u32),
                None => return self.exception(bus, exc::OV, op),
            },
            0x21 => self.set32(rd, self.r32(rs).wrapping_add(self.r32(rt))),
            0x22 => match (self.r32(rs) as i32).checked_sub(self.r32(rt) as i32) {
                Some(v) => self.set32(rd, v as u32),
                None => return self.exception(bus, exc::OV, op),
            },
            0x23 => self.set32(rd, self.r32(rs).wrapping_sub(self.r32(rt))),
            0x24 => self.set64(rd, self.r64(rs) & self.r64(rt)),
            0x25 => self.set64(rd, self.r64(rs) | self.r64(rt)),
            0x26 => self.set64(rd, self.r64(rs) ^ self.r64(rt)),
            0x27 => self.set64(rd, !(self.r64(rs) | self.r64(rt))),
            0x28 => {
                self.set64(rd, self.sa as u64);
                return cost::HILO;
            }
            0x29 => {
                self.sa = self.r32(rs);
                return cost::HILO;
            }
            0x2A => self.set64(rd, ((self.r64(rs) as i64) < (self.r64(rt) as i64)) as u64),
            0x2B => self.set64(rd, (self.r64(rs) < self.r64(rt)) as u64),
            0x2C => match (self.r64(rs) as i64).checked_add(self.r64(rt) as i64) {
                Some(v) => self.set64(rd, v as u64),
                None => return self.exception(bus, exc::OV, op),
            },
            0x2D => self.set64(rd, self.r64(rs).wrapping_add(self.r64(rt))),
            0x2E => match (self.r64(rs) as i64).checked_sub(self.r64(rt) as i64) {
                Some(v) => self.set64(rd, v as u64),
                None => return self.exception(bus, exc::OV, op),
            },
            0x2F => self.set64(rd, self.r64(rs).wrapping_sub(self.r64(rt))),
            0x30..=0x36 => {
                let a = self.r64(rs);
                let b = self.r64(rt);
                let trap = match op & 63 {
                    0x30 => (a as i64) >= (b as i64),
                    0x31 => a >= b,
                    0x32 => (a as i64) < (b as i64),
                    0x33 => a < b,
                    0x34 => a == b,
                    0x36 => a != b,
                    _ => return self.exception(bus, exc::RI, op),
                };
                if trap {
                    return self.exception(bus, exc::TR, op);
                }
            }
            0x38 => self.set64(rd, self.r64(rt) << sa),
            0x3A => self.set64(rd, self.r64(rt) >> sa),
            0x3B => self.set64(rd, ((self.r64(rt) as i64) >> sa) as u64),
            0x3C => self.set64(rd, self.r64(rt) << (sa + 32)),
            0x3E => self.set64(rd, self.r64(rt) >> (sa + 32)),
            0x3F => self.set64(rd, ((self.r64(rt) as i64) >> (sa + 32)) as u64),
            _ => return self.exception(bus, exc::RI, op),
        }
        cost::ALU
    }

    #[inline(always)]
    fn op_regimm(&mut self, bus: &mut Bus, op: u32) -> u32 {
        let rs = f_rs(op);
        let s = self.r64(rs) as i64;
        let off = op as i16;
        match f_rt(op) {
            0x00 => self.branch(s < 0, off, false),
            0x01 => self.branch(s >= 0, off, false),
            0x02 => self.branch(s < 0, off, true),
            0x03 => self.branch(s >= 0, off, true),
            0x08..=0x0E => {
                let i = simm(op);
                let trap = match f_rt(op) {
                    0x08 => s >= i as i64,
                    0x09 => (s as u64) >= i,
                    0x0A => s < i as i64,
                    0x0B => (s as u64) < i,
                    0x0C => s == i as i64,
                    0x0E => s != i as i64,
                    _ => return self.exception(bus, exc::RI, op),
                };
                if trap {
                    return self.exception(bus, exc::TR, op);
                }
                return cost::ALU;
            }
            0x10..=0x13 => {
                let link = self.next_pc;
                self.set32(31, link);
                let t = match f_rt(op) {
                    0x10 | 0x12 => s < 0,
                    _ => s >= 0,
                };
                self.branch(t, off, f_rt(op) >= 0x12);
            }
            // MTSAB / MTSAH: SA holds a bit count (QFSRV shifts (rs:rt) right by SA bits).
            0x18 => {
                self.sa = ((self.r32(rs) ^ op) & 0xF) << 3;
                return cost::ALU;
            }
            0x19 => {
                self.sa = ((self.r32(rs) ^ op) & 0x7) << 4;
                return cost::ALU;
            }
            _ => return self.exception(bus, exc::RI, op),
        }
        cost::BRANCH
    }

    /// Current value of the COP0 Count register (exposed for debuggers).
    pub fn count(&self) -> u32 {
        self.cop0[COUNT]
    }
}

#[cfg(test)]
mod tests {
    use super::super::cop0::*;
    use super::*;

    const BASE: u32 = 0x8000_1000;

    fn r(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    }
    fn i(opc: u32, rs: u32, rt: u32, imm: i32) -> u32 {
        (opc << 26) | (rs << 21) | (rt << 16) | (imm as u32 & 0xFFFF)
    }
    fn regimm(rs: u32, kind: u32, imm: i32) -> u32 {
        i(1, rs, kind, imm)
    }
    const NOP: u32 = 0;
    fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
        i(0x09, rs, rt, imm)
    }
    fn lui(rt: u32, imm: u32) -> u32 {
        i(0x0F, 0, rt, imm as i32)
    }
    fn ori(rt: u32, rs: u32, imm: u32) -> u32 {
        i(0x0D, rs, rt, imm as i32)
    }
    fn mtc0(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
    }
    fn mfc0(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (rt << 16) | (rd << 11)
    }
    const ERET: u32 = (0x10 << 26) | (0x10 << 21) | 0x18;

    fn setup(prog: &[u32]) -> (Ee, Bus) {
        let mut ee = Ee::new();
        let mut bus = Bus::new();
        bus.mmu.install_flat();
        for (k, w) in prog.iter().enumerate() {
            bus.write32(BASE + 4 * k as u32, *w);
        }
        ee.cop0[STATUS] = 0; // kernel mode, no BEV/ERL
        ee.set_pc(BASE);
        (ee, bus)
    }

    /// Run until pc leaves the program (end address) or `max` steps.
    fn run(prog: &[u32]) -> (Ee, Bus) {
        let (mut ee, mut bus) = setup(prog);
        let end = BASE + 4 * prog.len() as u32;
        for _ in 0..10_000 {
            if ee.pc == end || ee.halted {
                break;
            }
            ee.step(&mut bus);
        }
        (ee, bus)
    }

    #[test]
    fn arithmetic_sign_extension() {
        let (ee, _) = run(&[
            lui(1, 0x7FFF),
            ori(1, 1, 0xFFFF),           // r1 = 0x7FFFFFFF
            addiu(2, 1, 1),              // r2 = 0x80000000 sign-extended
            r(0x21, 1, 1, 3, 0),         // ADDU r3 = 0xFFFFFFFE sext
            r(0x23, 0, 1, 4, 0),         // SUBU r4 = -r1
            r(0x00, 0, 1, 5, 1),         // SLL r5 = r1 << 1 = 0xFFFFFFFE sext
            r(0x02, 0, 2, 6, 4),         // SRL r6 = 0x08000000
            r(0x03, 0, 2, 7, 4),         // SRA r7 = 0xF8000000 sext
            lui(8, 0x8000),              // r8 = 0xFFFFFFFF80000000
            i(0x0B, 0, 9, -1),           // SLTIU r9 = 0 < 0xFFFF..FF = 1
            i(0x0A, 8, 10, 0),           // SLTI r10 = r8 < 0 = 1
            r(0x2B, 8, 0, 11, 0),        // SLTU r11 = r8 < 0 = 0
            addiu(0, 0, 5),              // r0 stays 0
        ]);
        assert_eq!(ee.gpr[1], 0x7FFF_FFFF);
        assert_eq!(ee.gpr[2], 0xFFFF_FFFF_8000_0000);
        assert_eq!(ee.gpr[3], 0xFFFF_FFFF_FFFF_FFFE);
        assert_eq!(ee.gpr[4], 0xFFFF_FFFF_8000_0001);
        assert_eq!(ee.gpr[5], 0xFFFF_FFFF_FFFF_FFFE);
        assert_eq!(ee.gpr[6], 0x0800_0000);
        assert_eq!(ee.gpr[7], 0xFFFF_FFFF_F800_0000);
        assert_eq!(ee.gpr[8], 0xFFFF_FFFF_8000_0000);
        assert_eq!(ee.gpr[9], 1);
        assert_eq!(ee.gpr[10], 1);
        assert_eq!(ee.gpr[11], 0);
        assert_eq!(ee.gpr[0], 0);
    }

    #[test]
    fn upper_128_preserved() {
        let (mut ee, mut bus) = setup(&[addiu(1, 1, 1), r(0x2D, 1, 1, 1, 0)]);
        ee.gpr[1] = (0xABCDu128 << 64) | 5;
        ee.step(&mut bus);
        ee.step(&mut bus);
        assert_eq!(ee.gpr[1], (0xABCDu128 << 64) | 12);
    }

    #[test]
    fn overflow_exception() {
        let (mut ee, mut bus) = setup(&[lui(1, 0x7FFF), ori(1, 1, 0xFFFF), i(0x08, 1, 2, 1)]);
        for _ in 0..3 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.pc, 0x8000_0180);
        assert_eq!(ee.cop0[EPC], BASE + 8);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 0x1F, exc::OV);
        assert_eq!(ee.gpr[2], 0);
        assert!(ee.cop0[STATUS] & ST_EXL != 0);

        // HLE mode: halt with a diagnostic instead.
        let (mut ee, mut bus) = setup(&[lui(1, 0x7FFF), ori(1, 1, 0xFFFF), i(0x08, 1, 2, 1)]);
        bus.hle.enabled = true;
        for _ in 0..3 {
            ee.step(&mut bus);
        }
        assert!(ee.halted);
        assert!(String::from_utf8_lossy(&bus.tty).contains("overflow"));
    }

    #[test]
    fn ops_64bit() {
        let (ee, _) = run(&[
            addiu(1, 0, -1),                // r1 = -1 (64-bit)
            r(0x3E, 0, 1, 2, 0),            // DSRL32 r2 = 0xFFFFFFFF
            r(0x3C, 0, 2, 3, 4),            // DSLL32 r3 = 0xFFFFFFFF << 36
            r(0x3B, 0, 3, 4, 8),            // DSRA r4
            r(0x38, 0, 2, 5, 16),           // DSLL r5
            r(0x3E, 0, 1, 6, 28),           // DSRL32 r6 = 0xF
            r(0x3F, 0, 3, 7, 0),            // DSRA32 r7
            r(0x2D, 2, 2, 8, 0),            // DADDU r8 = 0x1FFFFFFFE
            r(0x2F, 0, 2, 9, 0),            // DSUBU r9 = -0xFFFFFFFF
            i(0x19, 2, 10, 1),              // DADDIU r10 = 0x100000000
            addiu(11, 0, 40),
            r(0x14, 11, 2, 12, 0),          // DSLLV r12 = 0xFFFFFFFF << 40
            r(0x17, 11, 3, 13, 0),          // DSRAV r13
            r(0x16, 11, 1, 14, 0),          // DSRLV r14 = 0xFFFFFF
        ]);
        assert_eq!(ee.gpr[2], 0xFFFF_FFFF);
        assert_eq!(ee.gpr[3], 0xFFFF_FFF0_0000_0000);
        assert_eq!(ee.gpr[4], 0xFFFF_FFFF_F000_0000);
        assert_eq!(ee.gpr[5], 0x0000_FFFF_FFFF_0000);
        assert_eq!(ee.gpr[6], 0xF);
        assert_eq!(ee.gpr[7], 0xFFFF_FFFF_FFFF_FFF0);
        assert_eq!(ee.gpr[8], 0x1_FFFF_FFFE);
        assert_eq!(ee.gpr[9], 0xFFFF_FFFF_0000_0001);
        assert_eq!(ee.gpr[10], 0x1_0000_0000);
        assert_eq!(ee.gpr[12], 0xFFFF_FF00_0000_0000);
        assert_eq!(ee.gpr[13], 0xFFFF_FFFF_FFFF_FFFF);
        assert_eq!(ee.gpr[14], 0xFF_FFFF);
    }

    #[test]
    fn branches_and_delay_slots() {
        // BEQ taken: delay slot executes, skipped instruction does not.
        let (ee, _) = run(&[
            i(0x04, 0, 0, 2),  // BEQ r0,r0,+2 -> BASE+12
            addiu(1, 0, 1),    // delay slot
            addiu(2, 0, 2),    // skipped
            addiu(3, 0, 3),    // target
        ]);
        assert_eq!((ee.gpr[1], ee.gpr[2], ee.gpr[3]), (1, 0, 3));

        // BNE not taken: delay slot executes, fallthrough continues.
        let (ee, _) = run(&[i(0x05, 0, 0, 2), addiu(1, 0, 1), addiu(2, 0, 2), addiu(3, 0, 3)]);
        assert_eq!((ee.gpr[1], ee.gpr[2], ee.gpr[3]), (1, 2, 3));

        // BNEL not taken: delay slot nullified.
        let (ee, _) = run(&[i(0x15, 0, 0, 2), addiu(1, 0, 1), addiu(2, 0, 2), addiu(3, 0, 3)]);
        assert_eq!((ee.gpr[1], ee.gpr[2], ee.gpr[3]), (0, 2, 3));

        // BEQL taken: delay slot executes.
        let (ee, _) = run(&[i(0x14, 0, 0, 2), addiu(1, 0, 1), addiu(2, 0, 2), addiu(3, 0, 3)]);
        assert_eq!((ee.gpr[1], ee.gpr[2], ee.gpr[3]), (1, 0, 3));

        // Loop: count r1 down from 5 with BGTZ, accumulate in r2 in the delay slot.
        let (ee, _) = run(&[
            addiu(1, 0, 5),
            addiu(1, 1, -1),     // loop:
            i(0x07, 1, 0, -2),   // BGTZ r1, loop
            addiu(2, 2, 1),      // delay slot
        ]);
        assert_eq!((ee.gpr[1], ee.gpr[2]), (0, 5));

        // BLTZAL + JR ra, JAL.
        let (ee, _) = run(&[
            addiu(1, 0, -1),
            regimm(1, 0x10, 4),   // BLTZAL r1, +4 -> BASE+24
            NOP,
            addiu(5, 0, 5),       // return here (BASE+12)
            i(0x02, 0, 0, 0) | (((BASE + 36) >> 2) & 0x03FF_FFFF), // J end
            NOP,
            r(0x08, 31, 0, 0, 0), // BASE+24: JR ra
            addiu(4, 0, 4),       // delay slot
            NOP,                  // BASE+32 (not executed)
        ]);
        assert_eq!(ee.gpr[31], 0xFFFF_FFFF_8000_100C);
        assert_eq!((ee.gpr[4], ee.gpr[5]), (4, 5));
        assert_eq!(ee.pc, BASE + 36);
    }

    #[test]
    fn delay_slot_flags() {
        let (mut ee, mut bus) = setup(&[i(0x04, 0, 0, 2), NOP, NOP, NOP]);
        ee.step(&mut bus);
        assert!(ee.branch_pending && !ee.in_delay_slot);
        ee.step(&mut bus);
        assert!(ee.in_delay_slot && !ee.branch_pending);
        assert_eq!(ee.pc, BASE + 12);
        ee.step(&mut bus);
        assert!(!ee.in_delay_slot);
    }

    #[test]
    fn jalr_link() {
        let (ee, _) = run(&[
            lui(1, 0x8000),
            ori(1, 1, 0x1014),
            r(0x09, 1, 0, 7, 0), // JALR r7, r1
            NOP,
            addiu(2, 0, 9), // skipped
            addiu(3, 0, 3), // BASE+0x14
        ]);
        assert_eq!(ee.gpr[7], 0xFFFF_FFFF_8000_1010);
        assert_eq!((ee.gpr[2], ee.gpr[3]), (0, 3));
    }

    #[test]
    fn unaligned_loads_stores() {
        let (mut ee, mut bus) = setup(&[
            i(0x22, 1, 2, 5),  // LWL r2, 5(r1)
            i(0x26, 1, 2, 2),  // LWR r2, 2(r1)  -> word at 2..5
            i(0x1A, 1, 3, 10), // LDL r3, 10(r1)
            i(0x1B, 1, 3, 3),  // LDR r3, 3(r1)  -> dword at 3..10
            i(0x2A, 1, 4, 0x25), // SWL r4, 0x25(r1)
            i(0x2E, 1, 4, 0x22), // SWR r4, 0x22(r1) -> store word at 0x22..0x25
            i(0x2C, 1, 4, 0x4E), // SDL r4, 0x4E(r1)
            i(0x2D, 1, 4, 0x47), // SDR r4, 0x47(r1) -> dword at 0x47..0x4E
        ]);
        let data = 0x2000u32;
        for k in 0..16u32 {
            bus.write8(data + k, (0x10 + k) as u8);
        }
        ee.gpr[1] = data as u128;
        ee.gpr[2] = 0xAAAA_AAAA_AAAA_AAAA;
        ee.gpr[4] = 0x8877_6655_4433_2211;
        for _ in 0..8 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.gpr[2] as u64, 0x15141312);
        assert_eq!(ee.gpr[3] as u64, 0x1A19_1817_1615_1413);
        // word store
        assert_eq!(bus.read32(data + 0x20), 0x2211_0000);
        assert_eq!(bus.read32(data + 0x24), 0x0000_4433);
        assert_eq!(bus.read64(data + 0x40), 0x1100_0000_0000_0000);
        assert_eq!(bus.read64(data + 0x48), 0x0088_7766_5544_3322);

        // LWR partial keeps upper bits; LWL alone sign-extends.
        let (mut ee, mut bus) = setup(&[i(0x26, 1, 2, 1), i(0x22, 1, 3, 3)]);
        bus.write32(data, 0x8070_6050);
        ee.gpr[1] = data as u128;
        ee.gpr[2] = 0x1234_5678_9ABC_DEF0;
        ee.gpr[3] = 0;
        ee.step(&mut bus);
        ee.step(&mut bus);
        assert_eq!(ee.gpr[2] as u64, 0x1234_5678_9A80_7060);
        assert_eq!(ee.gpr[3] as u64, 0xFFFF_FFFF_8070_6050);
    }

    #[test]
    fn aligned_loads_stores_and_lq_sq() {
        let (mut ee, mut bus) = setup(&[
            i(0x20, 1, 2, 3),   // LB
            i(0x24, 1, 3, 3),   // LBU
            i(0x21, 1, 4, 2),   // LH
            i(0x25, 1, 5, 2),   // LHU
            i(0x23, 1, 6, 0),   // LW
            i(0x27, 1, 7, 0),   // LWU
            i(0x37, 1, 8, 0),   // LD
            i(0x1E, 1, 9, 7),   // LQ (aligned down)
            i(0x1F, 1, 9, 0x2F), // SQ to +0x20
            i(0x3F, 1, 8, 0x40), // SD
            i(0x31, 1, 1, 0),   // LWC1 f1
        ]);
        let data = 0x3000u32;
        bus.write64(data, 0x0102_0304_F0E0_8070);
        bus.write64(data + 8, 0x1111_2222_3333_4444);
        ee.gpr[1] = data as u128;
        for _ in 0..11 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.gpr[2] as u64, 0xFFFF_FFFF_FFFF_FFF0);
        assert_eq!(ee.gpr[3], 0xF0);
        assert_eq!(ee.gpr[4] as u64, 0xFFFF_FFFF_FFFF_F0E0);
        assert_eq!(ee.gpr[5], 0xF0E0);
        assert_eq!(ee.gpr[6] as u64, 0xFFFF_FFFF_F0E0_8070);
        assert_eq!(ee.gpr[7], 0xF0E0_8070);
        assert_eq!(ee.gpr[8], 0x0102_0304_F0E0_8070);
        let q = 0x1111_2222_3333_4444_0102_0304_F0E0_8070u128;
        assert_eq!(ee.gpr[9], q);
        assert_eq!(bus.read128(data + 0x20), q);
        assert_eq!(bus.read64(data + 0x40), 0x0102_0304_F0E0_8070);
        assert_eq!(ee.fpr[1], 0xF0E0_8070);

        // Misaligned LW raises AdEL with BadVAddr.
        let (mut ee, mut bus) = setup(&[i(0x23, 1, 2, 2)]);
        ee.gpr[1] = data as u128;
        ee.step(&mut bus);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 0x1F, exc::ADEL);
        assert_eq!(ee.cop0[BADVADDR], data + 2);
        assert_eq!(ee.pc, 0x8000_0180);
    }

    #[test]
    fn mult_div() {
        let (ee, _) = run(&[
            addiu(1, 0, -3),
            addiu(2, 0, 7),
            r(0x18, 1, 2, 3, 0),  // MULT r3 = -21
            r(0x10, 0, 0, 4, 0),  // MFHI r4 = -1
            r(0x12, 0, 0, 5, 0),  // MFLO r5 = -21
            r(0x19, 1, 2, 6, 0),  // MULTU: 0xFFFFFFFD * 7
            r(0x10, 0, 0, 7, 0),  // MFHI = 6
            r(0x1A, 1, 2, 0, 0),  // DIV -3/7 -> q 0 r -3
            r(0x12, 0, 0, 8, 0),
            r(0x10, 0, 0, 9, 0),
            r(0x1B, 1, 2, 0, 0),  // DIVU 0xFFFFFFFD/7
            r(0x12, 0, 0, 10, 0),
            r(0x10, 0, 0, 11, 0),
            r(0x1A, 2, 0, 0, 0),  // DIV by zero
            r(0x12, 0, 0, 12, 0),
            r(0x10, 0, 0, 13, 0),
            r(0x13, 2, 0, 0, 0),  // MTLO
            r(0x12, 0, 0, 14, 0),
        ]);
        assert_eq!(ee.gpr[3] as u64, (-21i64) as u64);
        assert_eq!(ee.gpr[4] as u64, u64::MAX);
        assert_eq!(ee.gpr[5] as u64, (-21i64) as u64);
        assert_eq!(ee.gpr[6] as u64, 0xFFFF_FFFF_FFFF_FFEB);
        assert_eq!(ee.gpr[7], 6);
        assert_eq!(ee.gpr[8], 0);
        assert_eq!(ee.gpr[9] as u64, (-3i64) as u64);
        assert_eq!(ee.gpr[10] as u64, (0xFFFF_FFFDu32 / 7) as u64);
        assert_eq!(ee.gpr[11] as u64, (0xFFFF_FFFDu32 % 7) as u64);
        assert_eq!(ee.gpr[12] as u64, u64::MAX);
        assert_eq!(ee.gpr[13], 7);
        assert_eq!(ee.gpr[14], 7);
    }

    #[test]
    fn movz_movn_sa() {
        let (ee, _) = run(&[
            addiu(1, 0, 11),
            r(0x0A, 1, 0, 2, 0),        // MOVZ r2 = r1 (r0 == 0)
            r(0x0B, 1, 0, 3, 0),        // MOVN no move
            regimm(1, 0x18, 0x5),       // MTSAB (11 ^ 5) & 15 = 14 bytes
            r(0x28, 0, 0, 4, 0),        // MFSA
        ]);
        assert_eq!((ee.gpr[2], ee.gpr[3], ee.gpr[4]), (11, 0, 14 * 8));
    }

    #[test]
    fn performance_counters_count_cycles() {
        // PCCR: CTE, counter 0 = processor cycles in kernel mode; counter 1 has event 0.
        let (ee, _) = run(&[
            lui(1, 0x8000),
            ori(1, 1, 0x24),
            mtc0(0, 25) | 1,  // MTPC PCR0 = 0
            mtc0(1, 25),      // MTPS PCCR
            NOP,
            NOP,
            NOP,
            mfc0(2, 25) | 1,  // MFPC r2 = PCR0
            mfc0(3, 25) | 3,  // MFPC r3 = PCR1
            mtc0(0, 25),      // counting off
            mfc0(4, 25) | 1,
            NOP,
            NOP,
            mfc0(5, 25) | 1,
            mfc0(6, 25),      // MFPS r6 = PCCR
        ]);
        assert!(ee.gpr[2] as u32 >= 4, "PCR0 {}", ee.gpr[2]);
        assert_eq!(ee.gpr[3], 0);
        assert!(ee.gpr[4] as u32 > ee.gpr[2] as u32);
        assert_eq!(ee.gpr[5], ee.gpr[4]);
        assert_eq!(ee.gpr[6], 0);
    }

    #[test]
    fn count_compare_interrupt_and_eret() {
        // handler at 0x80000200: mfc0 r10, Cause; set Compare far away (ack); eret
        let (mut ee, mut bus) = setup(&[
            addiu(1, 1, 1),
            i(0x04, 0, 0, -2), // BEQ loop (back to BASE)
            NOP,
        ]);
        let h = 0x8000_0200u32;
        let handler = [
            mfc0(10, CAUSE as u32),
            addiu(11, 11, 1),
            lui(12, 0x7FFF),
            mtc0(12, COMPARE as u32),
            ERET,
        ];
        for (k, w) in handler.iter().enumerate() {
            bus.write32(h + 4 * k as u32, *w);
        }
        ee.cop0[COMPARE] = 50;
        ee.cop0[STATUS] = ST_IE | ST_EIE | ST_IM7;
        let mut entered = false;
        for _ in 0..200 {
            ee.step(&mut bus);
            if ee.pc == h && !entered {
                entered = true;
                assert!(ee.cop0[STATUS] & ST_EXL != 0);
                assert_eq!((ee.cop0[CAUSE] >> 2) & 0x1F, 0);
                assert!(ee.cop0[COUNT] >= 50);
                let epc = ee.cop0[EPC];
                assert!(epc == BASE || epc == BASE + 4, "epc {epc:08X}");
            }
        }
        assert!(entered);
        assert_eq!(ee.gpr[11], 1, "interrupt taken exactly once");
        assert!(ee.gpr[10] as u32 & CAUSE_IP7 != 0);
        assert_eq!(ee.cop0[CAUSE] & CAUSE_IP7, 0);
        assert_eq!(ee.cop0[STATUS] & ST_EXL, 0);
        assert!(ee.gpr[1] > 30, "loop resumed after ERET");
    }

    #[test]
    fn interrupt_masked() {
        let (mut ee, mut bus) = setup(&[NOP, NOP, NOP, NOP]);
        ee.cop0[COMPARE] = 2;
        ee.cop0[STATUS] = ST_IE | ST_IM7; // EIE clear
        for _ in 0..4 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.pc, BASE + 16);
        assert!(ee.cop0[CAUSE] & CAUSE_IP7 != 0);
    }

    #[test]
    fn exception_in_delay_slot_sets_bd() {
        let (mut ee, mut bus) = setup(&[i(0x04, 0, 0, 4), r(0x0D, 0, 0, 0, 0)]); // BEQ; BREAK
        ee.cop0[STATUS] = ST_BEV;
        ee.step(&mut bus);
        ee.step(&mut bus);
        assert_eq!(ee.pc, 0xBFC0_0380);
        assert_eq!(ee.cop0[EPC], BASE);
        assert!(ee.cop0[CAUSE] & CAUSE_BD != 0);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 0x1F, exc::BP);
        assert!(!ee.branch_pending);
    }

    #[test]
    fn syscall_and_cop0_misc() {
        let (mut ee, mut bus) = setup(&[mfc0(1, PRID as u32), (0x10 << 26) | (0x10 << 21) | 0x38, r(0x0C, 0, 0, 0, 0)]);
        for _ in 0..3 {
            ee.step(&mut bus);
        }
        assert_eq!(ee.gpr[1], 0x2E20);
        assert!(ee.cop0[STATUS] & ST_EIE != 0);
        assert_eq!(ee.pc, 0x8000_0180);
        assert_eq!(ee.cop0[EPC], BASE + 8);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 0x1F, exc::SYS);

        // HLE: syscall returns to the next instruction.
        let (mut ee, mut bus) = setup(&[r(0x0C, 0, 0, 0, 0), addiu(2, 0, 1)]);
        bus.hle.enabled = true;
        ee.step(&mut bus);
        assert_eq!(ee.pc, BASE + 4);
        ee.step(&mut bus);
        assert_eq!(ee.gpr[2], 1);
    }

    #[test]
    fn traps() {
        let (mut ee, mut bus) = setup(&[regimm(0, 0x0C, 1), r(0x34, 0, 0, 0, 0)]); // TEQI r0,1 ; TEQ r0,r0
        ee.step(&mut bus);
        assert_eq!(ee.pc, BASE + 4);
        ee.step(&mut bus);
        assert_eq!((ee.cop0[CAUSE] >> 2) & 0x1F, exc::TR);
        assert_eq!(ee.cop0[EPC], BASE + 4);
    }
}
