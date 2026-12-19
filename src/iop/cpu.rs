//! R3000A interpreter (PS2 IOP).
//!
//! Model: `pc` is the next instruction to execute and `next_pc` the one after it; a branch
//! sets `next_pc` (so the delay slot at `pc` still executes). No load delay slots.
//! The core is generic over a small `Mem` trait so it can be unit-tested without a `Bus`.

use crate::bus::Bus;

/// Cycle cost of ordinary instructions.
const CYC_BASE: u32 = 1;
/// MULT/MULTU: R3000A latency depends on the magnitude of rs (6 / 9 / 13 cycles).
const CYC_MUL_FAST: u32 = 6;
const CYC_MUL_MID: u32 = 9;
const CYC_MUL_SLOW: u32 = 13;
/// DIV/DIVU latency.
const CYC_DIV: u32 = 36;

const STATUS_IEC: u32 = 1;
const STATUS_ISC: u32 = 1 << 16;
const STATUS_BEV: u32 = 1 << 22;
const CAUSE_IP2: u32 = 1 << 10;
const CAUSE_BD: u32 = 1 << 31;

const EXC_INT: u32 = 0;
const EXC_ADEL: u32 = 4;
const EXC_ADES: u32 = 5;
const EXC_SYS: u32 = 8;
const EXC_BP: u32 = 9;
const EXC_RI: u32 = 10;
const EXC_OV: u32 = 12;

pub const IOP_PRID: u32 = 0x1F;

/// Memory/interrupt interface used by the interpreter core.
trait Mem {
    fn read8(&mut self, addr: u32) -> u8;
    fn read16(&mut self, addr: u32) -> u16;
    fn read32(&mut self, addr: u32) -> u32;
    fn write8(&mut self, addr: u32, v: u8);
    fn write16(&mut self, addr: u32, v: u16);
    fn write32(&mut self, addr: u32, v: u32);
    fn irq_pending(&self) -> bool;
    fn tty_push(&mut self, b: u8);
    /// Fast instruction fetch for plain RAM/ROM; `None` means "use `read32` (and it is not plain)".
    #[inline]
    fn fetch_fast(&mut self, _addr: u32) -> Option<u32> {
        None
    }
    /// True if reading `addr` is a side-effect free RAM/ROM read.
    #[inline]
    fn plain(&self, _addr: u32) -> bool {
        true
    }
}

const IOP_RAM_MIRROR_END: u32 = 0x0080_0000;
const IOP_RAM_MASK: u32 = (crate::iop::IOP_RAM_SIZE as u32) - 1;
/// Longest loop (in instructions) considered for idle skipping.
const IDLE_MAX_INSNS: u32 = 8;

impl Mem for Bus {
    #[inline]
    fn read8(&mut self, a: u32) -> u8 {
        self.iop_read8(a)
    }
    #[inline]
    fn read16(&mut self, a: u32) -> u16 {
        self.iop_read16(a)
    }
    #[inline]
    fn read32(&mut self, a: u32) -> u32 {
        self.iop_read32(a)
    }
    #[inline]
    fn write8(&mut self, a: u32, v: u8) {
        self.iop_write8(a, v)
    }
    #[inline]
    fn write16(&mut self, a: u32, v: u16) {
        self.iop_write16(a, v)
    }
    #[inline]
    fn write32(&mut self, a: u32, v: u32) {
        self.iop_write32(a, v)
    }
    #[inline]
    fn irq_pending(&self) -> bool {
        self.iop.intc.pending()
    }
    fn tty_push(&mut self, b: u8) {
        self.iop.tty.push(b);
    }
    #[inline]
    fn fetch_fast(&mut self, a: u32) -> Option<u32> {
        if a >= 0xFFFE_0000 {
            return None;
        }
        let p = a & 0x1FFF_FFFF;
        if p < IOP_RAM_MIRROR_END {
            let i = (p & IOP_RAM_MASK) as usize;
            let s = self.iop.ram.get(i..i + 4)?;
            return Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        }
        if p >= crate::bus::BIOS_BASE {
            let i = (p - crate::bus::BIOS_BASE) as usize;
            let s = self.bios.get(i..i + 4)?;
            return Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        }
        None
    }
    #[inline]
    fn plain(&self, a: u32) -> bool {
        if a >= 0xFFFE_0000 {
            return false;
        }
        let p = a & 0x1FFF_FFFF;
        p < IOP_RAM_MIRROR_END || p >= crate::bus::BIOS_BASE
    }
}

pub struct IopCpu {
    pub gpr: [u32; 32],
    pub pc: u32,
    pub next_pc: u32,
    pub hi: u32,
    pub lo: u32,
    pub cop0: [u32; 32],
    /// The instruction at `pc` is in a branch delay slot.
    pub delay_slot: bool,
    /// IOP cycles skipped by idle-loop detection in `run` (diagnostics).
    pub idle_cycles: u64,
    /// Diagnostics: instructions executed by `run`, `run` calls.
    pub insns: u64,
    pub runs: u64,
    /// Diagnostics: instructions executed per pc (`None` disables).
    pub hot: Option<Box<std::collections::HashMap<u32, u64>>>,
    /// Set by anything that makes an instruction non-repeatable (store, I/O or scratchpad
    /// access, COP0 write, exception, TTY hook); used by idle-loop detection.
    taint: bool,
    /// Block mode (set by `System`): remember a verified idle loop across `run` calls and
    /// fast-forward it until an IOP-visible input changes (`Bus::iop_epoch`, interrupt line).
    pub lazy_idle: bool,
    /// Verified idle loop: (head pc, cycles per iteration, `Bus::iop_epoch` at verification).
    idle: Option<(u32, u32, u64)>,
}

/// Register state captured at the start of a candidate idle loop.
struct IdleSnap {
    pc: u32,
    next_pc: u32,
    gpr: [u32; 32],
    hi: u32,
    lo: u32,
    status: u32,
    cause: u32,
    insns: u32,
    done: u32,
}

impl Default for IopCpu {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn sext16(v: u32) -> u32 {
    v as u16 as i16 as i32 as u32
}

impl IopCpu {
    pub fn new() -> Self {
        let mut cop0 = [0u32; 32];
        cop0[12] = STATUS_BEV;
        cop0[15] = IOP_PRID;
        Self { gpr: [0; 32], pc: 0xBFC0_0000, next_pc: 0xBFC0_0004, hi: 0, lo: 0, cop0, delay_slot: false, idle_cycles: 0, insns: 0, runs: 0, hot: None, taint: false, lazy_idle: false, idle: None }
    }

    /// Execute one instruction (or take an interrupt/exception) and return the IOP cycles
    /// consumed (>= 1). Memory goes through `bus.iop_read*/iop_write*`; the external
    /// interrupt line is `bus.iop.intc.pending()`.
    pub fn step(&mut self, bus: &mut Bus) -> u32 {
        self.step_core(bus)
    }

    /// Run for at least `min_cycles` IOP cycles (stopping at the first instruction boundary
    /// at or after that amount) and return the IOP cycles actually consumed.
    ///
    /// Idle loops (a short loop that returns to the same pc with identical registers and
    /// performed no stores / I/O / COP0 writes) are fast-forwarded in whole iterations for the
    /// rest of this call. Nothing outside the CPU can change during the call, so the result
    /// is identical to executing every iteration.
    pub fn run(&mut self, bus: &mut Bus, min_cycles: u32) -> u32 {
        let mut done: u32 = 0;
        let mut snap = IdleSnap {
            pc: 0,
            next_pc: 0,
            gpr: [0; 32],
            hi: 0,
            lo: 0,
            status: 0,
            cause: 0,
            insns: 0,
            done: 0,
        };
        let mut have = false;
        let mut cool = 0u32;
        self.runs += 1;
        if self.idle_period(bus).is_some() {
            return self.advance_idle(min_cycles);
        }
        self.idle = None;
        while done < min_cycles {
            let pc_before = self.pc;
            let was_delay = self.delay_slot;
            done += self.step_core(bus);
            self.insns += 1;
            if let Some(h) = &mut self.hot {
                *h.entry(pc_before).or_insert(0) += 1;
            }
            let pc = self.pc;
            if have {
                if pc == snap.pc && !self.delay_slot {
                    have = false;
                    if !self.taint
                        && self.next_pc == snap.next_pc
                        && self.hi == snap.hi
                        && self.lo == snap.lo
                        && self.cop0[12] == snap.status
                        && self.cop0[13] == snap.cause
                        && self.gpr == snap.gpr
                    {
                        let c = done - snap.done;
                        if self.lazy_idle && c > 0 && !bus.iop.intc.pending() {
                            // Remember the loop; finish this call on an iteration boundary
                            // (up to one iteration past `min_cycles`).
                            self.idle = Some((snap.pc, c, bus.iop_epoch));
                            if done < min_cycles {
                                done += self.advance_idle(min_cycles - done);
                            }
                            return done;
                        }
                        let k = (min_cycles - done) / c.max(1);
                        if k > 0 {
                            let skip = k * c;
                            done += skip;
                            self.idle_cycles += skip as u64;
                        }
                    } else {
                        cool = 7;
                    }
                } else {
                    snap.insns += 1;
                    if snap.insns >= IDLE_MAX_INSNS {
                        have = false;
                        cool = 7;
                    }
                }
            } else if was_delay && pc <= pc_before && !self.delay_slot {
                if cool > 0 {
                    cool -= 1;
                } else {
                    snap.pc = pc;
                    snap.next_pc = self.next_pc;
                    snap.gpr = self.gpr;
                    snap.hi = self.hi;
                    snap.lo = self.lo;
                    snap.status = self.cop0[12];
                    snap.cause = self.cop0[13];
                    snap.insns = 0;
                    snap.done = done;
                    self.taint = false;
                    have = true;
                }
            }
        }
        done
    }

    /// Cycles per iteration of the remembered idle loop if the IOP is parked at its head
    /// and nothing it can observe has changed since it was verified (lazy mode only).
    #[inline]
    pub fn idle_period(&self, bus: &Bus) -> Option<u32> {
        match self.idle {
            Some((pc, c, epoch))
                if self.lazy_idle
                    && pc == self.pc
                    && !self.delay_slot
                    && epoch == bus.iop_epoch
                    && !bus.iop.intc.pending() =>
            {
                Some(c)
            }
            _ => None,
        }
    }

    /// Fast-forward the remembered idle loop by whole iterations covering at least
    /// `cycles` (the caller has checked `idle_period` at the time the span started).
    /// Returns the IOP cycles consumed (0 when no loop is remembered).
    #[inline]
    pub fn advance_idle(&mut self, cycles: u32) -> u32 {
        match self.idle {
            Some((_, c, _)) => {
                let d = cycles.div_ceil(c) * c;
                self.idle_cycles += d as u64;
                d
            }
            None => 0,
        }
    }

    /// Register/pc dump for diagnostics.
    pub fn dump(&self) -> String {
        const N: [&str; 32] = [
            "zr", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "s0",
            "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra",
        ];
        let mut s = format!("IOP pc={:08X} next_pc={:08X} hi={:08X} lo={:08X}\n", self.pc, self.next_pc, self.hi, self.lo);
        for i in 0..32 {
            s.push_str(&format!("{}={:08X}", N[i], self.gpr[i]));
            s.push(if i % 4 == 3 { '\n' } else { ' ' });
        }
        s.push_str(&format!(
            "status={:08X} cause={:08X} epc={:08X} badvaddr={:08X}\n",
            self.cop0[12], self.cop0[13], self.cop0[14], self.cop0[8]
        ));
        s
    }

    #[inline]
    fn exception(&mut self, code: u32, cur_pc: u32, in_delay: bool) {
        let st = self.cop0[12];
        self.cop0[12] = (st & !0x3F) | ((st << 2) & 0x3F);
        let mut cause = (self.cop0[13] & !(0x1F << 2) & !CAUSE_BD) | (code << 2);
        if in_delay {
            cause |= CAUSE_BD;
            self.cop0[14] = cur_pc.wrapping_sub(4);
        } else {
            self.cop0[14] = cur_pc;
        }
        self.cop0[13] = cause;
        let vec = if st & STATUS_BEV != 0 { 0xBFC0_0180 } else { 0x8000_0080 };
        self.pc = vec;
        self.next_pc = vec.wrapping_add(4);
        self.delay_slot = false;
        self.taint = true;
    }

    #[inline]
    fn addr_exc(&mut self, code: u32, addr: u32, cur_pc: u32, in_delay: bool) {
        self.cop0[8] = addr;
        self.exception(code, cur_pc, in_delay);
    }

    #[inline(always)]
    fn step_core<M: Mem>(&mut self, m: &mut M) -> u32 {
        // External interrupt line -> Cause.IP2.
        if m.irq_pending() {
            self.cop0[13] |= CAUSE_IP2;
        } else {
            self.cop0[13] &= !CAUSE_IP2;
        }
        if self.cop0[12] & STATUS_IEC != 0 && (self.cop0[12] & self.cop0[13] & 0xFF00) != 0 {
            let (pc, d) = (self.pc, self.delay_slot);
            self.exception(EXC_INT, pc, d);
            return CYC_BASE;
        }

        let cur_pc = self.pc;
        let in_delay = self.delay_slot;
        if cur_pc & 3 != 0 {
            self.addr_exc(EXC_ADEL, cur_pc, cur_pc, in_delay);
            return CYC_BASE;
        }
        let op = match m.fetch_fast(cur_pc) {
            Some(v) => v,
            None => {
                self.taint = true;
                m.read32(cur_pc)
            }
        };
        if op == 0x03E0_0008 {
            self.taint = true;
            self.tty_hook(m, cur_pc);
        }
        self.delay_slot = false;
        self.pc = self.next_pc;
        self.next_pc = self.next_pc.wrapping_add(4);

        let cycles = self.exec(m, op, cur_pc, in_delay);
        self.gpr[0] = 0;
        cycles
    }

    #[inline]
    fn branch(&mut self, taken: bool, cur_pc: u32, op: u32) {
        self.delay_slot = true;
        if taken {
            let off = sext16(op & 0xFFFF) << 2;
            self.next_pc = cur_pc.wrapping_add(4).wrapping_add(off);
        }
    }

    #[inline(always)]
    fn exec<M: Mem>(&mut self, m: &mut M, op: u32, cur_pc: u32, in_delay: bool) -> u32 {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sh = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = sext16(imm);
        let mut cycles = CYC_BASE;

        macro_rules! addr_ex {
            ($code:expr, $a:expr) => {{
                self.addr_exc($code, $a, cur_pc, in_delay);
                return CYC_BASE;
            }};
        }

        match op >> 26 {
            0x00 => match op & 0x3F {
                0x00 => self.gpr[rd] = self.gpr[rt] << sh,
                0x02 => self.gpr[rd] = self.gpr[rt] >> sh,
                0x03 => self.gpr[rd] = ((self.gpr[rt] as i32) >> sh) as u32,
                0x04 => self.gpr[rd] = self.gpr[rt] << (self.gpr[rs] & 31),
                0x06 => self.gpr[rd] = self.gpr[rt] >> (self.gpr[rs] & 31),
                0x07 => self.gpr[rd] = ((self.gpr[rt] as i32) >> (self.gpr[rs] & 31)) as u32,
                0x08 => {
                    self.next_pc = self.gpr[rs];
                    self.delay_slot = true;
                }
                0x09 => {
                    let t = self.gpr[rs];
                    self.gpr[rd] = cur_pc.wrapping_add(8);
                    self.next_pc = t;
                    self.delay_slot = true;
                }
                0x0C => {
                    self.exception(EXC_SYS, cur_pc, in_delay);
                    return CYC_BASE;
                }
                0x0D => {
                    self.exception(EXC_BP, cur_pc, in_delay);
                    return CYC_BASE;
                }
                0x10 => self.gpr[rd] = self.hi,
                0x11 => self.hi = self.gpr[rs],
                0x12 => self.gpr[rd] = self.lo,
                0x13 => self.lo = self.gpr[rs],
                0x18 => {
                    let a = self.gpr[rs] as i32;
                    let r = (a as i64) * (self.gpr[rt] as i32 as i64);
                    self.lo = r as u32;
                    self.hi = (r >> 32) as u32;
                    let mag = if a < 0 { !a } else { a } as u32;
                    cycles = mul_cycles(mag);
                }
                0x19 => {
                    let a = self.gpr[rs];
                    let r = (a as u64) * (self.gpr[rt] as u64);
                    self.lo = r as u32;
                    self.hi = (r >> 32) as u32;
                    cycles = mul_cycles(a);
                }
                0x1A => {
                    let n = self.gpr[rs] as i32;
                    let d = self.gpr[rt] as i32;
                    if d == 0 {
                        self.lo = if n < 0 { 1 } else { 0xFFFF_FFFF };
                        self.hi = n as u32;
                    } else if n == i32::MIN && d == -1 {
                        self.lo = 0x8000_0000;
                        self.hi = 0;
                    } else {
                        self.lo = (n / d) as u32;
                        self.hi = (n % d) as u32;
                    }
                    cycles = CYC_DIV;
                }
                0x1B => {
                    let n = self.gpr[rs];
                    let d = self.gpr[rt];
                    if d == 0 {
                        self.lo = 0xFFFF_FFFF;
                        self.hi = n;
                    } else {
                        self.lo = n / d;
                        self.hi = n % d;
                    }
                    cycles = CYC_DIV;
                }
                0x20 => match (self.gpr[rs] as i32).checked_add(self.gpr[rt] as i32) {
                    Some(v) => self.gpr[rd] = v as u32,
                    None => {
                        self.exception(EXC_OV, cur_pc, in_delay);
                        return CYC_BASE;
                    }
                },
                0x21 => self.gpr[rd] = self.gpr[rs].wrapping_add(self.gpr[rt]),
                0x22 => match (self.gpr[rs] as i32).checked_sub(self.gpr[rt] as i32) {
                    Some(v) => self.gpr[rd] = v as u32,
                    None => {
                        self.exception(EXC_OV, cur_pc, in_delay);
                        return CYC_BASE;
                    }
                },
                0x23 => self.gpr[rd] = self.gpr[rs].wrapping_sub(self.gpr[rt]),
                0x24 => self.gpr[rd] = self.gpr[rs] & self.gpr[rt],
                0x25 => self.gpr[rd] = self.gpr[rs] | self.gpr[rt],
                0x26 => self.gpr[rd] = self.gpr[rs] ^ self.gpr[rt],
                0x27 => self.gpr[rd] = !(self.gpr[rs] | self.gpr[rt]),
                0x2A => self.gpr[rd] = ((self.gpr[rs] as i32) < (self.gpr[rt] as i32)) as u32,
                0x2B => self.gpr[rd] = (self.gpr[rs] < self.gpr[rt]) as u32,
                _ => {
                    self.exception(EXC_RI, cur_pc, in_delay);
                    return CYC_BASE;
                }
            },
            0x01 => {
                let v = self.gpr[rs] as i32;
                let ge = rt & 1 != 0;
                let taken = if ge { v >= 0 } else { v < 0 };
                if rt & 0x1E == 0x10 {
                    self.gpr[31] = cur_pc.wrapping_add(8);
                }
                self.branch(taken, cur_pc, op);
            }
            0x02 => {
                self.next_pc = (cur_pc.wrapping_add(4) & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2);
                self.delay_slot = true;
            }
            0x03 => {
                self.gpr[31] = cur_pc.wrapping_add(8);
                self.next_pc = (cur_pc.wrapping_add(4) & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2);
                self.delay_slot = true;
            }
            0x04 => self.branch(self.gpr[rs] == self.gpr[rt], cur_pc, op),
            0x05 => self.branch(self.gpr[rs] != self.gpr[rt], cur_pc, op),
            0x06 => self.branch((self.gpr[rs] as i32) <= 0, cur_pc, op),
            0x07 => self.branch((self.gpr[rs] as i32) > 0, cur_pc, op),
            0x08 => match (self.gpr[rs] as i32).checked_add(simm as i32) {
                Some(v) => self.gpr[rt] = v as u32,
                None => {
                    self.exception(EXC_OV, cur_pc, in_delay);
                    return CYC_BASE;
                }
            },
            0x09 => self.gpr[rt] = self.gpr[rs].wrapping_add(simm),
            0x0A => self.gpr[rt] = ((self.gpr[rs] as i32) < (simm as i32)) as u32,
            0x0B => self.gpr[rt] = (self.gpr[rs] < simm) as u32,
            0x0C => self.gpr[rt] = self.gpr[rs] & imm,
            0x0D => self.gpr[rt] = self.gpr[rs] | imm,
            0x0E => self.gpr[rt] = self.gpr[rs] ^ imm,
            0x0F => self.gpr[rt] = imm << 16,
            0x10 => {
                if op & (1 << 25) != 0 {
                    if op & 0x3F == 0x10 {
                        // RFE
                        self.taint = true;
                        let st = self.cop0[12];
                        self.cop0[12] = (st & !0xF) | ((st >> 2) & 0xF);
                    }
                } else {
                    match rs {
                        0 => self.gpr[rt] = self.cop0[rd],
                        4 => {
                            self.taint = true;
                            let v = self.gpr[rt];
                            match rd {
                                12 => self.cop0[12] = v,
                                13 => self.cop0[13] = (self.cop0[13] & !0x300) | (v & 0x300),
                                15 | 8 | 14 => {}
                                _ => self.cop0[rd] = v,
                            }
                        }
                        _ => {}
                    }
                }
            }
            0x11 | 0x12 | 0x13 | 0x32 | 0x3A => {}
            // Loads
            0x20 | 0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x26 => {
                let a = self.gpr[rs].wrapping_add(simm);
                self.taint |= !m.plain(a);
                let iso = self.cop0[12] & STATUS_ISC != 0;
                let v = match op >> 26 {
                    0x20 => {
                        if iso { 0 } else { m.read8(a) as i8 as i32 as u32 }
                    }
                    0x24 => {
                        if iso { 0 } else { m.read8(a) as u32 }
                    }
                    0x21 | 0x25 => {
                        if a & 1 != 0 {
                            addr_ex!(EXC_ADEL, a);
                        }
                        if iso {
                            0
                        } else if op >> 26 == 0x21 {
                            m.read16(a) as i16 as i32 as u32
                        } else {
                            m.read16(a) as u32
                        }
                    }
                    0x23 => {
                        if a & 3 != 0 {
                            addr_ex!(EXC_ADEL, a);
                        }
                        if iso { 0 } else { m.read32(a) }
                    }
                    0x22 => {
                        let w = if iso { 0 } else { m.read32(a & !3) };
                        let s = (a & 3) * 8;
                        (self.gpr[rt] & (0x00FF_FFFFu32 >> s)) | (w << (24 - s))
                    }
                    _ => {
                        let w = if iso { 0 } else { m.read32(a & !3) };
                        let s = (a & 3) * 8;
                        (self.gpr[rt] & (0xFFFF_FF00u32 << (24 - s))) | (w >> s)
                    }
                };
                self.gpr[rt] = v;
            }
            // Stores
            0x28 | 0x29 | 0x2A | 0x2B | 0x2E => {
                let a = self.gpr[rs].wrapping_add(simm);
                self.taint = true;
                let iso = self.cop0[12] & STATUS_ISC != 0;
                let v = self.gpr[rt];
                match op >> 26 {
                    0x28 => {
                        if !iso {
                            m.write8(a, v as u8);
                        }
                    }
                    0x29 => {
                        if a & 1 != 0 {
                            addr_ex!(EXC_ADES, a);
                        }
                        if !iso {
                            m.write16(a, v as u16);
                        }
                    }
                    0x2B => {
                        if a & 3 != 0 {
                            addr_ex!(EXC_ADES, a);
                        }
                        if !iso {
                            m.write32(a, v);
                        }
                    }
                    0x2A => {
                        if !iso {
                            let s = (a & 3) * 8;
                            let w = m.read32(a & !3);
                            m.write32(a & !3, (w & (0xFFFF_FF00u32 << s)) | (v >> (24 - s)));
                        }
                    }
                    _ => {
                        if !iso {
                            let s = (a & 3) * 8;
                            let w = m.read32(a & !3);
                            m.write32(a & !3, (w & (0x00FF_FFFFu32 >> (24 - s))) | (v << s));
                        }
                    }
                }
            }
            _ => {
                self.exception(EXC_RI, cur_pc, in_delay);
                return CYC_BASE;
            }
        }
        cycles
    }

    /// Debug hook: detect a call to the `ioman` write import stub and capture its output.
    #[cold]
    fn tty_hook<M: Mem>(&mut self, m: &mut M, pc: u32) {
        let w2 = m.read32(pc.wrapping_add(4));
        if w2 >> 16 != 0x2400 || w2 & 0xFFFF != 4 {
            return;
        }
        if self.gpr[4] != 1 && self.gpr[4] != 2 {
            return;
        }
        // Entries are 8 bytes; the header (20 bytes) precedes the first entry.
        let mut found = None;
        let mut a = pc.wrapping_sub(0x14);
        for _ in 0..256 {
            if m.read32(a) == 0x41E0_0000 {
                found = Some(a);
                break;
            }
            a = a.wrapping_sub(8);
        }
        let Some(h) = found else { return };
        let mut name = [0u8; 8];
        for (i, n) in name.iter_mut().enumerate() {
            *n = m.read8(h.wrapping_add(12 + i as u32));
        }
        let len = name.iter().position(|&b| b == 0).unwrap_or(8);
        let name = &name[..len];
        if name != b"ioman" && name != b"iomanx" {
            return;
        }
        let buf = self.gpr[5];
        let n = self.gpr[6].min(0x10000);
        for i in 0..n {
            let b = m.read8(buf.wrapping_add(i));
            m.tty_push(b);
        }
    }
}

#[inline]
fn mul_cycles(mag: u32) -> u32 {
    if mag < (1 << 11) {
        CYC_MUL_FAST
    } else if mag < (1 << 21) {
        CYC_MUL_MID
    } else {
        CYC_MUL_SLOW
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ram {
        d: Vec<u8>,
        irq: bool,
        tty: Vec<u8>,
        writes: u32,
    }
    impl Ram {
        fn new() -> Self {
            Ram { d: vec![0; 0x10000], irq: false, tty: vec![], writes: 0 }
        }
        fn i(&self, a: u32) -> usize {
            (a & 0xFFFF) as usize
        }
    }
    impl Mem for Ram {
        fn read8(&mut self, a: u32) -> u8 {
            self.d[self.i(a)]
        }
        fn read16(&mut self, a: u32) -> u16 {
            let i = self.i(a);
            u16::from_le_bytes([self.d[i], self.d[i + 1]])
        }
        fn read32(&mut self, a: u32) -> u32 {
            let i = self.i(a);
            u32::from_le_bytes([self.d[i], self.d[i + 1], self.d[i + 2], self.d[i + 3]])
        }
        fn write8(&mut self, a: u32, v: u8) {
            self.writes += 1;
            let i = self.i(a);
            self.d[i] = v;
        }
        fn write16(&mut self, a: u32, v: u16) {
            self.writes += 1;
            let i = self.i(a);
            self.d[i..i + 2].copy_from_slice(&v.to_le_bytes());
        }
        fn write32(&mut self, a: u32, v: u32) {
            self.writes += 1;
            let i = self.i(a);
            self.d[i..i + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn irq_pending(&self) -> bool {
            self.irq
        }
        fn tty_push(&mut self, b: u8) {
            self.tty.push(b);
        }
    }

    fn r(rs: u32, rt: u32, rd: u32, sh: u32, f: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sh << 6) | f
    }
    fn i(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
    }
    const NOP: u32 = 0;

    fn setup(prog: &[u32]) -> (IopCpu, Ram) {
        let mut ram = Ram::new();
        for (k, w) in prog.iter().enumerate() {
            ram.write32(0x1000 + 4 * k as u32, *w);
        }
        ram.writes = 0;
        let mut cpu = IopCpu::new();
        cpu.cop0[12] = 0; // BEV off -> vector 0x80000080
        cpu.pc = 0x1000;
        cpu.next_pc = 0x1004;
        (cpu, ram)
    }
    fn run(cpu: &mut IopCpu, ram: &mut Ram, n: usize) {
        for _ in 0..n {
            cpu.step_core(ram);
        }
    }

    // ---- `run` tests with a real Bus ----

    fn bus_setup(prog: &[u32]) -> (IopCpu, Bus) {
        let mut bus = Bus::new();
        for (k, w) in prog.iter().enumerate() {
            bus.iop_write32(0x1000 + 4 * k as u32, *w);
        }
        let mut cpu = IopCpu::new();
        cpu.cop0[12] = 0;
        cpu.pc = 0x1000;
        cpu.next_pc = 0x1004;
        (cpu, bus)
    }

    /// Reference: step until at least `n` cycles were consumed.
    fn step_n(cpu: &mut IopCpu, bus: &mut Bus, n: u32) -> u32 {
        let mut done = 0;
        while done < n {
            done += cpu.step(bus);
        }
        done
    }

    fn assert_same(a: &IopCpu, b: &IopCpu, ba: &mut Bus, bb: &mut Bus) {
        assert_eq!(a.gpr, b.gpr);
        assert_eq!((a.pc, a.next_pc, a.hi, a.lo, a.delay_slot), (b.pc, b.next_pc, b.hi, b.lo, b.delay_slot));
        assert_eq!(a.cop0, b.cop0);
        assert_eq!(ba.iop.ram[..0x10000], bb.iop.ram[..0x10000]);
    }

    fn mixed_prog() -> Vec<u32> {
        vec![
            i(9, 0, 8, 1),            // addiu t0,zero,1
            i(9, 0, 16, 0x2000),      // addiu s0,zero,0x2000
            r(8, 9, 9, 0, 0x21),      // loop: addu t1,t0,t1
            i(0x2B, 16, 9, 0),        // sw t1,0(s0)
            i(0x23, 16, 10, 0),       // lw t2,0(s0)
            r(10, 8, 0, 0, 0x18),     // mult t2,t0
            r(0, 0, 11, 0, 0x12),     // mflo t3
            i(9, 8, 8, 3),            // addiu t0,t0,3
            r(11, 8, 0, 0, 0x1A),     // div t3,t0
            r(0, 0, 12, 0, 0x10),     // mfhi t4
            i(0x0B, 12, 13, 2),       // sltiu t5,t4,2
            i(4, 13, 0, 2),           // beq t5,zero,+2
            i(9, 14, 14, 1),          // addiu t6,t6,1 (delay)
            i(9, 16, 16, 4),          // addiu s0,s0,4
            i(2, 0, 0, 0) | (0x1008 >> 2), // j loop
            NOP,
        ]
    }

    #[test]
    fn run_equals_step() {
        for n in [1u32, 2, 7, 50, 333, 5000] {
            let (mut a, mut ba) = bus_setup(&mixed_prog());
            let (mut b, mut bb) = bus_setup(&mixed_prog());
            // several consecutive calls
            for _ in 0..3 {
                let ca = a.run(&mut ba, n);
                let cb = step_n(&mut b, &mut bb, n);
                assert_eq!(ca, cb, "cycles n={n}");
                assert_same(&a, &b, &mut ba, &mut bb);
            }
        }
    }

    fn idle_prog() -> Vec<u32> {
        vec![
            i(0x23, 0, 8, 0x3000), // loop: lw t0,0x3000(zero)
            i(4, 8, 0, 0xFFFE),    // beq t0,zero,loop (-2)
            NOP,
        ]
    }

    #[test]
    fn idle_loop_skipped_exactly() {
        for n in [1u32, 2, 3, 100, 1000, 1001, 1002, 100_003] {
            let (mut a, mut ba) = bus_setup(&idle_prog());
            let (mut b, mut bb) = bus_setup(&idle_prog());
            let ca = a.run(&mut ba, n);
            let cb = step_n(&mut b, &mut bb, n);
            assert_eq!(ca, cb, "n={n}");
            assert_same(&a, &b, &mut ba, &mut bb);
            if n >= 1000 {
                assert!(a.idle_cycles > 0, "n={n} not skipped");
            }
        }
        // memory changes between calls are seen by the next call
        let (mut a, mut ba) = bus_setup(&idle_prog());
        a.run(&mut ba, 1000);
        ba.iop_write32(0x3000, 5);
        a.run(&mut ba, 1000);
        assert_eq!(a.gpr[8], 5);
        assert!(a.pc >= 0x1008);
    }

    #[test]
    fn idle_loop_not_skipped_with_store_or_io() {
        let progs: [Vec<u32>; 2] = [
            vec![
                i(0x2B, 0, 0, 0x3004), // loop: sw zero,0x3004(zero)
                i(4, 0, 0, 0xFFFE),    // beq zero,zero,loop
                NOP,
            ],
            vec![
                i(0x0F, 0, 9, 0x1F80),  // lui t1,0x1f80
                i(0x23, 9, 8, 0x1074),  // loop: lw t0,0x1074(t1) (I_MASK)
                i(4, 0, 0, 0xFFFE),     // beq zero,zero,loop
                NOP,
            ],
        ];
        for p in &progs {
            let (mut a, mut ba) = bus_setup(p);
            let (mut b, mut bb) = bus_setup(p);
            let ca = a.run(&mut ba, 1000);
            let cb = step_n(&mut b, &mut bb, 1000);
            assert_eq!(ca, cb);
            assert_eq!(a.idle_cycles, 0);
            assert_same(&a, &b, &mut ba, &mut bb);
        }
    }

    #[test]
    fn interrupt_taken_at_start_of_next_run() {
        let (mut c, mut bus) = bus_setup(&idle_prog());
        c.cop0[12] = 0x0401; // IEc, IM2
        c.run(&mut bus, 1000);
        assert!(c.idle_cycles > 0);
        let (pc, d) = (c.pc, c.delay_slot);
        bus.iop.intc.ctrl = 1;
        bus.iop.intc.mask = 1;
        bus.iop.intc.stat = 1;
        let cy = c.run(&mut bus, 1);
        assert_eq!(cy, 1);
        assert_eq!(c.pc, 0x8000_0080);
        assert_eq!(c.cop0[14], if d { pc - 4 } else { pc });
        assert_eq!((c.cop0[13] >> 2) & 31, EXC_INT);
    }

    /// Bus wrapper without the fast fetch (the pre-optimisation path).
    struct SlowBus<'a>(&'a mut Bus);
    impl Mem for SlowBus<'_> {
        fn read8(&mut self, a: u32) -> u8 {
            self.0.iop_read8(a)
        }
        fn read16(&mut self, a: u32) -> u16 {
            self.0.iop_read16(a)
        }
        fn read32(&mut self, a: u32) -> u32 {
            self.0.iop_read32(a)
        }
        fn write8(&mut self, a: u32, v: u8) {
            self.0.iop_write8(a, v)
        }
        fn write16(&mut self, a: u32, v: u16) {
            self.0.iop_write16(a, v)
        }
        fn write32(&mut self, a: u32, v: u32) {
            self.0.iop_write32(a, v)
        }
        fn irq_pending(&self) -> bool {
            self.0.iop.intc.pending()
        }
        fn tty_push(&mut self, b: u8) {
            self.0.iop.tty.push(b)
        }
    }

    #[test]
    #[ignore]
    fn bench_alu_loop() {
        use std::time::Instant;
        let prog = [
            r(8, 9, 9, 0, 0x21),
            r(9, 8, 10, 0, 0x26),
            r(0, 10, 11, 3, 0x00),
            i(9, 8, 8, 1),
            r(11, 9, 12, 0, 0x25),
            r(0, 12, 13, 2, 0x02),
            i(2, 0, 0, 0) | (0x1000 >> 2),
            NOP,
        ];
        const N: u32 = 100_000_000;
        let (mut c, mut bus) = bus_setup(&prog);
        let t = Instant::now();
        let mut done = 0u32;
        {
            let mut m = SlowBus(&mut bus);
            while done < N {
                done += c.step_core(&mut m);
            }
        }
        let e = t.elapsed();
        println!("old (step, read32 fetch): {:.2} ns/insn", e.as_nanos() as f64 / done as f64);
        let (mut c, mut bus) = bus_setup(&prog);
        let t = Instant::now();
        let mut done = 0u32;
        while done < N {
            done += c.step(&mut bus);
        }
        let e = t.elapsed();
        println!("step (fast fetch):        {:.2} ns/insn", e.as_nanos() as f64 / done as f64);
        let (mut c, mut bus) = bus_setup(&prog);
        let t = Instant::now();
        let done = c.run(&mut bus, N);
        let e = t.elapsed();
        println!("run:                      {:.2} ns/insn", e.as_nanos() as f64 / done as f64);
        // idle loop
        let (mut c, mut bus) = bus_setup(&idle_prog());
        let t = Instant::now();
        let done = c.run(&mut bus, N);
        let e = t.elapsed();
        println!("run idle loop:            {:.3} ns/insn (skipped {})", e.as_nanos() as f64 / done as f64, c.idle_cycles);
    }

    #[test]
    fn prid_and_reset() {
        let c = IopCpu::new();
        assert_eq!(c.cop0[15], 0x1F);
        assert_eq!(c.pc, 0xBFC0_0000);
        assert_eq!(c.cop0[12], 0x0040_0000);
        let (mut c, mut ram) = setup(&[r(0, 2, 0, 0, 0) | (0x10 << 26) | (15 << 11)]);
        // mfc0 v0, PRId
        ram.write32(0x1000, (0x10 << 26) | (2 << 16) | (15 << 11));
        run(&mut c, &mut ram, 1);
        assert_eq!(c.gpr[2], 0x1F);
    }

    #[test]
    fn arithmetic_and_overflow() {
        let (mut c, mut ram) = setup(&[
            i(0x0F, 0, 1, 0x7FFF),         // lui at,0x7fff
            i(0x0D, 1, 1, 0xFFFF),         // ori at,at,0xffff -> 0x7fffffff
            i(0x09, 0, 2, 1),              // addiu v0,zero,1
            r(1, 2, 3, 0, 0x21),           // addu v1,at,v0 -> wraps
            r(1, 2, 4, 0, 0x20),           // add a0,at,v0 -> overflow
        ]);
        c.gpr[4] = 0x1234;
        run(&mut c, &mut ram, 5);
        assert_eq!(c.gpr[3], 0x8000_0000);
        assert_eq!(c.gpr[4], 0x1234);
        assert_eq!((c.cop0[13] >> 2) & 31, EXC_OV);
        assert_eq!(c.cop0[14], 0x1010);
        assert_eq!(c.pc, 0x8000_0080);
    }

    #[test]
    fn branch_delay_and_link() {
        let (mut c, mut ram) = setup(&[
            i(0x04, 0, 0, 3),    // beq zero,zero,+3 -> 0x1010
            i(0x09, 0, 1, 5),    // delay: addiu at,zero,5
            i(0x09, 0, 2, 9),    // skipped
            NOP,
            i(0x03, 0, 0, 0) | (0x1100 >> 2), // jal 0x1100 (at 0x1010)
            i(0x09, 0, 3, 7),    // delay
        ]);
        run(&mut c, &mut ram, 4);
        assert_eq!(c.gpr[1], 5);
        assert_eq!(c.gpr[2], 0);
        assert_eq!(c.gpr[3], 7);
        assert_eq!(c.gpr[31], 0x1018);
        assert_eq!(c.pc, 0x1100);
    }

    #[test]
    fn bltzal_links_even_if_not_taken() {
        let (mut c, mut ram) = setup(&[i(0x01, 1, 0x10, 4), NOP, NOP]);
        c.gpr[1] = 5;
        run(&mut c, &mut ram, 2);
        assert_eq!(c.gpr[31], 0x1008);
        assert_eq!(c.pc, 0x1008);
    }

    #[test]
    fn loads_stores() {
        let (mut c, mut ram) = setup(&[
            i(0x2B, 1, 2, 0),   // sw v0,0(at)
            i(0x23, 1, 1, 0),   // lw at,0(at) (same reg as base)
            i(0x20, 3, 4, 0),   // lb a0,0(v1)
            i(0x24, 3, 5, 0),   // lbu a1,0(v1)
            i(0x21, 3, 6, 0),   // lh a2,0(v1)
            i(0x25, 3, 7, 0),   // lhu a3,0(v1)
        ]);
        c.gpr[1] = 0x2000;
        c.gpr[2] = 0xDEAD_BEEF;
        c.gpr[3] = 0x2000;
        run(&mut c, &mut ram, 6);
        assert_eq!(c.gpr[1], 0xDEAD_BEEF);
        assert_eq!(c.gpr[4], 0xFFFF_FFEF);
        assert_eq!(c.gpr[5], 0xEF);
        assert_eq!(c.gpr[6], 0xFFFF_BEEF);
        assert_eq!(c.gpr[7], 0xBEEF);
    }

    #[test]
    fn misaligned_load_traps() {
        let (mut c, mut ram) = setup(&[i(0x23, 1, 2, 0)]);
        c.gpr[1] = 0x2002;
        run(&mut c, &mut ram, 1);
        assert_eq!((c.cop0[13] >> 2) & 31, EXC_ADEL);
        assert_eq!(c.cop0[8], 0x2002);
    }

    #[test]
    fn unaligned_lwl_lwr_swl_swr() {
        let (mut c, mut ram) = setup(&[
            i(0x22, 1, 2, 3), // lwl v0,3(at)
            i(0x26, 1, 2, 0), // lwr v0,0(at)  -> unaligned load from 0x2000.. wait: addr 0x2000
        ]);
        ram.write32(0x2000, 0x4433_2211);
        ram.write32(0x2004, 0x8877_6655);
        // unaligned word at 0x2001: bytes 22 33 44 55 -> 0x55443322
        c.gpr[1] = 0x2001;
        let mut prog = vec![i(0x22, 1, 2, 3), i(0x26, 1, 2, 0)];
        for (k, w) in prog.drain(..).enumerate() {
            ram.write32(0x1000 + 4 * k as u32, w);
        }
        c.gpr[2] = 0xFFFF_FFFF;
        run(&mut c, &mut ram, 2);
        assert_eq!(c.gpr[2], 0x5544_3322);

        // swl/swr store of 0xAABBCCDD to 0x2101
        let (mut c, mut ram) = setup(&[i(0x2A, 1, 2, 3), i(0x2E, 1, 2, 0)]);
        c.gpr[1] = 0x2101;
        c.gpr[2] = 0xAABB_CCDD;
        run(&mut c, &mut ram, 2);
        assert_eq!(ram.read8(0x2101), 0xDD);
        assert_eq!(ram.read8(0x2102), 0xCC);
        assert_eq!(ram.read8(0x2103), 0xBB);
        assert_eq!(ram.read8(0x2104), 0xAA);
        assert_eq!(ram.read8(0x2100), 0);
        assert_eq!(ram.read8(0x2105), 0);
    }

    #[test]
    fn mult_div() {
        let (mut c, mut ram) = setup(&[
            r(1, 2, 0, 0, 0x18), // mult
            r(1, 2, 0, 0, 0x19), // multu
            r(1, 2, 0, 0, 0x1A), // div
            r(1, 2, 0, 0, 0x1B), // divu
        ]);
        c.gpr[1] = 0xFFFF_FFFE; // -2
        c.gpr[2] = 3;
        assert_eq!(c.step_core(&mut ram), CYC_MUL_FAST);
        assert_eq!((c.hi, c.lo), (0xFFFF_FFFF, 0xFFFF_FFFA));
        c.step_core(&mut ram);
        assert_eq!((c.hi, c.lo), (2, 0xFFFF_FFFA));
        assert_eq!(c.step_core(&mut ram), CYC_DIV);
        assert_eq!((c.hi, c.lo), (0xFFFF_FFFE, 0));
        c.step_core(&mut ram);
        assert_eq!((c.hi, c.lo), (0xFFFF_FFFE % 3, 0xFFFF_FFFE / 3));

        let (mut c, mut ram) = setup(&[r(1, 2, 0, 0, 0x1A), r(1, 2, 0, 0, 0x1A), r(1, 2, 0, 0, 0x1B)]);
        c.gpr[1] = 0x8000_0000;
        c.gpr[2] = 0xFFFF_FFFF;
        c.step_core(&mut ram);
        assert_eq!((c.hi, c.lo), (0, 0x8000_0000));
        c.gpr[2] = 0;
        c.step_core(&mut ram);
        assert_eq!((c.hi, c.lo), (0x8000_0000, 1));
        c.step_core(&mut ram);
        assert_eq!((c.hi, c.lo), (0x8000_0000, 0xFFFF_FFFF));
    }

    #[test]
    fn syscall_and_rfe() {
        let (mut c, mut ram) = setup(&[i(0x04, 0, 0, 1), r(0, 0, 0, 0, 0x0C)]); // beq; syscall in delay slot
        ram.write32(0x8000_0080, 0x4200_0010); // rfe
        c.cop0[12] = 0b01_0101; // IEc=1 KUc=0, prev=(KUp=1? ) bits: [IEc=1,KUc=0,IEp=1,KUp=0,IEo=1,KUo=0]
        run(&mut c, &mut ram, 2);
        assert_eq!((c.cop0[13] >> 2) & 31, EXC_SYS);
        assert_ne!(c.cop0[13] & CAUSE_BD, 0);
        assert_eq!(c.cop0[14], 0x1000);
        assert_eq!(c.cop0[12] & 0x3F, 0b010100);
        assert_eq!(c.pc, 0x8000_0080);
        run(&mut c, &mut ram, 1); // rfe
        assert_eq!(c.cop0[12] & 0x3F, 0b010101);
    }

    #[test]
    fn interrupt_entry() {
        let (mut c, mut ram) = setup(&[NOP, NOP]);
        c.cop0[12] = 0x0401; // IEc, IM2
        run(&mut c, &mut ram, 1);
        assert_eq!(c.pc, 0x1004);
        ram.irq = true;
        run(&mut c, &mut ram, 1);
        assert_eq!(c.pc, 0x8000_0080);
        assert_eq!(c.cop0[14], 0x1004);
        assert_eq!((c.cop0[13] >> 2) & 31, EXC_INT);
        assert_eq!(c.cop0[12] & 0x3F, 0b000100);
        assert_ne!(c.cop0[13] & CAUSE_IP2, 0);
    }

    #[test]
    fn interrupt_masked() {
        let (mut c, mut ram) = setup(&[NOP]);
        ram.irq = true;
        c.cop0[12] = 0x0001; // IM2 clear
        run(&mut c, &mut ram, 1);
        assert_eq!(c.pc, 0x1004);
    }

    #[test]
    fn isolate_cache_ignores_writes() {
        let (mut c, mut ram) = setup(&[i(0x2B, 1, 2, 0), i(0x23, 1, 3, 0)]);
        c.cop0[12] = STATUS_ISC;
        c.gpr[1] = 0x2000;
        c.gpr[2] = 0x1234_5678;
        c.gpr[3] = 99;
        run(&mut c, &mut ram, 2);
        assert_eq!(ram.writes, 0);
        assert_eq!(c.gpr[3], 0);
    }

    #[test]
    fn mtc0_status_cause() {
        let (mut c, mut ram) = setup(&[(0x10 << 26) | (4 << 21) | (1 << 16) | (12 << 11)]);
        c.gpr[1] = 0x0000_FF01;
        run(&mut c, &mut ram, 1);
        assert_eq!(c.cop0[12], 0xFF01);
    }

    #[test]
    fn tty_hook_captures_ioman_write() {
        let mut ram = Ram::new();
        // header at 0x3000: magic,0,version,"ioman\0\0\0"; entry 0 at 0x3014, entry 4 at 0x3034
        ram.write32(0x3000, 0x41E0_0000);
        for (k, b) in b"ioman".iter().enumerate() {
            ram.write8(0x300C + k as u32, *b);
        }
        for e in 0..8u32 {
            ram.write32(0x3014 + e * 8, 0x03E0_0008);
            ram.write32(0x3018 + e * 8, 0x2400_0000 | e);
        }
        for (k, b) in b"hello".iter().enumerate() {
            ram.write8(0x4000 + k as u32, *b);
        }
        let mut c = IopCpu::new();
        c.pc = 0x3034;
        c.next_pc = 0x3038;
        c.gpr[4] = 1;
        c.gpr[5] = 0x4000;
        c.gpr[6] = 5;
        c.step_core(&mut ram);
        assert_eq!(ram.tty, b"hello");
    }
}

crate::savestate::snap_struct!(IopCpu { gpr, pc, next_pc, hi, lo, cop0, delay_slot, taint, idle } skip { idle_cycles, insns, runs, hot, lazy_idle });
