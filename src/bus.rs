//! EE memory bus: RAM, scratchpad, BIOS ROM and I/O dispatch.
//!
//! Two kinds of accessors:
//! * `read_phys*` / `write_phys*` take *physical* addresses (`tlb::SPR_PHYS + off` is the
//!   scratchpad); they implement memory and device registers.
//! * `read*` / `write*` take *virtual* addresses and translate them with the current MMU
//!   state (`ee::tlb`). They never raise exceptions (a failed translation reads 0 and drops
//!   writes) and are meant for the HLE kernel, loaders, diagnostics and tests. The CPU uses
//!   `ee::mem`, which goes through the virtual-page tables and reports faults.

use std::collections::HashMap;

use crate::dmac::{self, Dmac};
use crate::ee::tlb::{Fault, Mmu};
use crate::gif::Gif;
use crate::gs::Gs;
use crate::hle::HleState;
use crate::intc::Intc;
use crate::scheduler::Scheduler;
use crate::timers::Timers;
use crate::{sif, vif};

pub const RAM_SIZE: usize = 32 * 1024 * 1024;
pub const SCRATCHPAD_SIZE: usize = 0x4000;
pub const BIOS_SIZE: usize = 4 * 1024 * 1024;
pub const BIOS_BASE: u32 = 0x1FC0_0000;
/// CDVD drive registers (shared with the IOP, which sees them at the same address).
const CDVD_LO: u32 = 0x1F40_2000;
const CDVD_HI: u32 = 0x1F40_2040;

pub struct Bus {
    pub ram: Vec<u8>,
    pub scratchpad: Vec<u8>,
    /// Empty when no BIOS image is loaded (HLE mode).
    pub bios: Vec<u8>,
    pub sched: Scheduler,
    pub intc: Intc,
    pub timers: Timers,
    pub dmac: Dmac,
    pub gif: Gif,
    pub gs: Gs,
    pub hle: HleState,
    pub iop: crate::iop::IopState,
    pub sif: sif::Sif,
    pub vif: [vif::Vif; 2],
    pub vu0: crate::vu::Vu,
    pub vu1: crate::vu::Vu,
    pub ipu: crate::ipu::Ipu,
    /// Bytes written to the EE SIO TX register / HLE stdout.
    pub tty: Vec<u8>,
    /// Digital pad state, active-high, DualShock bit order (bit0 = Select ... bit15 = Square).
    pub pad_buttons: u16,
    /// Backing store for I/O registers no device claims.
    pub io_misc: HashMap<u32, u32>,
    /// RDRAM initialisation interface (MCH_RICM 0x1000F430, MCH_DRD 0x1000F440).
    pub mch_ricm: u32,
    pub mch_drd: u32,
    pub rdram_sdevid: u32,
    /// Diagnostics: accesses to unclaimed I/O addresses -> (reads, writes, last value written).
    pub io_unknown: HashMap<u32, (u32, u32, u32)>,
    /// Pages of EE RAM holding decoded EE code (block cache invalidation).
    pub code: crate::ee::block::CodePages,
    /// Bumped by every EE I/O register write and every scheduler event: anything that may
    /// change state the IOP can observe. The IOP's lazy idle mode is valid only while this
    /// is unchanged (see `IopCpu::run`).
    pub iop_epoch: u64,
    /// EE TLB and virtual-page tables (`ee::tlb`).
    pub mmu: Mmu,
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    /// Side-effect-free read of a word of EE RAM/ROM/scratchpad at a virtual address for
    /// diagnostics (0 elsewhere or when unmapped).
    pub fn peek32(&self, addr: u32) -> u32 {
        let Ok(p) = self.mmu.translate(addr, false) else { return 0 };
        self.mem(p, 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    /// Side-effect-free read of a word of IOP RAM/ROM for diagnostics (0 elsewhere).
    pub fn iop_peek32(&self, addr: u32) -> u32 {
        let p = (addr & 0x1FFF_FFFF) as usize;
        if p < 0x80_0000 {
            let i = p & (self.iop.ram.len() - 1);
            return u32::from_le_bytes([self.iop.ram[i], self.iop.ram[i + 1], self.iop.ram[i + 2], self.iop.ram[i + 3]]);
        }
        if p >= BIOS_BASE as usize {
            let i = p - BIOS_BASE as usize;
            return self.bios.get(i..i + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        }
        0
    }

    pub fn new() -> Self {
        let ram = vec![0; RAM_SIZE];
        let scratchpad = vec![0; SCRATCHPAD_SIZE];
        let mmu = Mmu::new(ram.as_ptr() as usize, scratchpad.as_ptr() as usize);
        Self {
            ram,
            scratchpad,
            bios: Vec::new(),
            sched: Scheduler::new(),
            intc: Intc::new(),
            timers: Timers::new(),
            dmac: Dmac::new(),
            gif: Gif::new(),
            gs: Gs::new(),
            hle: HleState::default(),
            iop: crate::iop::IopState::new(),
            sif: sif::Sif::new(),
            vif: [vif::Vif::new(), vif::Vif::new()],
            vu0: crate::vu::Vu::new(0),
            vu1: crate::vu::Vu::new(1),
            ipu: crate::ipu::Ipu::new(),
            tty: Vec::new(),
            pad_buttons: 0,
            io_misc: HashMap::new(),
            mch_ricm: 0,
            mch_drd: 0,
            rdram_sdevid: 0,
            io_unknown: HashMap::new(),
            code: crate::ee::block::CodePages::new(),
            iop_epoch: 0,
            mmu,
        }
    }

    /// INT0 line of the EE (COP0 Cause.IP2): INTC.
    #[inline]
    pub fn int0(&self) -> bool {
        self.intc.pending()
    }

    /// INT1 line of the EE (COP0 Cause.IP3): DMAC.
    #[inline]
    pub fn int1(&self) -> bool {
        self.dmac.irq_pending()
    }

    /// Forward a pending GS interrupt (CSR & !IMR edge) to INTC line 0.
    /// Call after anything that can change GS state (GIF transfers, priv writes, blanking).
    pub fn sync_gs_irq(&mut self) {
        if self.gs.take_irq() {
            self.intc.raise(crate::intc::INT_GS);
        }
        vif::gs_download_event(self);
    }

    /// Translate a CPU access; on failure the fault is recorded in `mmu.fault` (for the
    /// exception entry) and `None` is returned.
    #[inline(never)]
    pub fn translate_cpu(&mut self, va: u32, write: bool) -> Option<u32> {
        match self.mmu.translate_cached(va, write) {
            Ok(p) => Some(p),
            Err(f) => {
                self.mmu.fault = f;
                None
            }
        }
    }

    /// Record a fault found elsewhere (e.g. by a block lookup).
    pub fn set_fault(&mut self, f: Fault) {
        self.mmu.fault = f;
    }

    /// VU0 code 0x11000000 (4K, mirrored), VU0 data 0x11004000, VU1 code 0x11008000 (16K),
    /// VU1 data 0x1100C000.
    fn vu_mem(&self, p: u32) -> (&[u8], usize) {
        let i = (p as usize) & if p < 0x1100_8000 { 0xFFF } else { 0x3FFF };
        let m = match (p >> 14) & 3 {
            0 => &self.vu0.code,
            1 => &self.vu0.data,
            2 => &self.vu1.code,
            _ => &self.vu1.data,
        };
        (m, i)
    }

    #[inline]
    pub(crate) fn mem(&self, p: u32, len: usize) -> Option<&[u8]> {
        let i = p as usize;
        if i + len <= RAM_SIZE {
            Some(&self.ram[i..i + len])
        } else if p >= 0x7000_0000 {
            let i = (p - 0x7000_0000) as usize;
            self.scratchpad.get(i..i + len)
        } else if p >= BIOS_BASE {
            let i = (p - BIOS_BASE) as usize;
            self.bios.get(i..i + len)
        } else if (0x1100_0000..0x1101_0000).contains(&p) {
            let (m, i) = self.vu_mem(p);
            m.get(i..i + len)
        } else {
            None
        }
    }

    #[inline]
    fn mem_mut(&mut self, p: u32, len: usize) -> Option<&mut [u8]> {
        let i = p as usize;
        if i + len <= RAM_SIZE {
            Some(&mut self.ram[i..i + len])
        } else if p >= 0x7000_0000 {
            let i = (p - 0x7000_0000) as usize;
            self.scratchpad.get_mut(i..i + len)
        } else if (0x1100_0000..0x1101_0000).contains(&p) {
            let i = (p as usize) & if p < 0x1100_8000 { 0xFFF } else { 0x3FFF };
            let m = match (p >> 14) & 3 {
                0 => &mut self.vu0.code,
                1 => &mut self.vu0.data,
                2 => {
                    self.vu1.note_code_write(); // VU1 recompiler: re-validate compiled code
                    &mut self.vu1.code
                }
                _ => &mut self.vu1.data,
            };
            m.get_mut(i..i + len)
        } else {
            None // BIOS is read-only
        }
    }

    // ---- reads (physical) -----------------------------------------------------

    pub fn read_phys8(&mut self, p: u32) -> u8 {
        if let Some(m) = self.mem(p, 1) {
            return m[0];
        }
        if (CDVD_LO..CDVD_HI).contains(&p) {
            // The CDVD registers are visible to the EE as well; OSDSYS reads the disc type
            // (0x1F40200F) and the drive status directly.
            if self.code.probe {
                self.code.probe_dirty = true;
            }
            return crate::iop::cdvd::read8(self, p);
        }
        (self.io_read32(p & !3) >> ((p & 3) * 8)) as u8
    }

    pub fn read_phys16(&mut self, p: u32) -> u16 {
        if let Some(m) = self.mem(p, 2) {
            return u16::from_le_bytes([m[0], m[1]]);
        }
        (self.io_read32(p & !3) >> ((p & 2) * 8)) as u16
    }

    pub fn read_phys32(&mut self, p: u32) -> u32 {
        if let Some(m) = self.mem(p, 4) {
            return u32::from_le_bytes(m.try_into().unwrap());
        }
        self.io_read32(p)
    }

    pub fn read_phys64(&mut self, p: u32) -> u64 {
        if let Some(m) = self.mem(p, 8) {
            return u64::from_le_bytes(m.try_into().unwrap());
        }
        if (0x1200_0000..0x1200_2000).contains(&p) {
            return self.gs.read_priv(p);
        }
        self.io_read32(p) as u64 | (self.io_read32(p + 4) as u64) << 32
    }

    pub fn read_phys128(&mut self, p: u32) -> u128 {
        if let Some(m) = self.mem(p, 16) {
            return u128::from_le_bytes(m.try_into().unwrap());
        }
        if p == 0x1000_5000 {
            return vif::read_fifo(self, 1);
        }
        if p == crate::ipu::IPU_OUT_FIFO {
            if self.code.probe {
                self.code.probe_dirty = true;
            }
            return crate::ipu::read_out_fifo(self);
        }
        self.read_phys64(p) as u128 | (self.read_phys64(p.wrapping_add(8)) as u128) << 64
    }

    // ---- writes (physical) ----------------------------------------------------

    /// Polling-loop probe (`ee::block`): note a store that changes memory or hits a device.
    #[inline(always)]
    fn probe_store(&mut self, p: u32, new: &[u8]) {
        if self.code.probe {
            match self.mem(p, new.len()) {
                Some(m) if m == new => {}
                _ => self.code.probe_dirty = true,
            }
        }
    }

    /// Decoded-code invalidation for a store of `len` bytes at physical address `p`.
    #[inline(always)]
    fn note_ram_write(&mut self, p: u32, len: u32) {
        if (p as usize) < RAM_SIZE {
            self.code.note_write(p);
            if (p & 0xFFF) + len > 0x1000 {
                self.code.note_write(p + len - 1);
            }
        }
    }

    pub fn write_phys8(&mut self, p: u32, val: u8) {
        self.probe_store(p, &val.to_le_bytes());
        self.note_ram_write(p, 1);
        if let Some(m) = self.mem_mut(p, 1) {
            m[0] = val;
            return;
        }
        if (CDVD_LO..CDVD_HI).contains(&p) {
            self.iop_epoch = self.iop_epoch.wrapping_add(1);
            crate::iop::cdvd::write8(self, p, val);
            return;
        }
        // Byte-wide I/O writes are treated as zero-extended register writes.
        self.io_write32(p, val as u32);
    }

    pub fn write_phys16(&mut self, p: u32, val: u16) {
        self.probe_store(p, &val.to_le_bytes());
        self.note_ram_write(p, 2);
        if let Some(m) = self.mem_mut(p, 2) {
            m.copy_from_slice(&val.to_le_bytes());
            return;
        }
        self.io_write32(p, val as u32);
    }

    pub fn write_phys32(&mut self, p: u32, val: u32) {
        self.probe_store(p, &val.to_le_bytes());
        self.note_ram_write(p, 4);
        if let Some(m) = self.mem_mut(p, 4) {
            m.copy_from_slice(&val.to_le_bytes());
            return;
        }
        self.io_write32(p, val);
    }

    pub fn write_phys64(&mut self, p: u32, val: u64) {
        self.probe_store(p, &val.to_le_bytes());
        self.note_ram_write(p, 8);
        if let Some(m) = self.mem_mut(p, 8) {
            m.copy_from_slice(&val.to_le_bytes());
            return;
        }
        if (0x1200_0000..0x1200_2000).contains(&p) {
            self.gs.write_priv(p, val);
            self.sync_gs_irq();
            return;
        }
        self.io_write32(p, val as u32);
    }

    pub fn write_phys128(&mut self, p: u32, val: u128) {
        self.probe_store(p, &val.to_le_bytes());
        self.note_ram_write(p, 16);
        if let Some(m) = self.mem_mut(p, 16) {
            m.copy_from_slice(&val.to_le_bytes());
            return;
        }
        match p {
            0x1000_4000 => vif::write_fifo(self, 0, val),
            0x1000_5000 => vif::write_fifo(self, 1, val),
            crate::ipu::IPU_IN_FIFO => crate::ipu::write_in_fifo(self, val),
            // GIF FIFO
            0x1000_6000 => {
                self.gif.write_fifo(&mut self.gs, val);
                self.sync_gs_irq();
            }
            _ => self.write_phys64(p, val as u64),
        }
    }

    // ---- virtual accessors (no exceptions) --------------------------------------

    #[inline]
    fn tr(&self, va: u32, write: bool) -> Option<u32> {
        self.mmu.translate(va, write).ok()
    }
    pub fn read8(&mut self, addr: u32) -> u8 {
        self.tr(addr, false).map_or(0, |p| self.read_phys8(p))
    }
    pub fn read16(&mut self, addr: u32) -> u16 {
        self.tr(addr, false).map_or(0, |p| self.read_phys16(p))
    }
    pub fn read32(&mut self, addr: u32) -> u32 {
        self.tr(addr, false).map_or(0, |p| self.read_phys32(p))
    }
    pub fn read64(&mut self, addr: u32) -> u64 {
        self.tr(addr, false).map_or(0, |p| self.read_phys64(p))
    }
    pub fn read128(&mut self, addr: u32) -> u128 {
        self.tr(addr, false).map_or(0, |p| self.read_phys128(p))
    }
    pub fn write8(&mut self, addr: u32, val: u8) {
        if let Some(p) = self.tr(addr, true) {
            self.write_phys8(p, val)
        }
    }
    pub fn write16(&mut self, addr: u32, val: u16) {
        if let Some(p) = self.tr(addr, true) {
            self.write_phys16(p, val)
        }
    }
    pub fn write32(&mut self, addr: u32, val: u32) {
        if let Some(p) = self.tr(addr, true) {
            self.write_phys32(p, val)
        }
    }
    pub fn write64(&mut self, addr: u32, val: u64) {
        if let Some(p) = self.tr(addr, true) {
            self.write_phys64(p, val)
        }
    }
    pub fn write128(&mut self, addr: u32, val: u128) {
        if let Some(p) = self.tr(addr, true) {
            self.write_phys128(p, val)
        }
    }

    // ---- I/O dispatch (physical addresses) ----------------------------------

    fn io_read32(&mut self, p: u32) -> u32 {
        if self.code.probe && !crate::ee::mem::io_is_idle_safe(p) {
            self.code.probe_dirty = true;
        }
        match p {
            0x1000_0000..=0x1000_1FFF => self.timers.read(p, self.sched.now()),
            0x1000_2000..=0x1000_203F => crate::ipu::read32(self, p),
            0x1000_3000..=0x1000_37FF => self.gif.read(p),
            0x1000_3800..=0x1000_3BFF => vif::read(self, 0, p),
            0x1000_3C00..=0x1000_3FFF => vif::read(self, 1, p),
            0x1000_F200..=0x1000_F2FF => sif::ee_read(self, p),
            0x1000_8000..=0x1000_EFFF | 0x1000_F520 | 0x1000_F590 => self.dmac.read(p),
            0x1000_F000 | 0x1000_F010 => self.intc.read_at(p, self.sched.now()),
            0x1000_F410 | 0x1000_F430 => 0,
            0x1000_F440 => {
                if (self.mch_ricm >> 6) & 0xF == 0 {
                    match (self.mch_ricm >> 16) & 0xFFF {
                        0x21 => {
                            if self.rdram_sdevid < 2 {
                                self.rdram_sdevid += 1;
                                0x1F
                            } else {
                                0
                            }
                        }
                        0x23 => 0x0D0D,
                        0x24 => 0x0090,
                        0x40 => self.mch_ricm & 0x1F,
                        _ => 0,
                    }
                } else {
                    0
                }
            }
            0x1200_0000..=0x1200_1FFF => {
                let v = self.gs.read_priv(p & !7);
                (v >> ((p & 4) * 8)) as u32
            }
            _ => {
                self.io_unknown.entry(p).or_default().0 += 1;
                self.io_misc.get(&p).copied().unwrap_or(0)
            }
        }
    }

    fn io_write32(&mut self, p: u32, val: u32) {
        self.iop_epoch = self.iop_epoch.wrapping_add(1);
        match p {
            0x1000_0000..=0x1000_1FFF => self.timers.write(p, val, &mut self.sched),
            0x1000_2000..=0x1000_203F => crate::ipu::write32(self, p, val),
            0x1000_3000..=0x1000_37FF => self.gif.write(p, val),
            0x1000_3800..=0x1000_3BFF => vif::write(self, 0, p, val),
            0x1000_3C00..=0x1000_3FFF => vif::write(self, 1, p, val),
            0x1000_F200..=0x1000_F2FF => sif::ee_write(self, p, val),
            0x1000_8000..=0x1000_EFFF | 0x1000_F520 | 0x1000_F590 => {
                if self.ipu.trace && (p == 0x1000_B000 || p == 0x1000_B400) {
                    let b = p;
                    println!(
                        "[ipu] t={} D{} chcr={val:08x} madr={:08x} qwc={:x} tadr={:08x} (block {:08x})",
                        self.sched.now(),
                        if p == 0x1000_B000 { 3 } else { 4 },
                        self.dmac.read(b + 0x10),
                        self.dmac.read(b + 0x20),
                        self.dmac.read(b + 0x30),
                        crate::ee::block::PROF_PC.load(std::sync::atomic::Ordering::Relaxed)
                    );
                }
                self.dmac.write(p, val);
                dmac::service(self);
            }
            0x1000_F000 | 0x1000_F010 => self.intc.write(p, val),
            0x1000_F430 => {
                let sa = (val >> 16) & 0xFFF;
                let sbc = (val >> 6) & 0xF;
                if sa == 0x21 && sbc == 1 && (self.mch_drd >> 7) & 1 == 0 {
                    self.rdram_sdevid = 0;
                }
                self.mch_ricm = val & !0x8000_0000;
            }
            0x1000_F440 => self.mch_drd = val,
            // EE SIO TX FIFO: used by kernels/homebrew for debug output.
            0x1000_F180 => self.tty.push(val as u8),
            0x1200_0000..=0x1200_1FFF => {
                self.gs.write_priv32(p, val);
                self.sync_gs_irq();
            }
            _ => {
                let e = self.io_unknown.entry(p).or_default();
                e.1 += 1;
                e.2 = val;
                self.io_misc.insert(p, val);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_mirrors_and_scratchpad() {
        let mut b = Bus::new();
        b.mmu.install_flat();
        b.write32(0x0010_0000, 0xDEAD_BEEF);
        assert_eq!(b.read32(0x8010_0000), 0xDEAD_BEEF);
        assert_eq!(b.read32(0xA010_0000), 0xDEAD_BEEF);
        assert_eq!(b.read32(0x2010_0000), 0xDEAD_BEEF);
        assert_eq!(b.read8(0x0010_0003), 0xDE);
        b.write64(0x7000_0010, 0x1122_3344_5566_7788);
        assert_eq!(b.read64(0x7000_0010), 0x1122_3344_5566_7788);
        assert_eq!(b.read32(0x0000_0010), 0);
        b.write128(0x100, 1u128 << 100);
        assert_eq!(b.read128(0x100), 1u128 << 100);
    }

    #[test]
    fn tty_output() {
        let mut b = Bus::new();
        b.write8(0x1000_F180, b'A');
        assert_eq!(b.tty, b"A");
    }
}
