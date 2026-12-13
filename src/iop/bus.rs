//! IOP memory map (methods on `Bus`).
//!
//! Addresses are virtual (kuseg/kseg0/kseg1 fold with `& 0x1FFF_FFFF`; the KSEG2 cache control
//! register 0xFFFE0130 is checked before folding).
//!
//! | range (physical)            | device                                            |
//! |-----------------------------|---------------------------------------------------|
//! | 0x00000000-0x007FFFFF       | 2 MiB RAM, mirrored 4x                            |
//! | 0x1D000000-0x1D0000FF       | SIF registers (`sif::iop_read/iop_write`)         |
//! | 0x1E000000-0x1E3FFFFF       | ROM1 (absent: reads 0)                            |
//! | 0x1F402004-0x1F40203F       | CDVD (byte registers)                             |
//! | 0x1F800000-0x1F8003FF       | scratchpad                                        |
//! | 0x1F801000-0x1F80106F       | memory control (storage)                          |
//! | 0x1F801040-0x1F80105F       | SIO0 (`sio2::read/write`)                         |
//! | 0x1F801070-0x1F80107F       | INTC                                              |
//! | 0x1F801080-0x1F8010FF, 0x1F801500-0x1F80157F | DMA                              |
//! | 0x1F801100-0x1F80112F, 0x1F801480-0x1F8014AF | timers                           |
//! | 0x1F801400-0x1F80145F       | SSBUS / ICFG config (storage)                     |
//! | 0x1F801460-0x1F80147F       | DEV9 (absent: reads 0)                            |
//! | 0x1F802000-0x1F8020FF       | EXP2 incl. POST2 0x1F802070 (storage)             |
//! | 0x1F80380C                  | TTY putchar                                       |
//! | 0x1F808200-0x1F80828F       | SIO2                                              |
//! | 0x1F900000-0x1F9007FF       | SPU2 (16-bit)                                     |
//! | 0x1FC00000-0x1FFFFFFF       | BIOS ROM                                          |
//! | 0xFFFE0130 (unfolded)       | cache control (storage)                           |
//!
//! Anything else is stored in `iop.io_misc` and counted in `iop.io_unknown`.

use crate::bus::{Bus, BIOS_BASE};
use crate::iop::{cdvd, dma, sio2, spu2, timers};
use crate::sif;

const RAM_MIRROR_END: u32 = 0x0080_0000;
const RAM_MASK: u32 = (crate::iop::IOP_RAM_SIZE as u32) - 1;
const SCRATCH_BASE: u32 = 0x1F80_0000;
const CACHE_CTRL: u32 = 0xFFFE_0130;

#[inline]
fn size_mask(size: u32) -> u32 {
    match size {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => 0xFFFF_FFFF,
    }
}

impl Bus {
    /// Fast path: direct memory slice for RAM / scratchpad / ROM.
    #[inline]
    fn iop_mem(&self, addr: u32, len: usize) -> Option<&[u8]> {
        if addr >= 0xFFFE_0000 {
            return None;
        }
        let p = addr & 0x1FFF_FFFF;
        if p < RAM_MIRROR_END {
            let i = (p & RAM_MASK) as usize;
            return self.iop.ram.get(i..i + len);
        }
        if p >= BIOS_BASE {
            let i = (p - BIOS_BASE) as usize;
            return self.bios.get(i..i + len);
        }
        if (SCRATCH_BASE..SCRATCH_BASE + 0x400).contains(&p) {
            let i = (p - SCRATCH_BASE) as usize;
            return self.iop.scratch.get(i..i + len);
        }
        None
    }

    #[inline]
    fn iop_mem_mut(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        if addr >= 0xFFFE_0000 {
            return None;
        }
        let p = addr & 0x1FFF_FFFF;
        if p < RAM_MIRROR_END {
            let i = (p & RAM_MASK) as usize;
            return self.iop.ram.get_mut(i..i + len);
        }
        if (SCRATCH_BASE..SCRATCH_BASE + 0x400).contains(&p) {
            let i = (p - SCRATCH_BASE) as usize;
            return self.iop.scratch.get_mut(i..i + len);
        }
        None
    }

    pub fn iop_read8(&mut self, addr: u32) -> u8 {
        if let Some(m) = self.iop_mem(addr, 1) {
            return m[0];
        }
        if addr >= 0xFFFE_0000 {
            return self.iop_cache_ctrl_read(addr, 1) as u8;
        }
        self.iop_io_read(addr & 0x1FFF_FFFF, 1) as u8
    }

    pub fn iop_read16(&mut self, addr: u32) -> u16 {
        if let Some(m) = self.iop_mem(addr, 2) {
            return u16::from_le_bytes([m[0], m[1]]);
        }
        if addr >= 0xFFFE_0000 {
            return self.iop_cache_ctrl_read(addr, 2) as u16;
        }
        self.iop_io_read(addr & 0x1FFF_FFFF, 2) as u16
    }

    pub fn iop_read32(&mut self, addr: u32) -> u32 {
        if let Some(m) = self.iop_mem(addr, 4) {
            return u32::from_le_bytes(m.try_into().unwrap());
        }
        if addr >= 0xFFFE_0000 {
            return self.iop_cache_ctrl_read(addr, 4);
        }
        self.iop_io_read(addr & 0x1FFF_FFFF, 4)
    }

    pub fn iop_write8(&mut self, addr: u32, val: u8) {
        if let Some(m) = self.iop_mem_mut(addr, 1) {
            m[0] = val;
            return;
        }
        self.iop_write_slow(addr, val as u32, 1);
    }

    pub fn iop_write16(&mut self, addr: u32, val: u16) {
        if let Some(m) = self.iop_mem_mut(addr, 2) {
            m.copy_from_slice(&val.to_le_bytes());
            return;
        }
        self.iop_write_slow(addr, val as u32, 2);
    }

    pub fn iop_write32(&mut self, addr: u32, val: u32) {
        if let Some(m) = self.iop_mem_mut(addr, 4) {
            m.copy_from_slice(&val.to_le_bytes());
            return;
        }
        self.iop_write_slow(addr, val, 4);
    }

    fn iop_write_slow(&mut self, addr: u32, val: u32, size: u32) {
        if addr >= 0xFFFE_0000 {
            self.iop_store(addr, val, size, false);
            return;
        }
        let p = addr & 0x1FFF_FFFF;
        if p >= BIOS_BASE {
            return; // ROM is read-only
        }
        self.iop_io_write(p, val, size);
    }

    fn iop_cache_ctrl_read(&mut self, addr: u32, size: u32) -> u32 {
        if addr & !3 != CACHE_CTRL {
            self.iop.io_unknown.entry(addr & !3).or_default().0 += 1;
        }
        self.iop_load(addr, size, false)
    }

    /// Plain storage in `io_misc` (word granular). `count` records the access in `io_unknown`.
    fn iop_load(&mut self, addr: u32, size: u32, count: bool) -> u32 {
        let a = addr & !3;
        if count {
            self.iop.io_unknown.entry(a).or_default().0 += 1;
        }
        let w = self.iop.io_misc.get(&a).copied().unwrap_or(0);
        (w >> ((addr & 3) * 8)) & size_mask(size)
    }

    fn iop_store(&mut self, addr: u32, val: u32, size: u32, count: bool) {
        let a = addr & !3;
        let shift = (addr & 3) * 8;
        let mask = size_mask(size) << shift;
        let old = self.iop.io_misc.get(&a).copied().unwrap_or(0);
        let w = (old & !mask) | ((val << shift) & mask);
        self.iop.io_misc.insert(a, w);
        if count {
            let e = self.iop.io_unknown.entry(a).or_default();
            e.1 += 1;
            e.2 = w;
        }
    }

    /// I/O read of `size` bytes at physical address `p`; result is zero-extended.
    fn iop_io_read(&mut self, p: u32, size: u32) -> u32 {
        let shift = (p & 3) * 8;
        let m = size_mask(size);
        match p {
            0x1F80_1070..=0x1F80_107F => (self.iop.intc.read(p & !3) >> shift) & m,
            0x1F80_1040..=0x1F80_105F => sio2::read(self, p, size) & m,
            _ if dma::claims(p) => (dma::read(self, p & !3) >> shift) & m,
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => {
                (timers::read(self, p & !3) >> shift) & m
            }
            0x1D00_0000..=0x1D00_00FF => (sif::iop_read(self, p & !3) >> shift) & m,
            0x1F40_2004..=0x1F40_203F => cdvd::read8(self, p) as u32,
            0x1F80_8200..=0x1F80_828F => sio2::read(self, p, size) & m,
            0x1F90_0000..=0x1F90_07FF => match size {
                4 => spu2::read16(self, p) as u32 | (spu2::read16(self, p + 2) as u32) << 16,
                2 => spu2::read16(self, p & !1) as u32,
                _ => (spu2::read16(self, p & !1) >> ((p & 1) * 8)) as u32 & 0xFF,
            },
            0x1E00_0000..=0x1E3F_FFFF | 0x1F80_1460..=0x1F80_147F => 0,
            0x1F80_380C..=0x1F80_380F => 0,
            0x1F80_1000..=0x1F80_106F | 0x1F80_1400..=0x1F80_145F | 0x1F80_2000..=0x1F80_20FF => {
                self.iop_load(p, size, false)
            }
            _ => self.iop_load(p, size, true),
        }
    }

    /// I/O write of `size` bytes (`val` is the unshifted, zero-extended value).
    fn iop_io_write(&mut self, p: u32, val: u32, size: u32) {
        let shift = (p & 3) * 8;
        let val = val & size_mask(size);
        match p {
            0x1F80_1070..=0x1F80_107F => {
                let a = p & !3;
                let v = if size == 4 {
                    val
                } else {
                    let mask = size_mask(size) << shift;
                    let old = match a {
                        // I_STAT acknowledges with 0 bits: keep the untouched bits set.
                        crate::iop::intc::I_STAT => 0xFFFF_FFFF,
                        crate::iop::intc::I_MASK => self.iop.intc.mask,
                        _ => self.iop.intc.ctrl,
                    };
                    (old & !mask) | (val << shift)
                };
                self.iop.intc.write(a, v);
            }
            0x1F80_1040..=0x1F80_105F => sio2::write(self, p, val, size),
            _ if dma::claims(p) => dma::write(self, p, val, size),
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => {
                timers::write(self, p & !3, val << shift)
            }
            0x1D00_0000..=0x1D00_00FF => sif::iop_write(self, p & !3, val << shift),
            0x1F40_2004..=0x1F40_203F => cdvd::write8(self, p, val as u8),
            0x1F80_8200..=0x1F80_828F => sio2::write(self, p, val, size),
            0x1F90_0000..=0x1F90_07FF => match size {
                4 => {
                    spu2::write16(self, p, val as u16);
                    spu2::write16(self, p + 2, (val >> 16) as u16);
                }
                _ => spu2::write16(self, p & !1, (val << ((p & 1) * 8)) as u16),
            },
            0x1F80_380C..=0x1F80_380F => self.iop.tty.push(val as u8),
            0x1E00_0000..=0x1E3F_FFFF | 0x1F80_1460..=0x1F80_147F => {}
            0x1F80_1000..=0x1F80_106F | 0x1F80_1400..=0x1F80_145F | 0x1F80_2000..=0x1F80_20FF => {
                self.iop_store(p, val, size, false)
            }
            _ => self.iop_store(p, val, size, true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_mirrors_scratch_rom() {
        let mut b = Bus::new();
        b.iop_write32(0x8000_1000, 0xDEAD_BEEF);
        assert_eq!(b.iop_read32(0xA000_1000), 0xDEAD_BEEF);
        assert_eq!(b.iop_read32(0x0020_1000), 0xDEAD_BEEF, "2 MiB mirror");
        assert_eq!(b.iop_read16(0x0000_1002), 0xDEAD);
        assert_eq!(b.iop_read8(0x0000_1001), 0xBE);
        b.iop_write16(0x1F80_0010, 0x1234);
        assert_eq!(b.iop_read32(0x9F80_0010), 0x1234);
        b.bios = vec![0; crate::bus::BIOS_SIZE];
        b.bios[0..4].copy_from_slice(&0x3C08_0000u32.to_le_bytes());
        assert_eq!(b.iop_read32(0xBFC0_0000), 0x3C08_0000);
        b.iop_write32(0xBFC0_0000, 0);
        assert_eq!(b.iop_read32(0xBFC0_0000), 0x3C08_0000);
        b.iop_write32(0xFFFE_0130, 0x1E988);
        assert_eq!(b.iop_read32(0xFFFE_0130), 0x1E988);
        assert!(b.iop.io_unknown.is_empty());
    }

    #[test]
    fn tty_intc_and_unknown() {
        let mut b = Bus::new();
        b.iop_write8(0xBF80_380C, b'h');
        b.iop_write8(0xBF80_380C, b'i');
        assert_eq!(b.iop.tty, b"hi");
        b.iop.intc.raise(3);
        b.iop.intc.raise(4);
        b.iop_write16(0xBF80_1070, !(1 << 3));
        assert_eq!(b.iop_read32(0xBF80_1070), 1 << 4);
        b.iop_write32(0xBF80_1078, 1);
        assert_eq!(b.iop_read32(0xBF80_1078), 1);
        assert_eq!(b.iop_read32(0xBF80_1078), 0);
        b.iop_write32(0xBF80_1450, 8);
        assert_eq!(b.iop_read32(0xBF80_1450), 8);
        assert!(b.iop.io_unknown.is_empty());
        b.iop_write16(0xBF80_9002, 0x55);
        assert_eq!(b.iop_read32(0xBF80_9000), 0x55_0000);
        assert_eq!(b.iop.io_unknown[&0x1F80_9000], (1, 1, 0x55_0000));
    }
}
