//! SPU2 sound processor (0x1F900000..0x1F9007FF, 16-bit registers). Two cores of 0x400
//! bytes; 2 MiB sound RAM. Sample generation (voices, reverb, ADMA, output) lives in
//! `spu2/mixer.rs` and its helpers; this file holds the register file and transfers.

pub mod adpcm;
pub mod envelope;
pub mod gauss;
pub mod mixer;
pub mod reverb;
#[cfg(test)]
mod tests_audio;

pub use mixer::run_until;

use super::intc::INT_SPU2;
use crate::bus::Bus;

pub const SRAM_SIZE: usize = 2 * 1024 * 1024;
const SRAM_WORDS: u32 = (SRAM_SIZE / 2) as u32;

// Core-relative register offsets.
const R_IRQA_HI: usize = 0x19C;
const R_IRQA_LO: usize = 0x19E;
const R_ATTR: usize = 0x19A;
const R_TSA_HI: usize = 0x1A8;
const R_TSA_LO: usize = 0x1AA;
const R_XFER: usize = 0x1AC;
const R_ADMAS: usize = 0x1B0;
const R_STATX: usize = 0x344;

const ATTR_IRQ_EN: u16 = 1 << 6;
const STATX_IRQ: u16 = 1 << 6;
const STATX_READY: u16 = 1 << 7;

pub struct Spu2 {
    /// All 16-bit registers, indexed by (offset >> 1) over 0x800 bytes.
    pub regs: Vec<u16>,
    pub sram: Vec<u8>,
    /// IRQ flag per core (reported in STATX bit 6).
    pub irq_flag: [bool; 2],
    /// Diagnostics: reads/writes per register (index offset >> 1), and the last value written.
    pub acc: Vec<[u32; 3]>,
    /// Voices, mixer, reverb, ADMA and audio output state.
    pub mix: Box<mixer::Mixer>,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self { regs: vec![0; 0x400], sram: vec![0; SRAM_SIZE], irq_flag: [false; 2], acc: vec![[0; 3]; 0x400], mix: Default::default() }
    }
}

impl Spu2 {
    pub fn new() -> Self {
        Self::default()
    }
    fn reg(&self, core: usize, rel: usize) -> u16 {
        self.regs[(core * 0x400 + rel) >> 1]
    }
    fn reg_mut(&mut self, core: usize, rel: usize) -> &mut u16 {
        &mut self.regs[(core * 0x400 + rel) >> 1]
    }
    /// Transfer start address in 16-bit words.
    pub fn tsa(&self, core: usize) -> u32 {
        (((self.reg(core, R_TSA_HI) as u32) << 16) | self.reg(core, R_TSA_LO) as u32) & (SRAM_WORDS - 1)
    }
    fn set_tsa(&mut self, core: usize, v: u32) {
        *self.reg_mut(core, R_TSA_HI) = (v >> 16) as u16;
        *self.reg_mut(core, R_TSA_LO) = v as u16;
    }
    fn irqa(&self, core: usize) -> u32 {
        (((self.reg(core, R_IRQA_HI) as u32) << 16) | self.reg(core, R_IRQA_LO) as u32) & (SRAM_WORDS - 1)
    }
    /// Write one word at TSA and advance. Returns true when it hit the IRQ address.
    fn write_word(&mut self, core: usize, w: u16) -> bool {
        let t = self.tsa(core);
        self.sram[(t as usize) * 2] = w as u8;
        self.sram[(t as usize) * 2 + 1] = (w >> 8) as u8;
        self.set_tsa(core, (t + 1) & (SRAM_WORDS - 1));
        self.reg(core, R_ATTR) & ATTR_IRQ_EN != 0 && self.irqa(core) == t
    }
}

fn locate(addr: u32) -> Option<(usize, usize)> {
    let off = (addr.wrapping_sub(0x1F90_0000)) as usize;
    if off >= 0x800 {
        return None;
    }
    Some(((off >> 10) & 1, off & 0x3FF))
}

/// IRQ-address hit on `core`. The flag latches until ATTR bit 6 is cleared; while it is set
/// further hits raise no new interrupt.
pub(crate) fn irq(bus: &mut Bus, core: usize) {
    let s = &mut bus.iop.spu2;
    if s.irq_flag[core] {
        return;
    }
    s.irq_flag[core] = true;
    s.mix.irqinfo |= 4 << core;
    s.mix.irq_count += 1;
    bus.iop.intc.raise(INT_SPU2);
}

pub fn read16(bus: &mut Bus, addr: u32) -> u16 {
    let Some((core, rel)) = locate(addr) else { return 0 };
    let s = &mut bus.iop.spu2;
    let off = core * 0x400 + rel;
    s.acc[off >> 1][0] += 1;
    // The shared area (0x760..0x7FF) is plain storage and never collides with these.
    match rel {
        R_STATX => return STATX_READY | if s.irq_flag[core] { STATX_IRQ } else { 0 },
        R_XFER => return 0,
        _ => {}
    }
    if let Some(v) = mixer::read_reg(s, off) {
        return v;
    }
    s.regs[off >> 1]
}

pub fn write16(bus: &mut Bus, addr: u32, val: u16) {
    let Some((core, rel)) = locate(addr) else { return };
    let off = core * 0x400 + rel;
    {
        let a = &mut bus.iop.spu2.acc[off >> 1];
        a[1] += 1;
        a[2] = val as u32;
    }
    match rel {
        R_XFER => {
            let hit = bus.iop.spu2.write_word(core, val);
            if hit {
                irq(bus, core);
            }
        }
        R_ATTR => {
            let s = &mut bus.iop.spu2;
            s.regs[off >> 1] = val;
            if val & ATTR_IRQ_EN == 0 {
                s.irq_flag[core] = false;
            }
            mixer::write_reg(s, off, val);
        }
        R_STATX => {}
        0x340 | 0x342 => mixer::write_reg(&mut bus.iop.spu2, off, val),
        _ => {
            let s = &mut bus.iop.spu2;
            s.regs[off >> 1] = val;
            mixer::write_reg(s, off, val);
        }
    }
}

/// AutoDMA (ADMAS bit 0 for core 0, bit 1 for core 1) is enabled on `core`.
pub fn adma_active(bus: &Bus, core: usize) -> bool {
    bus.iop.spu2.reg(core, R_ADMAS) & (1 << core) != 0
}

/// IOP DMA channel 4 (core 0) / 7 (core 1), RAM -> SPU2. Returns true when the data went
/// into the ADMA queue and the channel completes later (`dma::spu2_adma_done`).
pub fn dma_write(bus: &mut Bus, core: usize, data: &[u8]) -> bool {
    let core = core & 1;
    let s = &mut bus.iop.spu2;
    if s.reg(core, R_ADMAS) & (1 << core) != 0 {
        // ADMA streaming into the sound data input area, paced by playback.
        return mixer::adma_push(s, core, data);
    }
    let mut hit = false;
    for ch in data.chunks(2) {
        let w = ch[0] as u16 | (ch.get(1).copied().unwrap_or(0) as u16) << 8;
        hit |= s.write_word(core, w);
    }
    if hit {
        irq(bus, core);
    }
    false
}

/// IOP DMA channel 4 / 7, SPU2 -> RAM.
pub fn dma_read(bus: &mut Bus, core: usize, len: usize) -> Vec<u8> {
    let core = core & 1;
    let s = &mut bus.iop.spu2;
    let mut out = Vec::with_capacity(len);
    let mut t = s.tsa(core);
    let words = (len as u32).div_ceil(2);
    let hit = s.reg(core, R_ATTR) & ATTR_IRQ_EN != 0 && s.irqa(core).wrapping_sub(t) & (SRAM_WORDS - 1) < words;
    while out.len() < len {
        out.push(s.sram[(t as usize) * 2]);
        if out.len() < len {
            out.push(s.sram[(t as usize) * 2 + 1]);
        }
        t = (t + 1) & (SRAM_WORDS - 1);
    }
    s.set_tsa(core, t);
    if hit {
        irq(bus, core);
    }
    out
}

/// `Event::Spu2(id)` fired.
pub fn on_event(_bus: &mut Bus, _id: u8) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regs_statx_manual_and_dma() {
        let mut bus = Bus::new();
        write16(&mut bus, 0x1F90_0000 + 0x188, 0x1234);
        assert_eq!(read16(&mut bus, 0x1F90_0188), 0x1234);
        write16(&mut bus, 0x1F90_0588, 0x4321);
        assert_eq!(read16(&mut bus, 0x1F90_0588), 0x4321);
        assert_eq!(read16(&mut bus, 0x1F90_0344) & 0x80, 0x80);
        assert_eq!(read16(&mut bus, 0x1F90_0744) & 0x480, 0x80);
        // manual transfer on core 0
        write16(&mut bus, 0x1F90_01A8, 0);
        write16(&mut bus, 0x1F90_01AA, 0x100);
        write16(&mut bus, 0x1F90_01AC, 0xBEEF);
        write16(&mut bus, 0x1F90_01AC, 0xCAFE);
        assert_eq!(&bus.iop.spu2.sram[0x200..0x204], &[0xEF, 0xBE, 0xFE, 0xCA]);
        assert_eq!(read16(&mut bus, 0x1F90_01AA), 0x102);
        // DMA on core 1
        write16(&mut bus, 0x1F90_05AA, 0x10);
        dma_write(&mut bus, 1, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(&bus.iop.spu2.sram[0x20..0x26], &[1, 2, 3, 4, 5, 6]);
        write16(&mut bus, 0x1F90_05AA, 0x10);
        assert_eq!(dma_read(&mut bus, 1, 4), vec![1, 2, 3, 4]);
    }

    #[test]
    fn irq_on_match() {
        let mut bus = Bus::new();
        write16(&mut bus, 0x1F90_019E, 0x11);
        write16(&mut bus, 0x1F90_019A, 0x8040);
        write16(&mut bus, 0x1F90_01AA, 0x10);
        dma_write(&mut bus, 0, &[0; 2]);
        assert_eq!(bus.iop.intc.stat & (1 << INT_SPU2), 0);
        write16(&mut bus, 0x1F90_01AA, 0x10);
        dma_write(&mut bus, 0, &[0; 6]);
        assert_ne!(bus.iop.intc.stat & (1 << INT_SPU2), 0);
    }
}
