//! SPU2 sample generation: voices, noise, per-core mixing, reverb, ADMA input, output.
//!
//! # Timing
//! One output sample (48 kHz) every 768 IOP cycles = 6144 EE cycles. Samples are produced in
//! batches by `run_until(bus, t)`, which generates every sample whose slot ends at or before
//! EE cycle `t` (sample `n` covers `[n * 6144, (n + 1) * 6144)`). `System` calls it from the
//! HBlank event (every 18743 EE cycles, i.e. batches of 3-4 samples), so the sample stream
//! depends only on scheduler time and on the register writes the IOP made before each
//! HBlank, the same in every `EeMode` and with the JIT on or off. Register writes between two
//! batches take effect at the start of the next batch; reads (ENVX, ENDX, NAX, VOLX) show the
//! state after the last batch. IRQ-address hits and ADMA completions are delivered at the end
//! of the batch in which they happen (at most ~4 samples = 83 us late).
//!
//! # Mixing (per core, per sample)
//! voices -> (VMIXL/R) dry, (VMIXEL/ER) wet sums; sound data input (ADMA area, x BVOL) and
//! the external input (core 0's output into core 1, x AVOL) are gated by MMIX into the dry
//! and wet paths: bits 11/10 voices dry L/R, 9/8 voices wet L/R, 7/6 input dry L/R, 5/4
//! input wet L/R, 3/2 external dry L/R, 1/0 external wet L/R. out = (dry + reverb(wet) x
//! EVOL) x MVOL. Core 1's output is the console's output.

use super::adpcm::{self, BLOCK_SAMPLES, FLAG_END, FLAG_REPEAT, FLAG_START};
use super::envelope::{Adsr, Phase, Sweep};
use super::gauss;
use super::reverb::Reverb;
use crate::bus::Bus;

pub const EE_CYCLES_PER_SAMPLE: u64 = 6144;
pub const VOICES: usize = 24;
pub const SAMPLE_RATE: u32 = 48_000;
const WORDS_MASK: u32 = (super::SRAM_SIZE / 2) as u32 - 1;

/// Core-relative register offsets used here.
const R_PMON: usize = 0x180;
const R_NON: usize = 0x184;
const R_VMIXL: usize = 0x188;
const R_VMIXEL: usize = 0x18C;
const R_VMIXR: usize = 0x190;
const R_VMIXER: usize = 0x194;
const R_MMIX: usize = 0x198;
const R_ATTR: usize = 0x19A;
const R_IRQA: usize = 0x19C;
const R_KON: usize = 0x1A0;
const R_KOFF: usize = 0x1A4;
const R_ADMAS: usize = 0x1B0;
const R_VADDR: usize = 0x1C0;
const R_ENDX: usize = 0x340;
/// Shared area: 0x760 + core * 0x28.
const S_MVOL: usize = 0x00;
const S_EVOL: usize = 0x04;
const S_AVOL: usize = 0x08;
const S_BVOL: usize = 0x0C;
const S_MVOLX: usize = 0x10;
pub const SPDIF_IRQINFO: usize = 0x7C2;

/// Halfword address of the core's sound data input area (L at +0, R at +0x200; two halves
/// of 0x100 samples each).
pub fn input_base(core: usize) -> u32 {
    0x2000 + core as u32 * 0x400
}

/// IRQ address watch for the current batch.
#[derive(Clone, Default, Debug)]
pub struct IrqWatch {
    /// Watched halfword address per core (u32::MAX: IRQ disabled).
    pub addr: [u32; 2],
    pub hits: u8,
}

impl IrqWatch {
    #[inline]
    pub fn touch(&mut self, a: u32) {
        if a == self.addr[0] {
            self.hits |= 1;
        }
        if a == self.addr[1] {
            self.hits |= 2;
        }
    }
    /// Range `[a, a + n)` (no wrap needed: callers stay inside SRAM).
    #[inline]
    pub fn touch_range(&mut self, a: u32, n: u32) {
        for c in 0..2 {
            if self.addr[c].wrapping_sub(a) < n {
                self.hits |= 1 << c;
            }
        }
    }
}

#[derive(Clone, Default, Debug)]
pub struct Voice {
    /// Next block address (NAX, halfwords).
    pub nax: u32,
    /// Loop address (LSAX) was written after key-on: block start flags do not change it.
    lsa_manual: bool,
    /// Address and flags of the block being played.
    block: u32,
    flags: u8,
    dec: [i16; BLOCK_SAMPLES],
    pos: usize,
    hist: [i32; 2],
    /// Interpolation history, oldest first.
    interp: [i32; 4],
    /// Pitch counter: bits 12+ whole samples, 4..11 interpolation phase.
    counter: u32,
    pub adsr: Adsr,
    pub vol: [Sweep; 2],
    /// Output after the envelope (pitch modulation source for the next voice).
    pub out: i32,
    /// Decoding (keyed on, until the first end after the envelope reached 0).
    pub active: bool,
}

#[derive(Clone, Default, Debug)]
pub struct Noise {
    pub level: u16,
    timer: i32,
}

impl Noise {
    /// One sample; clock from ATTR bits 8-13 (shift bits 10-13, step bits 8-9).
    #[inline]
    fn tick(&mut self, attr: u16) {
        let shift = (attr >> 10) & 0xF;
        let step = ((attr >> 8) & 3) as i32 + 4;
        self.timer -= step;
        let l = self.level;
        let parity = ((l >> 15) ^ (l >> 12) ^ (l >> 11) ^ (l >> 10) ^ 1) & 1;
        if self.timer < 0 {
            self.level = (l << 1) | parity;
            self.timer += 0x20000 >> shift;
            if self.timer < 0 {
                self.timer += 0x20000 >> shift;
            }
        }
    }
}

/// Auto DMA ("ADMA") streaming into the sound data input area.
#[derive(Clone, Default, Debug)]
pub struct Adma {
    /// Data delivered by the DMA channel but not yet copied into the input area.
    queue: Vec<u8>,
    rd: usize,
    /// Play position in the input area (0..0x200; halves 0..0xFF and 0x100..0x1FF).
    pub pos: u32,
    /// Halves free for the next block, and the half the next block goes to.
    free: u8,
    half_w: u32,
    /// ADMAS bit of this core at the last batch.
    pub on: bool,
    /// Blocks copied (diagnostics) and samples played without fresh data.
    pub blocks: u64,
    pub underruns: u64,
}

impl Adma {
    pub fn queued(&self) -> usize {
        self.queue.len() - self.rd
    }
    fn reset(&mut self) {
        self.queue.clear();
        self.rd = 0;
        self.pos = 0;
        self.free = 2;
        self.half_w = 0;
    }
    /// Copy queued blocks (0x200 bytes L + 0x200 bytes R) into free halves. Returns true
    /// when this emptied the queue.
    fn fill(&mut self, core: usize, sram: &mut [u8], irq: &mut IrqWatch) -> bool {
        let had = self.queued() > 0;
        while self.free > 0 && self.queued() > 0 {
            let n = self.queued().min(0x400);
            let blk = &self.queue[self.rd..self.rd + n];
            for (ch, part) in [(0u32, &blk[..n.min(0x200)]), (1, if n > 0x200 { &blk[0x200..] } else { &[][..] })] {
                let dst = input_base(core) + ch * 0x200 + self.half_w * 0x100;
                irq.touch_range(dst, 0x100);
                let d = dst as usize * 2;
                sram[d..d + part.len()].copy_from_slice(part);
            }
            self.rd += n;
            self.free -= 1;
            self.half_w ^= 1;
            self.blocks += 1;
        }
        if self.rd == self.queue.len() {
            self.queue.clear();
            self.rd = 0;
        }
        had && self.queued() == 0
    }
}

#[derive(Clone, Default, Debug)]
pub struct CoreMix {
    pub voices: Vec<Voice>,
    pub endx: u32,
    kon: u32,
    koff: u32,
    pub noise: Noise,
    pub mvol: [Sweep; 2],
    pub reverb: Reverb,
    pub adma: Adma,
    pub out: (i32, i32),
    /// Voices keyed on since power-on (diagnostics).
    pub keyons: u64,
    /// Bit per voice with `Voice::active` set.
    pub active_mask: u32,
}

/// Host-side output ring (interleaved stereo i16), filled only while enabled.
#[derive(Clone, Default, Debug)]
pub struct AudioOut {
    pub enabled: bool,
    pub ring: std::collections::VecDeque<i16>,
    /// Frames dropped because nobody drained the ring.
    pub dropped: u64,
    /// Staging buffer for `take` (exported to JS).
    pub staging: Vec<i16>,
}

/// At most this many stereo frames are kept (1 s).
pub const RING_FRAMES: usize = 48_000;

impl AudioOut {
    /// Move up to `max` frames into `staging`; returns the number of frames.
    pub fn take(&mut self, max: usize) -> usize {
        let n = (self.ring.len() / 2).min(max);
        self.staging.clear();
        self.staging.extend(self.ring.drain(..n * 2));
        n
    }
}

#[derive(Clone, Debug)]
pub struct Mixer {
    pub cores: [CoreMix; 2],
    /// Samples generated since power-on.
    pub samples: u64,
    pub irq: IrqWatch,
    /// SPDIF_IRQINFO: bit 2 + core set when that core's IRQ fired.
    pub irqinfo: u16,
    /// SPU2 interrupts raised (diagnostics).
    pub irq_count: u64,
    /// ADMA queues emptied in this batch (bit per core): DMA completion due.
    adma_done: u8,
    pub audio: AudioOut,
    /// FNV-1a over every output sample (determinism checks).
    pub hash: u64,
}

impl Default for Mixer {
    fn default() -> Self {
        let core = || CoreMix { voices: vec![Voice::default(); VOICES], ..Default::default() };
        let mut m = Self {
            cores: [core(), core()],
            samples: 0,
            irq: IrqWatch { addr: [u32::MAX; 2], hits: 0 },
            irqinfo: 0,
            irq_count: 0,
            adma_done: 0,
            audio: AudioOut::default(),
            hash: 0xCBF2_9CE4_8422_2325,
        };
        for c in &mut m.cores {
            c.adma.reset();
        }
        m
    }
}

#[inline]
fn reg(regs: &[u16], core: usize, rel: usize) -> u16 {
    regs[(core * 0x400 + rel) >> 1]
}
#[inline]
fn sreg(regs: &[u16], core: usize, rel: usize) -> u16 {
    regs[(0x760 + core * 0x28 + rel) >> 1]
}
#[inline]
fn reg32(regs: &[u16], core: usize, rel: usize) -> u32 {
    reg(regs, core, rel) as u32 | ((reg(regs, core, rel + 2) as u32 & 0xFF) << 16)
}
#[inline]
fn addr_reg(regs: &[u16], core: usize, rel: usize) -> u32 {
    (((reg(regs, core, rel) as u32) << 16) | reg(regs, core, rel + 2) as u32) & WORDS_MASK
}
#[inline]
fn sat(v: i32) -> i32 {
    v.clamp(-0x8000, 0x7FFF)
}

impl Voice {
    fn decode_block(&mut self, sram: &[u8], irq: &mut IrqWatch, lsa: &mut u32) {
        let a = self.nax & WORDS_MASK & !7;
        irq.touch_range(a, 8);
        let i = a as usize * 2;
        self.block = a;
        self.flags = adpcm::decode(&sram[i..i + 16], &mut self.hist, &mut self.dec);
        if self.flags & FLAG_START != 0 && !self.lsa_manual {
            *lsa = a;
        }
        self.pos = 0;
    }

    fn key_on(&mut self, ssa: u32, sram: &[u8], irq: &mut IrqWatch, lsa: &mut u32) {
        self.nax = ssa;
        self.lsa_manual = false;
        self.hist = [0; 2];
        self.interp = [0; 4];
        self.counter = 0;
        self.out = 0;
        self.adsr.key_on();
        self.active = true;
        self.decode_block(sram, irq, lsa);
    }

    /// Next decoded sample into the interpolation history. Returns true at a loop end
    /// (ENDX).
    #[inline]
    fn advance(&mut self, sram: &[u8], irq: &mut IrqWatch, lsa: &mut u32) -> bool {
        let s = self.dec[self.pos] as i32;
        self.interp = [self.interp[1], self.interp[2], self.interp[3], s];
        self.pos += 1;
        let mut end = false;
        if self.pos == BLOCK_SAMPLES {
            if self.flags & FLAG_END != 0 {
                end = true;
                self.nax = *lsa;
                if self.flags & FLAG_REPEAT == 0 {
                    self.adsr.stop();
                }
            } else {
                self.nax = (self.block + 8) & WORDS_MASK;
            }
            self.decode_block(sram, irq, lsa);
        }
        end
    }
}

impl Mixer {
    /// Generate one sample of both cores; returns the console output.
    fn sample(&mut self, regs: &mut [u16], sram: &mut [u8]) -> (i16, i16) {
        let g = gauss::table();
        let mut ext = (0, 0);
        for c in 0..2 {
            let core = &mut self.cores[c];
            let irq = &mut self.irq;
            // Key off, then key on (a re-trigger written in one batch starts the voice).
            let (koff, kon) = (std::mem::take(&mut core.koff), std::mem::take(&mut core.kon));
            if koff | kon != 0 {
                for v in 0..VOICES {
                    if koff >> v & 1 != 0 {
                        core.voices[v].adsr.key_off();
                    }
                    if kon >> v & 1 != 0 {
                        let ssa = addr_reg(regs, c, R_VADDR + v * 0xC);
                        let mut lsa = addr_reg(regs, c, R_VADDR + v * 0xC + 4);
                        core.voices[v].key_on(ssa, sram, irq, &mut lsa);
                        core.keyons += 1;
                        core.active_mask |= 1 << v;
                        set_lsa(regs, c, v, lsa);
                        core.endx &= !(1 << v);
                    }
                }
            }
            let attr = reg(regs, c, R_ATTR);
            core.noise.tick(attr);
            let pmon = reg32(regs, c, R_PMON);
            let non = reg32(regs, c, R_NON);
            let (vl, vr, vel, ver) = (reg32(regs, c, R_VMIXL), reg32(regs, c, R_VMIXR), reg32(regs, c, R_VMIXEL), reg32(regs, c, R_VMIXER));
            let (mut dl, mut dr, mut wl, mut wr) = (0i32, 0i32, 0i32, 0i32);
            let mut mask = core.active_mask;
            while mask != 0 {
                let v = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let prev_out = if v > 0 && core.active_mask >> (v - 1) & 1 != 0 { core.voices[v - 1].out } else { 0 };
                let vc = &mut core.voices[v];
                let vb = v * 0x10;
                let mut pitch = (reg(regs, c, vb + 4) as u32).min(0x3FFF);
                if v > 0 && pmon >> v & 1 != 0 {
                    let f = prev_out + 0x8000;
                    pitch = ((pitch as i32 * f) >> 15).clamp(0, 0x3FFF) as u32;
                }
                let s = if non >> v & 1 != 0 {
                    core.noise.level as i16 as i32
                } else {
                    gauss::interpolate(g, &vc.interp, ((vc.counter >> 4) & 0xFF) as usize)
                };
                vc.counter += pitch;
                let va = R_VADDR + v * 0xC;
                let mut lsa = addr_reg(regs, c, va + 4);
                let lsa0 = lsa;
                let mut ended = false;
                while vc.counter >= 0x1000 {
                    vc.counter -= 0x1000;
                    ended |= vc.advance(sram, irq, &mut lsa);
                }
                if lsa != lsa0 {
                    set_lsa(regs, c, v, lsa);
                }
                let env = vc.adsr.tick(reg(regs, c, vb + 6), reg(regs, c, vb + 8));
                if ended {
                    core.endx |= 1 << v;
                    if vc.adsr.level == 0 && vc.adsr.phase != Phase::Attack {
                        // Released and silent: stop decoding after reporting the end.
                        vc.active = false;
                        vc.adsr.phase = Phase::Off;
                        core.active_mask &= !(1 << v);
                    }
                }
                let out = (s * env) >> 15;
                vc.out = out;
                let l = (out * vc.vol[0].tick(reg(regs, c, vb))) >> 15;
                let r = (out * vc.vol[1].tick(reg(regs, c, vb + 2))) >> 15;
                let bit = 1u32 << v;
                if vl & bit != 0 {
                    dl += l;
                }
                if vr & bit != 0 {
                    dr += r;
                }
                if vel & bit != 0 {
                    wl += l;
                }
                if ver & bit != 0 {
                    wr += r;
                }
            }
            // Sound data input (ADMA streaming area).
            let mut inp = (0, 0);
            if core.adma.on {
                let a = &mut core.adma;
                let base = input_base(c);
                let (la, ra) = (base + a.pos, base + 0x200 + a.pos);
                irq.touch(la);
                irq.touch(ra);
                let rd = |x: u32| i16::from_le_bytes([sram[x as usize * 2], sram[x as usize * 2 + 1]]) as i32;
                inp = (rd(la), rd(ra));
                a.pos = (a.pos + 1) & 0x1FF;
                if a.pos & 0xFF == 0 {
                    a.free = (a.free + 1).min(2);
                    if a.queued() == 0 {
                        a.underruns += 1;
                    }
                    if a.fill(c, sram, irq) {
                        self.adma_done |= 1 << c;
                    }
                }
                inp = ((inp.0 * sreg(regs, c, S_BVOL) as i16 as i32) >> 15, (inp.1 * sreg(regs, c, S_BVOL + 2) as i16 as i32) >> 15);
            }
            let ext_in = ((ext.0 * sreg(regs, c, S_AVOL) as i16 as i32) >> 15, (ext.1 * sreg(regs, c, S_AVOL + 2) as i16 as i32) >> 15);
            let mmix = reg(regs, c, R_MMIX) & if c == 0 { 0xFF0 } else { 0xFFF };
            let gate = |bit: u32, v: i32| if mmix >> bit & 1 != 0 { v } else { 0 };
            let dry_l = gate(11, dl) + gate(7, inp.0) + gate(3, ext_in.0);
            let dry_r = gate(10, dr) + gate(6, inp.1) + gate(2, ext_in.1);
            let wet_l = gate(9, wl) + gate(5, inp.0) + gate(1, ext_in.0);
            let wet_r = gate(8, wr) + gate(4, inp.1) + gate(0, ext_in.1);
            let (mut ol, mut or) = (sat(dry_l), sat(dry_r));
            if attr & 0x80 != 0 {
                let (rl, rr) = core.reverb.tick(regs, c, sram, (sat(wet_l), sat(wet_r)), irq);
                ol += (rl * sreg(regs, c, S_EVOL) as i16 as i32) >> 15;
                or += (rr * sreg(regs, c, S_EVOL + 2) as i16 as i32) >> 15;
            }
            let ml = core.mvol[0].tick(sreg(regs, c, S_MVOL));
            let mr = core.mvol[1].tick(sreg(regs, c, S_MVOL + 2));
            core.out = ((sat(ol) * ml) >> 15, (sat(or) * mr) >> 15);
            ext = core.out;
        }
        (sat(ext.0) as i16, sat(ext.1) as i16)
    }
}

/// Write a loop address changed by a block start flag back into LSAX.
#[inline]
fn set_lsa(regs: &mut [u16], c: usize, v: usize, lsa: u32) {
    let o = (c * 0x400 + R_VADDR + v * 0xC + 4) >> 1;
    regs[o] = (lsa >> 16) as u16;
    regs[o + 1] = lsa as u16;
}

/// Generate every sample due at EE cycle `now` (see the module docs), then deliver IRQs and
/// ADMA DMA completions.
pub fn run_until(bus: &mut Bus, now: u64) {
    let _p = crate::sprof::enter(crate::sprof::SPU2);
    let target = now / EE_CYCLES_PER_SAMPLE;
    if bus.iop.spu2.mix.samples >= target {
        return;
    }
    // A DMA stopped by the IOP (CHCR) while ADMA data was queued: drop the data.
    for c in 0..2 {
        let ch = if c == 0 { crate::iop::dma::CH_SPU2_0 } else { crate::iop::dma::CH_SPU2_1 };
        if !bus.iop.dma.ch[ch].busy && bus.iop.spu2.mix.cores[c].adma.queued() > 0 {
            let a = &mut bus.iop.spu2.mix.cores[c].adma;
            a.queue.clear();
            a.rd = 0;
        }
    }
    let s = &mut bus.iop.spu2;
    let super::Spu2 { regs, sram, mix, .. } = s;
    for c in 0..2 {
        let attr = reg(regs, c, R_ATTR);
        mix.irq.addr[c] = if attr & 0x40 != 0 { addr_reg(regs, c, R_IRQA) } else { u32::MAX };
        let on = reg(regs, c, R_ADMAS) & (1 << c) != 0;
        if on != mix.cores[c].adma.on {
            mix.cores[c].adma.on = on;
            if !on {
                if mix.cores[c].adma.queued() > 0 {
                    mix.adma_done |= 1 << c;
                }
                mix.cores[c].adma.reset();
            }
        }
    }
    let n = target - mix.samples;
    for _ in 0..n {
        let (l, r) = mix.sample(regs, sram);
        mix.samples += 1;
        for b in (l as u16).to_le_bytes().into_iter().chain((r as u16).to_le_bytes()) {
            mix.hash = (mix.hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
        if mix.audio.enabled {
            let ring = &mut mix.audio.ring;
            if ring.len() >= RING_FRAMES * 2 {
                ring.drain(..2);
                mix.audio.dropped += 1;
            }
            ring.push_back(l);
            ring.push_back(r);
        }
    }
    let hits = std::mem::take(&mut mix.irq.hits);
    let done = std::mem::take(&mut mix.adma_done);
    for c in 0..2 {
        if hits >> c & 1 != 0 {
            super::irq(bus, c);
        }
        if done >> c & 1 != 0 {
            crate::iop::dma::spu2_adma_done(bus, c);
        }
    }
}

// ---- register hooks (called from `spu2::read16` / `write16`) --------------------------------

/// Registers whose value comes from the mixer state. `off` is the byte offset in the SPU2
/// register window (0..0x800).
pub fn read_reg(s: &super::Spu2, off: usize) -> Option<u16> {
    let m = &s.mix;
    if (0x760..0x7B0).contains(&off) {
        let (c, r) = ((off - 0x760) / 0x28, (off - 0x760) % 0x28);
        return match r {
            S_MVOLX => Some(m.cores[c].mvol[0].level as u16),
            x if x == S_MVOLX + 2 => Some(m.cores[c].mvol[1].level as u16),
            _ => None,
        };
    }
    if off == SPDIF_IRQINFO {
        return Some(m.irqinfo);
    }
    if off >= 0x760 {
        return None;
    }
    let (c, rel) = (off >> 10, off & 0x3FF);
    let core = &m.cores[c];
    match rel {
        0..=0x17F => {
            let vc = &core.voices[rel >> 4];
            match rel & 0xF {
                0xA => Some(vc.adsr.level as u16),
                0xC => Some(vc.vol[0].level as u16),
                0xE => Some(vc.vol[1].level as u16),
                _ => None,
            }
        }
        0x1C0..=0x2DF => {
            let vc = &core.voices[(rel - 0x1C0) / 0xC];
            match (rel - 0x1C0) % 0xC {
                8 => Some((vc.nax >> 16) as u16),
                0xA => Some(vc.nax as u16),
                _ => None,
            }
        }
        R_ENDX => Some(core.endx as u16),
        0x342 => Some((core.endx >> 16) as u16),
        _ => None,
    }
}

/// Side effects of a register write (the value is already stored in `regs`).
pub fn write_reg(s: &mut super::Spu2, off: usize, val: u16) {
    if (0x760..0x7B0).contains(&off) {
        let (c, r) = ((off - 0x760) / 0x28, (off - 0x760) % 0x28);
        if r == S_MVOL || r == S_MVOL + 2 {
            s.mix.cores[c].mvol[r / 2].write(val);
        }
        return;
    }
    if off >= 0x760 {
        return;
    }
    let (c, rel) = (off >> 10, off & 0x3FF);
    let regs = &s.regs;
    let core = &mut s.mix.cores[c];
    match rel {
        0..=0x17F => {
            let f = rel & 0xF;
            if f < 4 {
                core.voices[rel >> 4].vol[f / 2].write(val);
            }
        }
        0x1C0..=0x2DF => {
            let v = (rel - 0x1C0) / 0xC;
            match (rel - 0x1C0) % 0xC {
                4 | 6 => core.voices[v].lsa_manual = true,
                8 | 0xA => core.voices[v].nax = addr_reg(regs, c, R_VADDR + v * 0xC + 8),
                _ => {}
            }
        }
        R_KON => core.kon |= val as u32,
        0x1A2 => core.kon |= (val as u32 & 0xFF) << 16,
        R_KOFF => core.koff |= val as u32,
        0x1A6 => core.koff |= (val as u32 & 0xFF) << 16,
        R_ENDX => core.endx &= !0xFFFF,
        0x342 => core.endx &= 0xFFFF,
        R_ATTR => {
            if val & 0x40 == 0 {
                s.mix.irqinfo &= !(4 << c);
            }
        }
        _ => {}
    }
}

/// RAM -> SPU2 DMA while the core's ADMA bit is set: queue the data and copy it into the
/// input area as halves become free. Returns true if data is still queued (the DMA
/// completes later, via `dma::spu2_adma_done`).
pub fn adma_push(s: &mut super::Spu2, core: usize, data: &[u8]) -> bool {
    let super::Spu2 { regs, sram, mix, .. } = s;
    for c in 0..2 {
        let attr = reg(regs, c, R_ATTR);
        mix.irq.addr[c] = if attr & 0x40 != 0 { addr_reg(regs, c, R_IRQA) } else { u32::MAX };
    }
    let a = &mut mix.cores[core].adma;
    a.queue.extend_from_slice(data);
    a.fill(core, sram, &mut mix.irq);
    a.queued() > 0
}

crate::savestate::snap_struct!(Mixer { cores, samples, irq, irqinfo, irq_count, adma_done, hash } skip { audio });
crate::savestate::snap_struct!(CoreMix { voices, endx, kon, koff, noise, mvol, reverb, adma, out, keyons, active_mask });
crate::savestate::snap_struct!(Voice { nax, lsa_manual, block, flags, dec, pos, hist, interp, counter, adsr, vol, out, active });
crate::savestate::snap_struct!(Noise { level, timer });
crate::savestate::snap_struct!(Adma { queue, rd, pos, free, half_w, on, blocks, underruns });
