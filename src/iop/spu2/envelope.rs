//! ADSR envelopes and volume sweeps (same stepping rule as the PS1 SPU).
//!
//! A 7-bit rate = shift (bits 2-6) and step (bits 0-1). Increase steps by 7..4, decrease by
//! -8..-5, scaled by `1 << (11 - shift)` for small shifts; for shifts above 11 the level only
//! changes every `1 << (shift - 11)` samples. Exponential increase is 4x slower above 0x6000,
//! exponential decrease scales the step by level / 0x8000. Levels stay in 0..=0x7FFF.

/// Wait (in samples) and step for one envelope update at `level`.
#[inline]
pub fn step_params(rate: u32, decrease: bool, exp: bool, level: i32) -> (u32, i32) {
    let shift = (rate >> 2) as i32;
    let st = (rate & 3) as i32;
    let mut step = if decrease { -8 + st } else { 7 - st };
    let mut cycles = 1u32 << (shift - 11).max(0);
    step <<= (11 - shift).max(0);
    if exp && !decrease && level > 0x6000 {
        cycles = cycles.saturating_mul(4);
    }
    if exp && decrease {
        step = (step * level) >> 15;
    }
    (cycles, step)
}

/// One envelope unit: counts samples and applies a step when the wait has elapsed.
#[derive(Clone, Copy, Default, Debug)]
pub struct Stepper {
    counter: u32,
}

impl Stepper {
    #[inline]
    pub fn reset(&mut self) {
        self.counter = 0;
    }
    /// Advance one sample; returns the new level.
    #[inline]
    pub fn tick(&mut self, level: i32, rate: u32, decrease: bool, exp: bool) -> i32 {
        // Rate 0x7F: the envelope holds.
        if rate >= 0x7F {
            return level;
        }
        let (cycles, step) = step_params(rate, decrease, exp, level);
        self.counter += 1;
        if self.counter < cycles {
            return level;
        }
        self.counter = 0;
        (level + step).clamp(0, 0x7FFF)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Phase {
    #[default]
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Voice ADSR. ADSR1: bit 15 attack exponential, 14-8 attack rate, 7-4 decay shift (rate =
/// shift * 4, exponential decrease), 3-0 sustain level ((n + 1) * 0x800). ADSR2: bit 15
/// sustain exponential, 14 sustain decrease, 12-6 sustain rate, 5 release exponential, 4-0
/// release shift (rate = shift * 4).
#[derive(Clone, Copy, Default, Debug)]
pub struct Adsr {
    pub phase: Phase,
    pub level: i32,
    st: Stepper,
}

impl Adsr {
    pub fn key_on(&mut self) {
        self.phase = Phase::Attack;
        self.level = 0;
        self.st.reset();
    }
    pub fn key_off(&mut self) {
        if self.phase != Phase::Off {
            self.phase = Phase::Release;
            self.st.reset();
        }
    }
    /// Silence immediately (loop end without repeat).
    pub fn stop(&mut self) {
        self.phase = Phase::Release;
        self.level = 0;
        self.st.reset();
    }
    pub fn sustain_level(adsr1: u16) -> i32 {
        (((adsr1 & 0xF) as i32 + 1) << 11).min(0x7FFF)
    }
    /// One sample. Returns the level (ENVX).
    pub fn tick(&mut self, adsr1: u16, adsr2: u16) -> i32 {
        match self.phase {
            Phase::Off => {}
            Phase::Attack => {
                let rate = ((adsr1 >> 8) & 0x7F) as u32;
                self.level = self.st.tick(self.level, rate, false, adsr1 & 0x8000 != 0);
                if self.level >= 0x7FFF {
                    self.phase = Phase::Decay;
                    self.st.reset();
                }
            }
            Phase::Decay => {
                let rate = (((adsr1 >> 4) & 0xF) as u32) << 2;
                self.level = self.st.tick(self.level, rate, true, true);
                if self.level <= Self::sustain_level(adsr1) {
                    self.phase = Phase::Sustain;
                    self.st.reset();
                }
            }
            Phase::Sustain => {
                let rate = ((adsr2 >> 6) & 0x7F) as u32;
                self.level = self.st.tick(self.level, rate, adsr2 & 0x4000 != 0, adsr2 & 0x8000 != 0);
            }
            Phase::Release => {
                let rate = ((adsr2 & 0x1F) as u32) << 2;
                self.level = self.st.tick(self.level, rate, true, adsr2 & 0x20 != 0);
                if self.level == 0 {
                    self.phase = Phase::Off;
                }
            }
        }
        self.level
    }
}

/// Volume register with optional sweep. Bit 15 = 0: fixed volume, bits 14-0 signed (x2).
/// Bit 15 = 1: sweep; bit 14 exponential, 13 decrease, 12 negative phase, 6-0 rate.
#[derive(Clone, Copy, Default, Debug)]
pub struct Sweep {
    /// Current signed volume (what VOLX reads).
    pub level: i32,
    mag: i32,
    st: Stepper,
}

impl Sweep {
    /// Register written: a fixed volume takes effect at once; a sweep starts from the
    /// current level.
    pub fn write(&mut self, reg: u16) {
        if reg & 0x8000 == 0 {
            self.level = ((reg << 1) as i16) as i32;
            self.mag = self.level.abs().min(0x7FFF);
        }
        self.st.reset();
    }
    #[inline]
    pub fn tick(&mut self, reg: u16) -> i32 {
        if reg & 0x8000 == 0 {
            self.level = ((reg << 1) as i16) as i32;
            self.mag = self.level.abs().min(0x7FFF);
            return self.level;
        }
        self.mag = self.st.tick(self.mag, (reg & 0x7F) as u32, reg & 0x2000 != 0, reg & 0x4000 != 0);
        self.level = if reg & 0x1000 != 0 { -self.mag } else { self.mag };
        self.level
    }
}

crate::savestate::snap_struct!(Stepper { counter });
crate::savestate::snap_struct!(Adsr { phase, level, st });
crate::savestate::snap_struct!(Sweep { level, mag, st });
