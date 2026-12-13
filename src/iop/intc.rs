//! IOP interrupt controller (I_STAT 0x1F801070, I_MASK 0x1F801074, I_CTRL 0x1F801078).
//!
//! I_STAT: write ANDs (writing 0 bits acknowledges). I_MASK: plain. I_CTRL: global enable;
//! reading returns the current value and clears it (the IOP kernel uses this as an atomic
//! "disable interrupts and return the previous state").

pub const INT_VBLANK_START: u32 = 0;
pub const INT_SBUS: u32 = 1;
pub const INT_CDVD: u32 = 2;
pub const INT_DMA: u32 = 3;
pub const INT_TIMER0: u32 = 4;
pub const INT_TIMER1: u32 = 5;
pub const INT_TIMER2: u32 = 6;
pub const INT_SIO0: u32 = 7;
pub const INT_SIO1: u32 = 8;
pub const INT_SPU2: u32 = 9;
pub const INT_PIO: u32 = 10;
pub const INT_VBLANK_END: u32 = 11;
pub const INT_TIMER3: u32 = 14;
pub const INT_TIMER4: u32 = 15;
pub const INT_TIMER5: u32 = 16;
pub const INT_SIO2: u32 = 17;
pub const INT_USB: u32 = 22;
pub const INT_FIREWIRE: u32 = 24;

pub const I_STAT: u32 = 0x1F80_1070;
pub const I_MASK: u32 = 0x1F80_1074;
pub const I_CTRL: u32 = 0x1F80_1078;

#[derive(Default)]
pub struct Intc {
    pub stat: u32,
    pub mask: u32,
    pub ctrl: u32,
}

impl Intc {
    pub fn new() -> Self {
        Self::default()
    }
    /// Assert interrupt line `line`.
    pub fn raise(&mut self, line: u32) {
        if line < 32 {
            self.stat |= 1 << line;
        }
    }
    /// True when the CPU interrupt input (Cause.IP2) should be asserted.
    pub fn pending(&self) -> bool {
        self.ctrl != 0 && self.stat & self.mask != 0
    }
    /// 32-bit register read (physical address). Reading I_CTRL clears it.
    pub fn read(&mut self, addr: u32) -> u32 {
        match addr & !3 {
            I_STAT => self.stat,
            I_MASK => self.mask,
            I_CTRL => std::mem::take(&mut self.ctrl),
            _ => 0,
        }
    }
    pub fn write(&mut self, addr: u32, val: u32) {
        match addr & !3 {
            I_STAT => self.stat &= val,
            I_MASK => self.mask = val,
            I_CTRL => self.ctrl = val,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_ack_mask_ctrl() {
        let mut i = Intc::new();
        i.raise(INT_DMA);
        i.raise(INT_TIMER0);
        assert!(!i.pending());
        i.write(I_MASK, 1 << INT_DMA);
        assert!(!i.pending(), "ctrl = 0");
        i.write(I_CTRL, 1);
        assert!(i.pending());
        assert_eq!(i.read(I_CTRL), 1);
        assert_eq!(i.read(I_CTRL), 0, "read clears ctrl");
        assert!(!i.pending());
        i.write(I_CTRL, 1);
        i.write(I_STAT, !(1 << INT_DMA));
        assert_eq!(i.read(I_STAT), 1 << INT_TIMER0);
        assert!(!i.pending());
    }
}
