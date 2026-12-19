//! EE interrupt controller (INTC_STAT 0x1000F000, INTC_MASK 0x1000F010).

pub const INT_GS: u32 = 0;
pub const INT_SBUS: u32 = 1;
pub const INT_VBLANK_START: u32 = 2;
pub const INT_VBLANK_END: u32 = 3;
pub const INT_VIF0: u32 = 4;
pub const INT_VIF1: u32 = 5;
pub const INT_VU0: u32 = 6;
pub const INT_VU1: u32 = 7;
pub const INT_IPU: u32 = 8;
pub const INT_TIMER0: u32 = 9;
pub const INT_SFIFO: u32 = 13;
pub const INT_VU0WD: u32 = 14;

/// Only 15 interrupt lines exist.
const LINE_MASK: u32 = 0x7FFF;

/// EE cycles between issuing an INTC_STAT load and the register being sampled (bus
/// latency, a guess). A load issued that close before a vblank edge already returns the
/// edge's bit, before the CPU can take the interrupt: polling loops of the form
/// `INTC_STAT = 1 << VBON; while !(INTC_STAT & (1 << VBON)) {}` with the VBON interrupt
/// enabled rely on this (the kernel handler acknowledges the bit when it runs).
pub const STAT_READ_LATENCY: u64 = 32;

#[derive(Default)]
pub struct Intc {
    pub stat: u32,
    pub mask: u32,
    /// Time of the next vblank start / end edge (0 = not known yet), set by `System`.
    pub vblank_at: [u64; 2],
}

impl Intc {
    pub fn new() -> Self {
        Self::default()
    }
    /// Physical address 0x1000F000 (STAT) or 0x1000F010 (MASK).
    pub fn read(&self, addr: u32) -> u32 {
        match addr {
            0x1000_F000 => self.stat,
            0x1000_F010 => self.mask,
            _ => 0,
        }
    }
    /// `read` for a load issued at `now`: STAT also shows a vblank edge that arrives within
    /// `STAT_READ_LATENCY` cycles.
    pub fn read_at(&self, addr: u32, now: u64) -> u32 {
        let mut v = self.read(addr);
        if addr == 0x1000_F000 {
            for (i, &t) in self.vblank_at.iter().enumerate() {
                if now < t && t - now <= STAT_READ_LATENCY {
                    v |= 1 << (INT_VBLANK_START + i as u32);
                }
            }
        }
        v
    }
    /// First cycle from which `read_at` reports an edge early (`None` if none is known):
    /// idle-loop fast-forwards stop there so that they stay exact.
    pub fn peek_from(&self) -> Option<u64> {
        self.vblank_at.iter().filter(|&&t| t != 0).map(|&t| t.saturating_sub(STAT_READ_LATENCY)).min()
    }
    /// STAT: writing 1 clears the bit. MASK: writing 1 toggles the bit.
    pub fn write(&mut self, addr: u32, val: u32) {
        match addr {
            0x1000_F000 => self.stat &= !(val & LINE_MASK),
            0x1000_F010 => self.mask = (self.mask ^ val) & LINE_MASK,
            _ => {}
        }
    }
    /// Assert interrupt line `line` (sets the STAT bit).
    pub fn raise(&mut self, line: u32) {
        if line < 15 {
            self.stat |= 1 << line;
        }
    }
    /// True when INT0 should be asserted to the EE (stat & mask != 0).
    pub fn pending(&self) -> bool {
        self.stat & self.mask != 0
    }
}

#[cfg(test)]
mod tests {
    use crate::bus::Bus;

    #[test]
    fn stat_mask_semantics() {
        let mut b = Bus::new();
        b.intc.raise(2);
        b.intc.raise(9);
        assert_eq!(b.read32(0x1000_F000), (1 << 2) | (1 << 9));
        assert!(!b.int0());
        // MASK write toggles.
        b.write32(0x1000_F010, 1 << 2);
        assert_eq!(b.read32(0x1000_F010), 1 << 2);
        assert!(b.int0());
        b.write32(0x1000_F010, (1 << 2) | (1 << 5));
        assert_eq!(b.read32(0x1000_F010), 1 << 5);
        assert!(!b.int0());
        b.write32(0x1000_F010, 1 << 2);
        assert!(b.int0());
        // STAT write clears only written-1 bits.
        b.write32(0x1000_F000, 1 << 9);
        assert_eq!(b.read32(0x1000_F000), 1 << 2);
        b.write32(0x1000_F000, 1 << 2);
        assert_eq!(b.read32(0x1000_F000), 0);
        assert!(!b.int0());
        // Lines >= 15 are ignored.
        b.intc.raise(15);
        assert_eq!(b.intc.stat, 0);
    }

    #[test]
    fn stat_read_sees_imminent_vblank_edge() {
        let mut i = super::Intc::default();
        i.vblank_at = [1000, 5000];
        assert_eq!(i.read_at(0x1000_F000, 900) & 4, 0);
        assert_eq!(i.read_at(0x1000_F000, 1000 - super::STAT_READ_LATENCY), 4);
        assert_eq!(i.read_at(0x1000_F000, 1000) & 4, 0, "the edge itself is in STAT by then");
        assert_eq!(i.read_at(0x1000_F000, 4990), 8);
        assert_eq!(i.read_at(0x1000_F010, 999), 0);
        assert_eq!(i.peek_from(), Some(1000 - super::STAT_READ_LATENCY));
    }
}
