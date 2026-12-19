//! GIF registers (0x10003000..0x100037FF) and FIFO front-end. GIF packet decoding lives in
//! `Gs::gif_transfer`.

use crate::gs::Gs;

#[derive(Default)]
pub struct Gif {
    ctrl: u32,
    mode: u32,
}

impl Gif {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn read(&mut self, addr: u32) -> u32 {
        match addr {
            0x1000_3000 => self.ctrl,
            0x1000_3010 => self.mode,
            // FIFO empty, path idle; M3R (bit 0) and IMT (bit 2) mirror GIF_MODE.
            0x1000_3020 => self.mode & 0x5,
            _ => 0,
        }
    }
    pub fn write(&mut self, addr: u32, val: u32) {
        match addr {
            0x1000_3000 => {
                // RST (bit 0) resets the interface; it reads back as 0.
                if val & 1 != 0 {
                    self.mode = 0;
                }
                self.ctrl = val & !1;
            }
            0x1000_3010 => self.mode = val & 0x5,
            _ => {}
        }
    }
    /// One quadword written to the GIF FIFO (0x10006000): forward to `gs.gif_transfer`.
    pub fn write_fifo(&mut self, gs: &mut Gs, val: u128) {
        gs.stats[crate::gs::STAT_PATH3_QW] += 1;
        gs.gif_transfer(&val.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use crate::bus::Bus;

    #[test]
    fn mode_and_stat() {
        let mut b = Bus::new();
        b.write32(0x1000_3010, 0x5);
        assert_eq!(b.read32(0x1000_3010), 5);
        assert_eq!(b.read32(0x1000_3020) & 5, 5);
        b.write32(0x1000_3000, 1);
        assert_eq!(b.read32(0x1000_3010), 0);
        assert_eq!(b.read32(0x1000_3040), 0);
        b.write128(0x1000_6000, 0x1234);
    }
}

crate::savestate::snap_struct!(Gif { ctrl, mode });
