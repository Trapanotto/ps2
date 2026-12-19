//! EE timers T0..T3 (0x10000000, 0x10000800, 0x10001000, 0x10001800).
//!
//! Counting is lazy: each timer stores `count` as of EE cycle `ts` and the current value is
//! derived from `now`. Compare/overflow points are scheduled as `Event::Timer(n)`.
//!
//! Known gaps: gate modes (MODE.GATE/GATS/GATM) are stored but ignored (the timer always counts
//! while CUE is set). The HOLD registers read as 0. If a catch-up happens outside `on_event`
//! (register access while an event is overdue) the INTC raise is deferred until the next
//! `on_event`/`on_hblank` call.

use crate::intc::{Intc, INT_TIMER0};
use crate::scheduler::{Event, Scheduler};

const MODE_CLKS: u32 = 3;
const MODE_CUE: u32 = 1 << 7;
const MODE_ZRET: u32 = 1 << 6;
const MODE_CMPE: u32 = 1 << 8;
const MODE_OVFE: u32 = 1 << 9;
const MODE_EQUF: u32 = 1 << 10;
const MODE_OVFF: u32 = 1 << 11;
const MODE_WMASK: u32 = 0xFFF;

#[derive(Default, Clone, Copy)]
struct Timer {
    /// Counter value (0..=0xFFFF) as of EE cycle `ts`.
    count: u32,
    mode: u32,
    comp: u32,
    hold: u32,
    ts: u64,
}

impl Timer {
    /// EE cycles per counter tick, or 0 for the HBLANK source.
    fn divisor(&self) -> u64 {
        match self.mode & MODE_CLKS {
            0 => 2,
            1 => 32,
            2 => 512,
            _ => 0,
        }
    }

    fn running(&self) -> bool {
        self.mode & MODE_CUE != 0
    }

    /// Ticks until the next compare match or overflow (always >= 1).
    fn ticks_to_event(&self) -> u64 {
        let mut d_cmp = (self.comp.wrapping_sub(self.count) & 0xFFFF) as u64;
        if d_cmp == 0 {
            d_cmp = 0x1_0000;
        }
        let d_ovf = 0x1_0000 - self.count as u64;
        d_cmp.min(d_ovf)
    }

    /// Advance by `n` ticks, handling every compare/overflow on the way.
    /// Returns a bitmask of interrupts to raise: bit0 = compare, bit1 = overflow.
    fn advance(&mut self, mut n: u64) -> u8 {
        let mut irq = 0;
        while n > 0 {
            let e = self.ticks_to_event();
            if n < e {
                self.count = (self.count + n as u32) & 0xFFFF;
                break;
            }
            n -= e;
            let mut d_cmp = (self.comp.wrapping_sub(self.count) & 0xFFFF) as u64;
            if d_cmp == 0 {
                d_cmp = 0x1_0000;
            }
            let d_ovf = 0x1_0000 - self.count as u64;
            self.count = (self.count + e as u32) & 0xFFFF;
            if e == d_ovf {
                if self.mode & MODE_OVFF == 0 && self.mode & MODE_OVFE != 0 {
                    irq |= 2;
                }
                self.mode |= MODE_OVFF;
            }
            if e == d_cmp {
                if self.mode & MODE_EQUF == 0 && self.mode & MODE_CMPE != 0 {
                    irq |= 1;
                }
                self.mode |= MODE_EQUF;
                if self.mode & MODE_ZRET != 0 {
                    self.count = 0;
                }
            }
        }
        irq
    }

    /// Bring the timer up to `now` (not for the HBLANK source). Returns the irq bitmask.
    fn sync(&mut self, now: u64) -> u8 {
        let div = self.divisor();
        if !self.running() || div == 0 {
            self.ts = now;
            return 0;
        }
        let ticks = now.saturating_sub(self.ts) / div;
        self.ts += ticks * div;
        self.advance(ticks)
    }
}

#[derive(Default)]
pub struct Timers {
    t: [Timer; 4],
    /// Interrupts produced by catch-ups that had no INTC access (bit0/1 per timer: n*2, n*2+1).
    deferred: u8,
}

impl Timers {
    pub fn new() -> Self {
        Self::default()
    }

    fn decode(addr: u32) -> Option<(usize, u32)> {
        if !(0x1000_0000..0x1000_2000).contains(&addr) {
            return None;
        }
        let n = ((addr >> 11) & 3) as usize;
        Some((n, addr & 0x7F0))
    }

    fn sync_timer(&mut self, n: usize, now: u64) {
        let irq = self.t[n].sync(now);
        self.deferred |= irq << (n * 2);
    }

    fn flush_deferred(&mut self, intc: &mut Intc) {
        for n in 0..4 {
            if (self.deferred >> (n * 2)) & 3 != 0 {
                intc.raise(INT_TIMER0 + n as u32);
            }
        }
        self.deferred = 0;
    }

    fn reschedule(&mut self, n: usize, sched: &mut Scheduler) {
        sched.cancel(Event::Timer(n as u8));
        let t = &self.t[n];
        let div = t.divisor();
        if t.running() && div != 0 {
            sched.schedule_at(Event::Timer(n as u8), t.ts + t.ticks_to_event() * div);
        }
    }

    /// `now` is the current EE cycle; counters must be exact for this cycle.
    pub fn read(&mut self, addr: u32, now: u64) -> u32 {
        let Some((n, off)) = Self::decode(addr) else { return 0 };
        self.sync_timer(n, now);
        let t = &self.t[n];
        match off {
            0x00 => t.count,
            0x10 => t.mode,
            0x20 => t.comp,
            0x30 if n < 2 => t.hold,
            _ => 0,
        }
    }

    pub fn write(&mut self, addr: u32, val: u32, sched: &mut Scheduler) {
        let Some((n, off)) = Self::decode(addr) else { return };
        let now = sched.now();
        self.sync_timer(n, now);
        match off {
            0x00 => {
                self.t[n].count = val & 0xFFFF;
                self.t[n].ts = now;
            }
            0x10 => {
                let t = &mut self.t[n];
                let old = t.mode;
                // EQUF/OVFF are cleared by writing 1; other bits are plain.
                let flags = old & (MODE_EQUF | MODE_OVFF) & !val;
                t.mode = (val & MODE_WMASK & !(MODE_EQUF | MODE_OVFF)) | flags;
                if (old ^ t.mode) & (MODE_CLKS | MODE_CUE) != 0 {
                    t.ts = now;
                }
            }
            0x20 => self.t[n].comp = val & 0xFFFF,
            0x30 if n < 2 => {}
            _ => return,
        }
        self.reschedule(n, sched);
    }

    /// `Event::Timer(idx)` fired.
    pub fn on_event(&mut self, idx: u8, sched: &mut Scheduler, intc: &mut Intc) {
        let n = (idx & 3) as usize;
        self.sync_timer(n, sched.now());
        self.flush_deferred(intc);
        self.reschedule(n, sched);
    }

    /// Called once per scanline (clock source for timers in HBLANK mode).
    pub fn on_hblank(&mut self, sched: &mut Scheduler, intc: &mut Intc) {
        for n in 0..4 {
            let t = &mut self.t[n];
            if t.running() && t.divisor() == 0 {
                let irq = t.advance(1);
                self.deferred |= irq << (n * 2);
            }
        }
        let _ = sched;
        self.flush_deferred(intc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Bus;

    const T0: u32 = 0x1000_0000;
    const T1: u32 = 0x1000_0800;

    /// Advance time to `t`, dispatching timer events in order.
    fn run_to(b: &mut Bus, t: u64) {
        loop {
            let nt = b.sched.next_timestamp();
            if nt > t {
                break;
            }
            b.sched.set_now(nt);
            while let Some((_, ev)) = b.sched.pop_due() {
                if let Event::Timer(i) = ev {
                    b.timers.on_event(i, &mut b.sched, &mut b.intc);
                }
            }
        }
        b.sched.set_now(t);
    }

    #[test]
    fn divisors() {
        for (clks, div) in [(0u32, 2u64), (1, 32), (2, 512)] {
            let mut b = Bus::new();
            b.write32(T0 + 0x10, 0x80 | clks);
            run_to(&mut b, div * 10 - 1);
            assert_eq!(b.read32(T0), 9, "clks {clks}");
            run_to(&mut b, div * 10);
            assert_eq!(b.read32(T0), 10);
            run_to(&mut b, div * 10 + div * 5 + 1);
            assert_eq!(b.read32(T0), 15);
        }
    }

    #[test]
    fn stopped_timer_does_not_count() {
        let mut b = Bus::new();
        run_to(&mut b, 1000);
        assert_eq!(b.read32(T0), 0);
        b.write32(T0 + 0x10, 0x80);
        run_to(&mut b, 1010);
        assert_eq!(b.read32(T0), 5);
        b.write32(T0 + 0x10, 0x00);
        run_to(&mut b, 2000);
        assert_eq!(b.read32(T0), 5);
    }

    #[test]
    fn compare_interrupt_exact_and_zret() {
        let mut b = Bus::new();
        b.write32(T1 + 0x20, 100);
        // CUE | CMPE | ZRET, bus clock.
        b.write32(T1 + 0x10, 0x80 | 0x100 | 0x40);
        run_to(&mut b, 199);
        assert_eq!(b.intc.stat & (1 << 10), 0);
        assert_eq!(b.read32(T1 + 0x10) & 0x400, 0);
        run_to(&mut b, 200);
        assert_ne!(b.intc.stat & (1 << 10), 0, "T1 irq at cycle 200");
        assert_ne!(b.read32(T1 + 0x10) & 0x400, 0, "EQUF set");
        assert_eq!(b.read32(T1), 0, "ZRET reset the counter");
        run_to(&mut b, 210);
        assert_eq!(b.read32(T1), 5);
        // Clear EQUF by writing 1.
        b.write32(T1 + 0x10, 0x400 | 0x80 | 0x100 | 0x40);
        assert_eq!(b.read32(T1 + 0x10) & 0x400, 0);
        // Next match 200 cycles after the previous one.
        b.write32(0x1000_F000, 1 << 10);
        run_to(&mut b, 399);
        assert_eq!(b.intc.stat & (1 << 10), 0);
        run_to(&mut b, 400);
        assert_ne!(b.intc.stat & (1 << 10), 0);
    }

    #[test]
    fn overflow_interrupt() {
        let mut b = Bus::new();
        b.write32(T0 + 0x20, 0xFFFF);
        b.write32(T0 + 0x00, 0xFFF0);
        // CUE | OVFE, no CMPE.
        b.write32(T0 + 0x10, 0x80 | 0x200);
        run_to(&mut b, 2 * 15);
        assert_eq!(b.intc.stat & (1 << 9), 0);
        assert_eq!(b.read32(T0), 0xFFFF);
        // 0xFFFF compare hit sets EQUF but no irq (CMPE clear).
        assert_ne!(b.read32(T0 + 0x10) & 0x400, 0);
        run_to(&mut b, 2 * 16);
        assert_ne!(b.intc.stat & (1 << 9), 0);
        assert_ne!(b.read32(T0 + 0x10) & 0x800, 0);
        assert_eq!(b.read32(T0), 0);
        // Flag already set: a second overflow does not re-raise until cleared.
        b.write32(0x1000_F000, 1 << 9);
        run_to(&mut b, 2 * 16 + 2 * 0x10000);
        assert_eq!(b.intc.stat & (1 << 9), 0);
    }

    #[test]
    fn hblank_source() {
        let mut b = Bus::new();
        b.write32(T0 + 0x20, 3);
        b.write32(T0 + 0x10, 0x80 | 0x100 | 3);
        for _ in 0..2 {
            b.timers.on_hblank(&mut b.sched, &mut b.intc);
        }
        run_to(&mut b, 100000);
        assert_eq!(b.read32(T0), 2);
        assert_eq!(b.intc.stat & (1 << 9), 0);
        b.timers.on_hblank(&mut b.sched, &mut b.intc);
        assert_eq!(b.read32(T0), 3);
        assert_ne!(b.intc.stat & (1 << 9), 0);
    }
}

crate::savestate::snap_struct!(Timers { t, deferred });
crate::savestate::snap_struct!(Timer { count, mode, comp, hold, ts });
