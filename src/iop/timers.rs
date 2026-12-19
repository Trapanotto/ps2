//! IOP timers 0..5 (0x1F801100/1110/1120: 16-bit, 0x1F801480/1490/14A0: 32-bit).
//!
//! Registers: count +0, mode +4, target +8. Mode bits:
//!   0 gate enable, 1-2 gate mode, 3 zero-return on target, 4 IRQ on target, 5 IRQ on overflow,
//!   6 repeat IRQ, 7 toggle IRQ bit, 8 external clock (T0 pixel clock, T1/T3 HBLANK),
//!   9 T2 prescale /8, 10 IRQ request (1 = no IRQ pending; cleared when a one-shot IRQ fires),
//!   11 target reached, 12 overflow reached (11/12 are cleared on mode read),
//!   13-14 T4/T5 prescale (1: /8, 2: /16, 3: /256).
//!
//! Counting is lazy (count as of EE cycle `ts`, like the EE timers); compare/overflow points with
//! an enabled IRQ are scheduled as `Event::IopTimer(n)`. Writing the mode resets the counter.
//!
//! Known gaps: gate modes are ignored (timers always count).

use crate::bus::Bus;
use crate::iop::intc;
use crate::iop::EE_CYCLES_PER_IOP_CYCLE;
use crate::scheduler::Event;

const M_ZRET: u32 = 1 << 3;
const M_IRQ_TARGET: u32 = 1 << 4;
const M_IRQ_OVF: u32 = 1 << 5;
const M_REPEAT: u32 = 1 << 6;
const M_TOGGLE: u32 = 1 << 7;
const M_EXT: u32 = 1 << 8;
const M_T2_DIV8: u32 = 1 << 9;
const M_IRQ_REQ: u32 = 1 << 10;
const M_TARGET_F: u32 = 1 << 11;
const M_OVF_F: u32 = 1 << 12;

/// EE cycles per pixel clock tick (~13.5 MHz).
const PIXEL_CLOCK_DIV: u64 = 22;

const IRQ_LINES: [u32; 6] = [
    intc::INT_TIMER0,
    intc::INT_TIMER1,
    intc::INT_TIMER2,
    intc::INT_TIMER3,
    intc::INT_TIMER4,
    intc::INT_TIMER5,
];

#[derive(Default, Clone, Copy)]
pub struct Timer {
    pub count: u64,
    pub mode: u32,
    pub target: u64,
    /// EE cycle the count is valid for.
    pub ts: u64,
    /// true for timers 3..5.
    wide: bool,
    idx: usize,
}

impl Timer {
    fn wrap(&self) -> u64 {
        if self.wide {
            1 << 32
        } else {
            1 << 16
        }
    }

    /// EE cycles per tick, 0 for the HBLANK clock source.
    fn divisor(&self) -> u64 {
        let base = EE_CYCLES_PER_IOP_CYCLE;
        match self.idx {
            0 if self.mode & M_EXT != 0 => PIXEL_CLOCK_DIV,
            1 | 3 if self.mode & M_EXT != 0 => 0,
            2 if self.mode & M_T2_DIV8 != 0 => base * 8,
            4 | 5 => match (self.mode >> 13) & 3 {
                0 => base,
                1 => base * 8,
                2 => base * 16,
                _ => base * 256,
            },
            _ => base,
        }
    }

    fn ticks_to_target(&self) -> u64 {
        let w = self.wrap();
        let d = (self.target.wrapping_sub(self.count)) & (w - 1);
        if d == 0 {
            w
        } else {
            d
        }
    }

    fn ticks_to_event(&self) -> u64 {
        self.ticks_to_target().min(self.wrap() - self.count)
    }

    /// Fire the IRQ according to the request bit / repeat / toggle mode. Returns true to raise.
    fn fire(&mut self) -> bool {
        let raise = self.mode & M_IRQ_REQ != 0;
        if self.mode & M_REPEAT == 0 {
            self.mode &= !M_IRQ_REQ;
        } else if self.mode & M_TOGGLE != 0 {
            self.mode ^= M_IRQ_REQ;
        }
        raise
    }

    /// Advance by `n` ticks. Returns true when an IRQ must be raised.
    fn advance(&mut self, mut n: u64) -> bool {
        let mut irq = false;
        let w = self.wrap();
        while n > 0 {
            let dt = self.ticks_to_target();
            let dov = w - self.count;
            let e = dt.min(dov);
            if n < e {
                self.count += n;
                break;
            }
            n -= e;
            self.count = (self.count + e) & (w - 1);
            if e == dt {
                self.mode |= M_TARGET_F;
                if self.mode & M_IRQ_TARGET != 0 {
                    irq |= self.fire();
                }
                if self.mode & M_ZRET != 0 {
                    self.count = 0;
                }
            }
            if e == dov {
                self.mode |= M_OVF_F;
                if self.mode & M_IRQ_OVF != 0 {
                    irq |= self.fire();
                }
            }
            // Nothing more can happen without interrupts enabled: skip whole periods quickly.
            if self.mode & (M_IRQ_TARGET | M_IRQ_OVF) == 0 && n > 2 * w {
                n %= w;
            }
        }
        irq
    }
}

pub struct Timers {
    pub t: [Timer; 6],
}

impl Default for Timers {
    fn default() -> Self {
        Self::new()
    }
}

impl Timers {
    pub fn new() -> Self {
        let mut t = [Timer::default(); 6];
        for (i, tm) in t.iter_mut().enumerate() {
            tm.idx = i;
            tm.wide = i >= 3;
            tm.mode = M_IRQ_REQ;
        }
        Self { t }
    }
}

/// Decode a physical address into (timer, register offset).
pub fn decode(addr: u32) -> Option<(usize, u32)> {
    match addr {
        0x1F80_1100..=0x1F80_112F => Some((((addr - 0x1F80_1100) >> 4) as usize, addr & 0xC)),
        0x1F80_1480..=0x1F80_14AF => Some((3 + ((addr - 0x1F80_1480) >> 4) as usize, addr & 0xC)),
        _ => None,
    }
}

fn sync(bus: &mut Bus, n: usize) {
    let now = bus.sched.now();
    let t = &mut bus.iop.timers.t[n];
    let div = t.divisor();
    if div == 0 {
        t.ts = now;
        return;
    }
    let ticks = now.saturating_sub(t.ts) / div;
    t.ts += ticks * div;
    if t.advance(ticks) {
        bus.iop.intc.raise(IRQ_LINES[n]);
    }
}

fn reschedule(bus: &mut Bus, n: usize) {
    bus.sched.cancel(Event::IopTimer(n as u8));
    let t = &bus.iop.timers.t[n];
    let div = t.divisor();
    if div != 0 && t.mode & (M_IRQ_TARGET | M_IRQ_OVF) != 0 {
        let at = t.ts + t.ticks_to_event() * div;
        bus.sched.schedule_at(Event::IopTimer(n as u8), at);
    }
}

pub fn read(bus: &mut Bus, addr: u32) -> u32 {
    let Some((n, off)) = decode(addr) else { return 0 };
    sync(bus, n);
    let t = &mut bus.iop.timers.t[n];
    match off {
        0 => t.count as u32,
        4 => {
            let m = t.mode;
            t.mode &= !(M_TARGET_F | M_OVF_F);
            m
        }
        8 => t.target as u32,
        _ => 0,
    }
}

pub fn write(bus: &mut Bus, addr: u32, val: u32) {
    let Some((n, off)) = decode(addr) else { return };
    sync(bus, n);
    let now = bus.sched.now();
    let t = &mut bus.iop.timers.t[n];
    let mask = t.wrap() - 1;
    match off {
        0 => {
            t.count = val as u64 & mask;
            t.ts = now;
        }
        4 => {
            t.mode = (val & 0x63FF) | M_IRQ_REQ;
            t.count = 0;
            t.ts = now;
        }
        8 => {
            t.target = val as u64 & mask;
            if t.mode & M_TOGGLE == 0 {
                t.mode |= M_IRQ_REQ;
            }
        }
        _ => return,
    }
    reschedule(bus, n);
}

/// `Event::IopTimer(n)` fired.
pub fn on_event(bus: &mut Bus, n: u8) {
    let n = n as usize;
    if n >= 6 {
        return;
    }
    sync(bus, n);
    reschedule(bus, n);
}

/// Called once per scanline (HBLANK clock source for timers 1 and 3).
pub fn on_hblank(bus: &mut Bus) {
    for n in [1usize, 3] {
        let t = &mut bus.iop.timers.t[n];
        if t.mode & M_EXT != 0 && t.advance(1) {
            bus.iop.intc.raise(IRQ_LINES[n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_to(b: &mut Bus, t: u64) {
        loop {
            let nt = b.sched.next_timestamp();
            if nt > t {
                break;
            }
            b.sched.set_now(nt);
            while let Some((_, ev)) = b.sched.pop_due() {
                if let Event::IopTimer(i) = ev {
                    on_event(b, i);
                }
            }
        }
        b.sched.set_now(t);
    }

    const T0: u32 = 0x1F80_1100;
    const T2: u32 = 0x1F80_1120;
    const T3: u32 = 0x1F80_1480;
    const T5: u32 = 0x1F80_14A0;

    #[test]
    fn counting_16_and_32() {
        let mut b = Bus::new();
        write(&mut b, T0 + 4, 0);
        write(&mut b, T3 + 4, 0);
        run_to(&mut b, 8 * 100 + 7);
        assert_eq!(read(&mut b, T0), 100);
        assert_eq!(read(&mut b, T3), 100);
        run_to(&mut b, 8 * 0x10005);
        assert_eq!(read(&mut b, T0), 5, "16-bit wraps");
        assert_eq!(read(&mut b, T3), 0x10005, "32-bit does not");
        assert_ne!(read(&mut b, T0 + 4) & M_OVF_F, 0);
        assert_eq!(read(&mut b, T0 + 4) & M_OVF_F, 0, "flag cleared on read");
    }

    #[test]
    fn target_irq_zret_repeat() {
        let mut b = Bus::new();
        write(&mut b, T0 + 8, 100);
        write(&mut b, T0 + 4, M_ZRET | M_IRQ_TARGET | M_REPEAT);
        run_to(&mut b, 8 * 100 - 1);
        assert_eq!(b.iop.intc.stat, 0);
        run_to(&mut b, 8 * 100);
        assert_eq!(b.iop.intc.stat, 1 << intc::INT_TIMER0);
        assert_eq!(read(&mut b, T0), 0);
        b.iop.intc.stat = 0;
        run_to(&mut b, 8 * 200);
        assert_eq!(b.iop.intc.stat, 1 << intc::INT_TIMER0, "repeats");
        // One-shot: fires once, then the request bit stays clear.
        write(&mut b, T0 + 4, M_ZRET | M_IRQ_TARGET);
        b.iop.intc.stat = 0;
        run_to(&mut b, 8 * 300);
        assert_eq!(b.iop.intc.stat, 1 << intc::INT_TIMER0);
        assert_eq!(read(&mut b, T0 + 4) & M_IRQ_REQ, 0);
        b.iop.intc.stat = 0;
        run_to(&mut b, 8 * 600);
        assert_eq!(b.iop.intc.stat, 0);
    }

    #[test]
    fn prescalers_and_overflow_irq() {
        let mut b = Bus::new();
        write(&mut b, T2 + 4, M_T2_DIV8);
        write(&mut b, T5 + 4, 3 << 13); // /256
        run_to(&mut b, 8 * 256 * 3);
        assert_eq!(read(&mut b, T2), 96);
        assert_eq!(read(&mut b, T5), 3);
        // 32-bit overflow IRQ on timer 5 (/1).
        write(&mut b, T5 + 4, M_IRQ_OVF);
        write(&mut b, T5, 0xFFFF_FFF0);
        let now = b.sched.now();
        run_to(&mut b, now + 8 * 0x10 - 1);
        assert_eq!(b.iop.intc.stat, 0);
        run_to(&mut b, now + 8 * 0x10);
        assert_eq!(b.iop.intc.stat, 1 << intc::INT_TIMER5);
    }

    #[test]
    fn hblank_clock() {
        let mut b = Bus::new();
        write(&mut b, 0x1F80_1110 + 8, 2);
        write(&mut b, 0x1F80_1110 + 4, M_EXT | M_IRQ_TARGET);
        run_to(&mut b, 100_000);
        assert_eq!(read(&mut b, 0x1F80_1110), 0);
        on_hblank(&mut b);
        on_hblank(&mut b);
        assert_eq!(read(&mut b, 0x1F80_1110), 2);
        assert_eq!(b.iop.intc.stat, 1 << intc::INT_TIMER1);
    }
}

crate::savestate::snap_struct!(Timers { t });
crate::savestate::snap_struct!(Timer { count, mode, target, ts, wide, idx });
