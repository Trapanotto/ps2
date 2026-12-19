//! Event scheduler. Timestamps are absolute EE cycles.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Event {
    /// End of a scanline (driven by `System`).
    HBlank,
    /// Timer `n` (0..=3) reaches its next compare/overflow point.
    Timer(u8),
    /// DMA channel `n` (0..=9) finishes a transfer / needs servicing.
    Dmac(u8),
    /// Free for the HLE kernel (alarms etc.).
    Hle(u32),
    /// IOP timer `n` (0..=5).
    IopTimer(u8),
    /// IOP DMA channel `n` (0..=12).
    IopDma(u8),
    /// SIF (id is private to `sif.rs`).
    Sif(u8),
    /// CDVD drive (id is private to `iop/cdvd.rs`).
    Cdvd(u8),
    /// SPU2 (id is private to `iop/spu2.rs`).
    Spu2(u8),
    /// SIO2 (id is private to `iop/sio2.rs`).
    Sio2(u8),
    /// VIF `n` (0/1).
    Vif(u8),
    /// IPU command end (`ipu::on_event`).
    Ipu,
}

pub struct Scheduler {
    now: u64,
    events: Vec<(u64, Event)>,
    next: u64,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    pub fn new() -> Self {
        Self { now: 0, events: Vec::with_capacity(16), next: u64::MAX }
    }

    /// Current time in EE cycles.
    #[inline]
    pub fn now(&self) -> u64 {
        self.now
    }

    #[inline]
    pub fn advance(&mut self, cycles: u64) {
        self.now += cycles;
    }

    pub fn set_now(&mut self, now: u64) {
        self.now = now;
    }

    /// Schedule `ev` `delay` cycles from now. Does not replace existing events of the same kind.
    pub fn schedule(&mut self, ev: Event, delay: u64) {
        self.schedule_at(ev, self.now.saturating_add(delay));
    }

    pub fn schedule_at(&mut self, ev: Event, timestamp: u64) {
        self.events.push((timestamp, ev));
        if timestamp < self.next {
            self.next = timestamp;
        }
    }

    /// Remove every pending event equal to `ev`.
    pub fn cancel(&mut self, ev: Event) {
        self.events.retain(|&(_, e)| e != ev);
        self.recompute();
    }

    /// Timestamp of the earliest pending event (u64::MAX if none).
    #[inline]
    pub fn next_timestamp(&self) -> u64 {
        self.next
    }

    /// Pop the earliest event whose timestamp is <= now.
    pub fn pop_due(&mut self) -> Option<(u64, Event)> {
        if self.next > self.now {
            return None;
        }
        let mut best = 0;
        for i in 1..self.events.len() {
            if self.events[i].0 < self.events[best].0 {
                best = i;
            }
        }
        let e = self.events.swap_remove(best);
        self.recompute();
        Some(e)
    }

    fn recompute(&mut self) {
        self.next = self.events.iter().map(|e| e.0).min().unwrap_or(u64::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_events() {
        let mut s = Scheduler::new();
        s.schedule(Event::Timer(1), 20);
        s.schedule(Event::HBlank, 10);
        assert_eq!(s.next_timestamp(), 10);
        assert!(s.pop_due().is_none());
        s.advance(25);
        assert_eq!(s.pop_due(), Some((10, Event::HBlank)));
        assert_eq!(s.pop_due(), Some((20, Event::Timer(1))));
        assert!(s.pop_due().is_none());
        s.schedule(Event::Dmac(2), 5);
        s.cancel(Event::Dmac(2));
        assert_eq!(s.next_timestamp(), u64::MAX);
    }
}

crate::savestate::snap_struct!(Scheduler { now, events, next });
