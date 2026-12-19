//! IOP DMA controller (0x1F801080..0x1F8010FF, 0x1F801500..0x1F80157F).
//!
//! Channels 0-6 at 0x1F801080 + ch*0x10, 7-12 at 0x1F801500 + (ch-7)*0x10 (MADR +0, BCR +4,
//! CHCR +8, TADR +C). DPCR 0x1F8010F0 / DICR 0x1F8010F4 cover ch 0-6, DPCR2 0x1F801570 /
//! DICR2 0x1F801574 cover ch 7-12; DMACEN 0x1F801578, DMACINTEN 0x1F80157C are plain storage.
//!
//! Channel map: 3 CDVD, 4 SPU2 core 0, 7 SPU2 core 1, 9 SIF0 (IOP->EE), 10 SIF1 (EE->IOP),
//! 11 SIO2 in, 12 SIO2 out; the others complete without moving data.
//!
//! Data moves when the channel starts (CHCR bit 24 with its DPCR enable bit set); completion
//! (CHCR bit 24 cleared, DICR/DICR2 flag) is delivered by `Event::IopDma(ch)`. INT_DMA is raised
//! on a rising edge of the DICR master flag (bit 31); the IOP kernel toggles DICR bit 23 at the
//! end of its handler to re-trigger for flags that arrived meanwhile.
//! SIF1 (ch 10) instead waits for FIFO data and is driven by `sif::service`.

use crate::bus::Bus;
use crate::iop::intc::INT_DMA;
use crate::scheduler::Event;

pub const NUM_CHANNELS: usize = 13;
pub const CH_CDVD: usize = 3;
pub const CH_SPU2_0: usize = 4;
pub const CH_SPU2_1: usize = 7;
pub const CH_SIF0: usize = 9;
pub const CH_SIF1: usize = 10;
pub const CH_SIO2_IN: usize = 11;
pub const CH_SIO2_OUT: usize = 12;

const CHCR_FROM_RAM: u32 = 1;
const CHCR_EE_TAG: u32 = 1 << 8;
const CHCR_START: u32 = 1 << 24;

/// EE cycles per transferred word, and the minimum completion delay.
const CYCLES_PER_WORD: u64 = 8;
const MIN_DELAY: u64 = 64;
/// EE cycles per word consumed by SPU2 AutoDMA: one stereo sample per word at 48 kHz.
const ADMA_CYCLES_PER_WORD: u64 = crate::system::EE_CLOCK / 48_000;
const RAM_MASK: u32 = (crate::iop::IOP_RAM_SIZE as u32) - 1;

#[derive(Default, Clone, Copy)]
pub struct Chan {
    pub madr: u32,
    pub bcr: u32,
    pub chcr: u32,
    pub tadr: u32,
    /// Data moved, completion event pending.
    pub busy: bool,
    /// SIF1: start address of the current packet (diagnostics).
    pub pkt: u32,
    /// SIF1: words left in the current packet / packet had END or IRQ.
    pub words_left: u32,
    pub tag_end: bool,
    /// SPU2 AutoDMA in progress: (start time, start MADR, bytes). The data is moved at the
    /// start; MADR / BCR as read by the IOP advance as the core plays it (`adma_progress`).
    pub adma: Option<(u64, u32, u32)>,
}

/// EE cycles per 1 KiB AutoDMA request: 256 stereo samples (512 bytes per side) at 48 kHz.
const ADMA_BLOCK_CYCLES: u64 = 256 * ADMA_CYCLES_PER_WORD;

impl Chan {
    /// Bytes of an AutoDMA transfer the SPU2 core has pulled by `now`: the first 1 KiB block
    /// at the start, then one block per 256 samples.
    fn adma_progress(&self, now: u64) -> Option<u32> {
        let (t0, _, len) = self.adma?;
        if !self.busy {
            return None;
        }
        let blocks = (now.saturating_sub(t0) / ADMA_BLOCK_CYCLES + 1) as u32;
        Some(blocks.saturating_mul(1024).min(len))
    }
}

#[derive(Default)]
pub struct Dma {
    pub ch: [Chan; NUM_CHANNELS],
    pub dpcr: u32,
    pub dicr: u32,
    pub dpcr2: u32,
    pub dicr2: u32,
    pub dmacen: u32,
    pub dmacinten: u32,
}

impl Dma {
    pub fn new() -> Self {
        Self { dpcr: 0x0765_4321, ..Self::default() }
    }

    fn enabled(&self, ch: usize) -> bool {
        if ch < 7 {
            self.dpcr >> (ch * 4 + 3) & 1 != 0
        } else {
            self.dpcr2 >> ((ch - 7) * 4 + 3) & 1 != 0
        }
    }

    /// DICR bit 31: force (bit 15) or master enable (bit 23) with any channel flag pending.
    /// INT_DMA is raised on its rising edge (the IOP kernel toggles bit 23 to re-trigger).
    pub fn master_flag(&self) -> bool {
        let d = self.dicr;
        d & (1 << 15) != 0
            || (d & (1 << 23) != 0 && (d & 0x7F00_0000 != 0 || self.dicr2 & 0x7F00_0000 != 0))
    }

    fn dicr_value(&self) -> u32 {
        (self.dicr & 0x7FFF_FFFF) | (self.master_flag() as u32) << 31
    }
}

/// Channel number and register offset for a physical address.
fn decode(addr: u32) -> Option<(usize, u32)> {
    match addr {
        0x1F80_1080..=0x1F80_10EF => Some((((addr - 0x1F80_1080) >> 4) as usize, addr & 0xC)),
        0x1F80_1500..=0x1F80_155F => Some((7 + ((addr - 0x1F80_1500) >> 4) as usize, addr & 0xC)),
        _ => None,
    }
}

/// True for addresses handled by `read`/`write`.
pub fn claims(addr: u32) -> bool {
    matches!(addr & !3, 0x1F80_1080..=0x1F80_10FF | 0x1F80_1500..=0x1F80_157F)
}

pub fn read(bus: &mut Bus, addr: u32) -> u32 {
    let d = &bus.iop.dma;
    let addr = addr & !3;
    if let Some((c, off)) = decode(addr) {
        let ch = &d.ch[c];
        if off <= 0x4 {
            if let Some(done) = ch.adma_progress(bus.sched.now()) {
                let (_, madr0, len) = ch.adma.unwrap();
                if off == 0 {
                    return madr0.wrapping_add(done) & 0x00FF_FFFF;
                }
                let bsize = (ch.bcr & 0xFFFF).max(1) * 4;
                return (ch.bcr & 0xFFFF) | ((len - done) / bsize) << 16;
            }
        }
        return match off {
            0x0 => ch.madr,
            0x4 => ch.bcr,
            0x8 => ch.chcr,
            _ => ch.tadr,
        };
    }
    match addr {
        0x1F80_10F0 => d.dpcr,
        0x1F80_10F4 => d.dicr_value(),
        0x1F80_1570 => d.dpcr2,
        0x1F80_1574 => d.dicr2,
        0x1F80_1578 => d.dmacen,
        0x1F80_157C => d.dmacinten,
        _ => bus.iop.io_misc.get(&addr).copied().unwrap_or(0),
    }
}

/// Write with `size` bytes (1, 2 or 4) at `addr`; narrow writes are merged into the register.
pub fn write(bus: &mut Bus, addr: u32, val: u32, size: u32) {
    let a = addr & !3;
    let val = if size >= 4 {
        val
    } else {
        let shift = (addr & 3) * 8;
        let mask = (if size == 2 { 0xFFFFu32 } else { 0xFF }) << shift;
        // Flag bits of DICR/DICR2 are write-1-to-clear: do not merge them back in.
        let old = match a {
            0x1F80_10F4 | 0x1F80_1574 => read(bus, a) & 0x00FF_FFFF,
            _ => read(bus, a),
        };
        (old & !mask) | ((val << shift) & mask)
    };
    if let Some((c, off)) = decode(a) {
        let ch = &mut bus.iop.dma.ch[c];
        match off {
            0x0 => ch.madr = val & 0x00FF_FFFF,
            0x4 => ch.bcr = val,
            0x8 => {
                let was = ch.chcr & CHCR_START != 0;
                ch.chcr = val;
                if val & CHCR_START == 0 {
                    if ch.busy {
                        ch.busy = false;
                        bus.sched.cancel(Event::IopDma(c as u8));
                    }
                } else if !was {
                    ch.words_left = 0;
                    ch.tag_end = false;
                }
            }
            _ => ch.tadr = val & 0x00FF_FFFF,
        }
        if off == 0x8 {
            try_start(bus, c);
        }
        return;
    }
    let old_master = bus.iop.dma.master_flag();
    let d = &mut bus.iop.dma;
    match a {
        0x1F80_10F0 => d.dpcr = val,
        0x1F80_10F4 => {
            let flags = d.dicr & 0x7F00_0000 & !val;
            d.dicr = (val & 0x00FF_FFFF) | flags;
        }
        0x1F80_1570 => d.dpcr2 = val,
        0x1F80_1574 => {
            let flags = d.dicr2 & 0x7F00_0000 & !val;
            d.dicr2 = (val & 0x00FF_FFFF) | flags;
        }
        0x1F80_1578 => d.dmacen = val,
        0x1F80_157C => d.dmacinten = val,
        _ => {
            bus.iop.io_misc.insert(a, val);
            return;
        }
    }
    if !old_master && bus.iop.dma.master_flag() {
        bus.iop.intc.raise(INT_DMA);
    }
    if matches!(a, 0x1F80_10F0 | 0x1F80_1570) {
        for c in 0..NUM_CHANNELS {
            try_start(bus, c);
        }
    }
}

fn ram_write(bus: &mut Bus, addr: u32, data: &[u8]) {
    let mut a = addr & RAM_MASK;
    for b in data {
        bus.iop.ram[a as usize] = *b;
        a = (a + 1) & RAM_MASK;
    }
}

fn ram_read(bus: &Bus, addr: u32, len: usize) -> Vec<u8> {
    let a = (addr & RAM_MASK) as usize;
    if a + len <= bus.iop.ram.len() {
        bus.iop.ram[a..a + len].to_vec()
    } else {
        (0..len).map(|i| bus.iop.ram[(a + i) & RAM_MASK as usize]).collect()
    }
}

#[inline]
fn ram_word(bus: &Bus, addr: u32) -> u32 {
    let a = (addr & RAM_MASK & !3) as usize;
    u32::from_le_bytes(bus.iop.ram[a..a + 4].try_into().unwrap())
}

/// Diagnostics: starts per channel and the last (time, MADR, BCR, CHCR) of each.
pub static STARTS: [std::sync::atomic::AtomicU64; NUM_CHANNELS] = [const { std::sync::atomic::AtomicU64::new(0) }; NUM_CHANNELS];
pub static LAST: std::sync::Mutex<[(u64, u32, u32, u32); NUM_CHANNELS]> = std::sync::Mutex::new([(0, 0, 0, 0); NUM_CHANNELS]);

/// Start channel `c` if it is requested, enabled and idle.
fn try_start(bus: &mut Bus, c: usize) {
    let ch = bus.iop.dma.ch[c];
    if ch.chcr & CHCR_START == 0 || ch.busy || !bus.iop.dma.enabled(c) {
        return;
    }
    STARTS[c].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut l) = LAST.lock() {
        l[c] = (bus.sched.now(), ch.madr, ch.bcr, ch.chcr);
    }
    if c == CH_SIF1 {
        crate::sif::service(bus);
        return;
    }
    // Drive mode: channel 3 moves data as the drive delivers sectors (`cdvd::dma_service`).
    if c == CH_CDVD && crate::iop::cdvd::dma_service(bus) {
        return;
    }
    // SPU2 AutoDMA: the core pulls the stream at its playback rate (48 kHz, 16-bit stereo:
    // 4 bytes per sample), so the transfer completes when the data has been played.
    let adma = (c == CH_SPU2_0 || c == CH_SPU2_1)
        && ch.chcr & CHCR_FROM_RAM != 0
        && crate::iop::spu2::adma_active(bus, (c == CH_SPU2_1) as usize);
    let words = if c == CH_SIF0 { run_sif0(bus) } else { run_block(bus, c) };
    bus.iop.dma.ch[c].adma = adma.then(|| (bus.sched.now(), ch.madr, (words * 4) as u32));
    bus.iop.dma.ch[c].busy = true;
    // SPU2 ADMA: the data waits in the SPU2 queue; completion comes from `spu2_adma_done`.
    if (c == CH_SPU2_0 || c == CH_SPU2_1) && bus.iop.spu2.mix.cores[(c == CH_SPU2_1) as usize].adma.queued() > 0 {
        return;
    }
    bus.sched.schedule(Event::IopDma(c as u8), (words * CYCLES_PER_WORD).max(MIN_DELAY));
    if c == CH_SIF0 {
        crate::sif::service(bus);
    }
}

impl Dma {
    /// Channel 3 is started, enabled and its completion is not pending.
    pub fn dma3_ready(&self) -> bool {
        let ch = &self.ch[CH_CDVD];
        ch.chcr & CHCR_START != 0 && !ch.busy && self.enabled(CH_CDVD)
    }
}

/// CDVD drive mode: one block of `data` (at most `bsize` bytes) into IOP RAM at MADR.
pub fn cdvd_block(bus: &mut Bus, data: &[u8], bsize: usize) {
    let madr = bus.iop.dma.ch[CH_CDVD].madr;
    ram_write(bus, madr, data);
    let ch = &mut bus.iop.dma.ch[CH_CDVD];
    ch.madr = ch.madr.wrapping_add(bsize as u32) & 0x00FF_FFFF;
    let blocks = (ch.bcr >> 16).saturating_sub(1);
    ch.bcr = (ch.bcr & 0xFFFF) | blocks << 16;
}

/// SPU2 ADMA: the queued data of the channel for `core` has gone into sound RAM (or was
/// dropped): completion event.
pub fn spu2_adma_done(bus: &mut Bus, core: usize) {
    let c = if core == 0 { CH_SPU2_0 } else { CH_SPU2_1 };
    if bus.iop.dma.ch[c].busy {
        bus.sched.cancel(Event::IopDma(c as u8));
        bus.sched.schedule(Event::IopDma(c as u8), MIN_DELAY);
    }
}

/// CDVD drive mode: all blocks moved (or the command's data ended): completion event.
pub fn cdvd_done(bus: &mut Bus) {
    let ch = &mut bus.iop.dma.ch[CH_CDVD];
    if ch.busy {
        return;
    }
    ch.busy = true;
    bus.sched.schedule(Event::IopDma(CH_CDVD as u8), MIN_DELAY);
}

/// Block transfer for device channels. Returns words moved.
fn run_block(bus: &mut Bus, c: usize) -> u64 {
    let ch = bus.iop.dma.ch[c];
    let size = ch.bcr & 0xFFFF;
    let count = ch.bcr >> 16;
    let words = if count == 0 { size } else { size * count };
    let len = words as usize * 4;
    let to_dev = ch.chcr & CHCR_FROM_RAM != 0;
    match c {
        CH_CDVD => {
            let data = crate::iop::cdvd::dma_read(bus, len);
            ram_write(bus, ch.madr, &data);
        }
        CH_SPU2_0 | CH_SPU2_1 => {
            let core = if c == CH_SPU2_0 { 0 } else { 1 };
            if to_dev {
                let data = ram_read(bus, ch.madr, len);
                crate::iop::spu2::dma_write(bus, core, &data);
            } else {
                let data = crate::iop::spu2::dma_read(bus, core, len);
                ram_write(bus, ch.madr, &data);
            }
        }
        CH_SIO2_IN => {
            let data = ram_read(bus, ch.madr, len);
            crate::iop::sio2::dma_in(bus, &data);
        }
        CH_SIO2_OUT => {
            let data = crate::iop::sio2::dma_out(bus, ch.madr, len);
            ram_write(bus, ch.madr, &data);
        }
        _ => {}
    }
    let chm = &mut bus.iop.dma.ch[c];
    chm.madr = chm.madr.wrapping_add(len as u32) & 0x00FF_FFFF;
    chm.bcr &= 0xFFFF;
    words as u64
}

/// SIF0 source chain: push every packet (EE tag + data) into the SIF0 FIFO. Returns words.
fn run_sif0(bus: &mut Bus) -> u64 {
    let mut ch = bus.iop.dma.ch[CH_SIF0];
    let mut total = 0u64;
    for _ in 0..0x10000 {
        let data = ram_word(bus, ch.tadr);
        let words = ram_word(bus, ch.tadr + 4);
        ch.tadr = (ch.tadr + 8) & 0x00FF_FFFF;
        if ch.chcr & CHCR_EE_TAG != 0 {
            let t0 = ram_word(bus, ch.tadr);
            let t1 = ram_word(bus, ch.tadr + 4);
            bus.sif.fifo0.push_back(t0);
            bus.sif.fifo0.push_back(t1);
            ch.tadr = (ch.tadr + 8) & 0x00FF_FFFF;
        }
        ch.madr = data & 0x00FF_FFFF;
        let n = (words.wrapping_add(3) & !3) & 0x000F_FFFF;
        for _ in 0..n {
            let w = ram_word(bus, ch.madr);
            bus.sif.fifo0.push_back(w);
            ch.madr = (ch.madr + 4) & 0x00FF_FFFF;
        }
        total += 4 + n as u64;
        if data & 0xC000_0000 != 0 {
            break;
        }
    }
    bus.iop.dma.ch[CH_SIF0] = ch;
    total
}

/// SIF1 receiver: drain the SIF1 FIFO into IOP RAM. Returns true if anything happened.
pub fn sif1_progress(bus: &mut Bus) -> bool {
    let c = CH_SIF1;
    {
        let ch = &bus.iop.dma.ch[c];
        if ch.chcr & CHCR_START == 0 || ch.busy || !bus.iop.dma.enabled(c) {
            return false;
        }
    }
    let mut moved = false;
    loop {
        let fifo_len = bus.sif.fifo1.len() as u32;
        let ch = &mut bus.iop.dma.ch[c];
        if ch.words_left == 0 {
            if ch.tag_end {
                ch.busy = true;
                bus.sched.schedule(Event::IopDma(c as u8), MIN_DELAY);
                return true;
            }
            if fifo_len < 4 {
                return moved;
            }
            let f = &mut bus.sif.fifo1;
            let a = f.pop_front().unwrap();
            let n = f.pop_front().unwrap();
            f.pop_front();
            f.pop_front();
            ch.madr = a & 0x00FF_FFFF;
            ch.pkt = ch.madr;
            ch.words_left = (n.wrapping_add(3) & !3) & 0x000F_FFFF;
            ch.tag_end = a & 0xC000_0000 != 0;
            moved = true;
            continue;
        }
        let n = ch.words_left.min(fifo_len);
        if n == 0 {
            return moved;
        }
        let mut madr = ch.madr;
        for _ in 0..n {
            let w = bus.sif.fifo1.pop_front().unwrap();
            let i = (madr & RAM_MASK & !3) as usize;
            bus.iop.ram[i..i + 4].copy_from_slice(&w.to_le_bytes());
            madr = (madr + 4) & 0x00FF_FFFF;
        }
        let ch = &mut bus.iop.dma.ch[c];
        ch.madr = madr;
        ch.words_left -= n;
        if ch.words_left == 0 && crate::sif::RPC_TRACE.load(std::sync::atomic::Ordering::Relaxed) {
            let p = ch.pkt;
            crate::sif::trace_packet(bus, p, "EE->IOP");
        }
        moved = true;
    }
}

/// Flag completion of channel `c` in DICR/DICR2; INT_DMA on a rising edge of the master flag.
fn flag_irq(bus: &mut Bus, c: usize) {
    let old_master = bus.iop.dma.master_flag();
    let d = &mut bus.iop.dma;
    if c < 7 {
        if d.dicr & (1 << (16 + c)) != 0 {
            d.dicr |= 1 << (24 + c);
        }
    } else {
        let n = c - 7;
        // SIF0/SIF1 completion always flags (their "tag" interrupts cannot be masked).
        if c == CH_SIF0 || c == CH_SIF1 || d.dicr2 & (1 << (16 + n)) != 0 {
            d.dicr2 |= 1 << (24 + n);
        }
    }
    if !old_master && d.master_flag() {
        bus.iop.intc.raise(INT_DMA);
    }
}

/// `Event::IopDma(ch)` fired.
pub fn on_event(bus: &mut Bus, ch: u8) {
    let c = ch as usize;
    if c >= NUM_CHANNELS || !bus.iop.dma.ch[c].busy {
        return;
    }
    let chan = &mut bus.iop.dma.ch[c];
    chan.busy = false;
    chan.chcr &= !CHCR_START;
    chan.words_left = 0;
    chan.tag_end = false;
    flag_irq(bus, c);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_events(b: &mut Bus, cycles: u64) {
        b.sched.advance(cycles);
        while let Some((_, ev)) = b.sched.pop_due() {
            if let Event::IopDma(c) = ev {
                on_event(b, c);
            }
        }
    }

    #[test]
    fn spu2_autodma_runs_at_playback_rate() {
        let mut b = Bus::new();
        b.iop_write32(0x1F80_10F0, 8 << 16);
        b.iop_write16(0x1F90_01B0, 1); // core 0 ADMAS
        b.iop_write32(0x1F80_10C0, 0x8000);
        b.iop_write32(0x1F80_10C4, 0x00C0_0010); // 192 blocks of 16 words = 12 KiB
        b.iop_write32(0x1F80_10C8, 0x0100_0201);
        assert_eq!(b.iop_read32(0x1F80_10C0), 0x8000 + 1024);
        assert_eq!(b.iop_read32(0x1F80_10C4) >> 16, (12288 - 1024) / 64);
        run_events(&mut b, ADMA_BLOCK_CYCLES);
        assert_eq!(b.iop_read32(0x1F80_10C0), 0x8000 + 2048);
        assert_ne!(b.iop_read32(0x1F80_10C8) & CHCR_START, 0);
        // The channel completes when the mixer has taken the last block into sound RAM.
        for _ in 0..14 {
            run_events(&mut b, ADMA_BLOCK_CYCLES);
            let now = b.sched.now();
            crate::iop::spu2::run_until(&mut b, now);
        }
        run_events(&mut b, 2 * MIN_DELAY);
        assert_eq!(b.iop_read32(0x1F80_10C8) & CHCR_START, 0, "12 KiB = 3072 samples played");
        assert_eq!(b.iop_read32(0x1F80_10C0), 0x8000 + 12288);
    }

    #[test]
    fn registers_and_flags() {
        let mut b = Bus::new();
        b.iop_write32(0x1F80_10F0, 8 << 8);
        // Ch 2 (no device): MADR, BCR (16-bit halves), CHCR.
        b.iop_write32(0x1F80_10A0, 0x1234);
        b.iop_write16(0x1F80_10A4, 0x10);
        b.iop_write16(0x1F80_10A6, 0x2);
        assert_eq!(b.iop_read32(0x1F80_10A4), 0x0002_0010);
        b.iop_write32(0x1F80_10F4, (1 << 23) | (1 << 18));
        b.iop_write32(0x1F80_10A8, 0x0100_0201);
        assert_ne!(b.iop_read32(0x1F80_10A8) & CHCR_START, 0);
        run_events(&mut b, 32 * 8 + MIN_DELAY);
        assert_eq!(b.iop_read32(0x1F80_10A8) & CHCR_START, 0);
        assert_eq!(b.iop_read32(0x1F80_10A0), 0x1234 + 0x80);
        let dicr = b.iop_read32(0x1F80_10F4);
        assert_eq!(dicr, 0x8000_0000 | (1 << 26) | (1 << 23) | (1 << 18));
        assert_ne!(b.iop.intc.stat & (1 << INT_DMA), 0);
        // Writing the flag back clears it (and the master flag).
        b.iop_write32(0x1F80_10F4, dicr);
        assert_eq!(b.iop_read32(0x1F80_10F4), (1 << 23) | (1 << 18));
        // Disabled channel in DPCR waits; enabling starts it.
        b.iop_write32(0x1F80_10F0, 0);
        b.iop_write32(0x1F80_10A8, 0x0100_0201);
        run_events(&mut b, 100_000);
        assert_ne!(b.iop_read32(0x1F80_10A8) & CHCR_START, 0);
        b.iop_write32(0x1F80_10F0, 8 << 8);
        run_events(&mut b, 100_000);
        assert_eq!(b.iop_read32(0x1F80_10A8) & CHCR_START, 0);
        // Ch 7 uses DICR2.
        b.iop_write32(0x1F80_1570, 8);
        b.iop_write32(0x1F80_1574, 1 << 16);
        b.iop_write32(0x1F80_1504, 4);
        b.iop_write32(0x1F80_1508, 0x0100_0201);
        run_events(&mut b, 100_000);
        assert_eq!(b.iop_read32(0x1F80_1574), (1 << 24) | (1 << 16));
        b.iop_write32(0x1F80_1574, 1 << 24);
        assert_eq!(b.iop_read32(0x1F80_1574), 0);
    }

    #[test]
    fn int_dma_is_edge_triggered_on_master_flag() {
        let mut b = Bus::new();
        b.iop_write32(0x1F80_10F0, (8 << 4) | (8 << 8));
        b.iop_write32(0x1F80_10F4, (1 << 23) | (1 << 17) | (1 << 18));
        b.iop_write32(0x1F80_1094, 1);
        b.iop_write32(0x1F80_1098, 0x0100_0000);
        run_events(&mut b, 1000);
        assert_ne!(b.iop.intc.stat & (1 << INT_DMA), 0);
        b.iop.intc.stat = 0;
        // Second completion while the first flag is pending: no new edge.
        b.iop_write32(0x1F80_10A4, 1);
        b.iop_write32(0x1F80_10A8, 0x0100_0000);
        run_events(&mut b, 1000);
        assert_eq!(b.iop.intc.stat, 0);
        // Acknowledge ch1 only: ch2 still pending, master stays set.
        b.iop_write32(0x1F80_10F4, (1 << 25) | (1 << 23) | (1 << 17) | (1 << 18));
        assert_eq!(b.iop.intc.stat, 0);
        // Toggling the master enable re-triggers.
        b.iop_write32(0x1F80_10F4, (1 << 17) | (1 << 18));
        b.iop_write32(0x1F80_10F4, (1 << 23) | (1 << 17) | (1 << 18));
        assert_ne!(b.iop.intc.stat & (1 << INT_DMA), 0);
        assert_ne!(b.iop_read32(0x1F80_10F4) & 0x8000_0000, 0);
    }
}
