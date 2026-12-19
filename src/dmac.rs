//! EE DMA controller (0x10008000..0x1000EFFF, D_ENABLER 0x1000F520, D_ENABLEW 0x1000F590).
//!
//! Data movement happens immediately in `service`; completion (CHCR.STR cleared, D_STAT bit set)
//! is delivered by `Event::Dmac(ch)` after `CYCLES_PER_QW` EE cycles per quadword.
//!
//! Channels: 0 VIF0, 1 VIF1, 2 GIF, 3 fromIPU, 4 toIPU, 5 SIF0, 6 SIF1, 7 SIF2, 8 fromSPR, 9 toSPR.
//!
//! Known gaps: interleave mode is treated as normal; MFIFO, stall control, SQWC skipping and the
//! ring buffer are not implemented; the SIF2 channel only consumes data (SIF0/SIF1 go through
//! the FIFOs in `sif.rs`, see `sif0_progress`; toIPU / fromIPU are paced by the IPU, see
//! `to_ipu_pull` / `from_ipu_drain`, fromIPU in normal mode only); chain mode TTE sends the upper tag half to
//! VIF0/VIF1 and the whole tag quadword to toSPR; fromSPR chain mode is the destination chain (tags
//! in the scratchpad data stream at SADR, cnts / cnt continue, END ends); CHCR.DIR is only used
//! for VIF1; END tags leave TADR after the data.

use crate::bus::{Bus, RAM_SIZE};
use crate::scheduler::Event;

/// EE cycles charged per quadword transferred (minimum total 1).
pub const CYCLES_PER_QW: u64 = 2;
/// Maximum tags processed per `service` call (guards against looping tag chains).
pub const MAX_TAGS_PER_SERVICE: u32 = 1 << 16;

pub const NUM_CHANNELS: usize = 10;
pub const CH_VIF0: usize = 0;
pub const CH_VIF1: usize = 1;
pub const CH_GIF: usize = 2;
pub const CH_FROM_IPU: usize = 3;
pub const CH_TO_IPU: usize = 4;
pub const CH_SIF0: usize = 5;
pub const CH_SIF1: usize = 6;
pub const CH_SIF2: usize = 7;
pub const CH_FROM_SPR: usize = 8;
pub const CH_TO_SPR: usize = 9;

const CHCR_DIR: u32 = 1;
const CHCR_TTE: u32 = 1 << 6;
const CHCR_TIE: u32 = 1 << 7;
const CHCR_STR: u32 = 1 << 8;

const CTRL_DMAE: u32 = 1;
const ENABLE_SUSPEND: u32 = 1 << 16;
const SPR_MASK: usize = 0x3FFF;

#[derive(Default, Clone, Copy)]
struct Chan {
    chcr: u32,
    madr: u32,
    qwc: u32,
    tadr: u32,
    asr0: u32,
    asr1: u32,
    sadr: u32,
    /// Data moved, completion event pending.
    busy: bool,
    /// SIF0 destination chain: the current tag ends the transfer once its data arrived.
    tag_end: bool,
    /// SIF0: quadwords received since the start (for completion timing).
    moved: u64,
    /// SIF0: EE address of the current packet (diagnostics).
    pkt: u32,
}

#[derive(Default)]
pub struct Dmac {
    chans: [Chan; NUM_CHANNELS],
    pub ctrl: u32,
    pub stat: u32,
    pub pcr: u32,
    pub sqwc: u32,
    pub rbsr: u32,
    pub rbor: u32,
    pub stadr: u32,
    enablew: u32,
    scratch: Vec<u8>,
}

fn chan_of(addr: u32) -> Option<(usize, u32)> {
    let base = addr & !0x3FF;
    let ch = match base {
        0x1000_8000 => 0,
        0x1000_9000 => 1,
        0x1000_A000 => 2,
        0x1000_B000 => 3,
        0x1000_B400 => 4,
        0x1000_C000 => 5,
        0x1000_C400 => 6,
        0x1000_C800 => 7,
        0x1000_D000 => 8,
        0x1000_D400 => 9,
        _ => return None,
    };
    Some((ch, addr & 0x3FF))
}

impl Dmac {
    pub fn new() -> Self {
        Self { enablew: 0x1201, ..Self::default() }
    }

    pub fn read(&self, addr: u32) -> u32 {
        if let Some((c, off)) = chan_of(addr) {
            let ch = &self.chans[c];
            return match off {
                0x00 => ch.chcr,
                0x10 => ch.madr,
                0x20 => ch.qwc,
                0x30 => ch.tadr,
                0x40 => ch.asr0,
                0x50 => ch.asr1,
                0x80 => ch.sadr,
                _ => 0,
            };
        }
        match addr {
            0x1000_E000 => self.ctrl,
            0x1000_E010 => self.stat,
            0x1000_E020 => self.pcr,
            0x1000_E030 => self.sqwc,
            0x1000_E040 => self.rbsr,
            0x1000_E050 => self.rbor,
            0x1000_E060 => self.stadr,
            0x1000_F520 => self.enablew,
            _ => 0,
        }
    }

    /// Register write only; transfers are started by `service`.
    pub fn write(&mut self, addr: u32, val: u32) {
        if let Some((c, off)) = chan_of(addr) {
            let ch = &mut self.chans[c];
            match off {
                0x00 => {
                    if val & CHCR_STR != 0 && ch.chcr & CHCR_STR == 0 {
                        ch.tag_end = false;
                        ch.moved = 0;
                        // Source chain resumed with QWC > 0: the transfer continues under the
                        // tag held in CHCR[31:16], so a refe / end tag (or an IRQ tag with
                        // TIE) ends the chain once QWC reaches 0 instead of reading TADR.
                        if (val >> 2) & 3 == 1 && ch.qwc > 0 && matches!(c, 0 | 1 | 2 | 4 | 6 | 9) {
                            let id = (val >> 28) & 7;
                            ch.tag_end = id == 0 || id == 7 || (val >> 31 != 0 && val & CHCR_TIE != 0);
                        }
                    }
                    ch.chcr = val;
                }
                0x10 => ch.madr = val & 0xFFFF_FFF0,
                0x20 => ch.qwc = val & 0xFFFF,
                0x30 => ch.tadr = val & 0xFFFF_FFF0,
                0x40 => ch.asr0 = val & 0xFFFF_FFF0,
                0x50 => ch.asr1 = val & 0xFFFF_FFF0,
                0x80 => ch.sadr = val & 0x3FF0,
                _ => {}
            }
            return;
        }
        match addr {
            0x1000_E000 => self.ctrl = val,
            0x1000_E010 => {
                // Status bits (0-9, 13-15): write 1 clears. Mask bits (16-25, 29-31): write 1 toggles.
                self.stat &= !(val & 0xE3FF);
                self.stat ^= val & 0xE3FF_0000;
            }
            0x1000_E020 => self.pcr = val,
            0x1000_E030 => self.sqwc = val,
            0x1000_E040 => self.rbsr = val,
            0x1000_E050 => self.rbor = val,
            0x1000_E060 => self.stadr = val,
            0x1000_F590 => self.enablew = val,
            _ => {}
        }
    }

    /// True when INT1 should be asserted to the EE.
    pub fn irq_pending(&self) -> bool {
        self.stat & (self.stat >> 16) & 0xE3FF != 0
    }

    fn can_run(&self) -> bool {
        self.ctrl & CTRL_DMAE != 0 && self.enablew & ENABLE_SUSPEND == 0
    }
}

/// Copy `len` bytes (multiple of 16) starting at `addr` into `out`.
/// Bit 31 / 0x7000_0000 addresses select the scratchpad, everything else is RAM (wrapped).
fn read_mem(ram: &[u8], spr: &[u8], addr: u32, len: usize, out: &mut Vec<u8>) {
    out.clear();
    if is_spr(addr) {
        let mut a = addr as usize & SPR_MASK & !15;
        for _ in 0..len / 16 {
            out.extend_from_slice(&spr[a..a + 16]);
            a = (a + 16) & SPR_MASK;
        }
    } else {
        let a = (addr as usize & (RAM_SIZE - 1)) & !15;
        if a + len <= RAM_SIZE {
            out.extend_from_slice(&ram[a..a + len]);
        } else {
            let mut a = a;
            for _ in 0..len / 16 {
                out.extend_from_slice(&ram[a..a + 16]);
                a = (a + 16) & (RAM_SIZE - 1);
            }
        }
    }
}

fn write_mem(ram: &mut [u8], spr: &mut [u8], addr: u32, data: &[u8]) {
    if is_spr(addr) {
        write_spr(spr, addr & SPR_MASK as u32, data);
    } else {
        let mut a = (addr as usize & (RAM_SIZE - 1)) & !15;
        for q in data.chunks(16) {
            ram[a..a + q.len()].copy_from_slice(q);
            a = (a + 16) & (RAM_SIZE - 1);
        }
    }
}

fn write_spr(spr: &mut [u8], addr: u32, data: &[u8]) {
    let mut a = addr as usize & SPR_MASK & !15;
    for q in data.chunks(16) {
        spr[a..a + q.len()].copy_from_slice(q);
        a = (a + 16) & SPR_MASK;
    }
}

#[inline]
fn is_spr(addr: u32) -> bool {
    addr & 0x8000_0000 != 0 || addr & 0xF000_0000 == 0x7000_0000
}

/// Called by the bus after every DMAC register write: start any channel that became ready.
pub fn service(bus: &mut Bus) {
    let _p = crate::sprof::enter(crate::sprof::DMA);
    for c in 0..NUM_CHANNELS {
        let ch = &bus.dmac.chans[c];
        if ch.chcr & CHCR_STR == 0 {
            // Software stopped a channel whose completion was pending.
            if ch.busy {
                bus.dmac.chans[c].busy = false;
                bus.sched.cancel(Event::Dmac(c as u8));
            }
            continue;
        }
        if ch.busy || !bus.dmac.can_run() {
            continue;
        }
        if c == CH_SIF0 {
            sif0_progress(bus);
            continue;
        }
        if c == CH_FROM_IPU || c == CH_TO_IPU {
            // Paced by the IPU (`to_ipu_pull`, `from_ipu_drain`).
            crate::ipu::run(bus);
            continue;
        }
        let qw = run_channel(bus, c);
        if c == CH_VIF1 && bus.dmac.chans[c].chcr & CHCR_DIR == 0 && bus.dmac.chans[c].qwc != 0 {
            // VIF1 -> memory waits for GS local->host data (`vif::after_slice` retries).
            continue;
        }
        bus.dmac.chans[c].busy = true;
        bus.sched.schedule(Event::Dmac(c as u8), (qw * CYCLES_PER_QW).max(1));
        if c == CH_SIF1 {
            crate::sif::service(bus);
        }
    }
}

/// SIF0 (IOP -> EE) receiver: drain the SIF0 FIFO into memory following the EE DMAtags that the
/// IOP sends ahead of each packet (destination chain: QWC bits 0-15, ID bits 28-30, IRQ bit 31,
/// address in the upper word). Ends after the data of an END tag or an IRQ tag with TIE; normal
/// mode ends when QWC reaches 0. Returns true if anything happened.
pub fn sif0_progress(bus: &mut Bus) -> bool {
    let c = CH_SIF0;
    {
        let ch = &bus.dmac.chans[c];
        if ch.chcr & CHCR_STR == 0 || ch.busy || !bus.dmac.can_run() {
            return false;
        }
    }
    let mut moved = false;
    let chain = (bus.dmac.chans[c].chcr >> 2) & 3 == 1;
    loop {
        let fifo_len = bus.sif.fifo0.len();
        let ch = &mut bus.dmac.chans[c];
        if ch.qwc == 0 {
            if ch.tag_end || !chain {
                ch.busy = true;
                let delay = (ch.moved * CYCLES_PER_QW).max(1);
                bus.sched.schedule(Event::Dmac(c as u8), delay);
                return true;
            }
            if fifo_len < 2 {
                return moved;
            }
            let lo = bus.sif.fifo0.pop_front().unwrap();
            let hi = bus.sif.fifo0.pop_front().unwrap();
            let id = (lo >> 28) & 7;
            let irq = lo >> 31 != 0;
            ch.chcr = (ch.chcr & 0xFFFF) | (lo & 0xFFFF_0000);
            ch.qwc = lo & 0xFFFF;
            ch.madr = hi & 0xFFFF_FFF0;
            ch.pkt = ch.madr;
            ch.moved += 1;
            if id == 7 || (irq && ch.chcr & CHCR_TIE != 0) {
                ch.tag_end = true;
            }
            moved = true;
            continue;
        }
        let n = (ch.qwc as usize).min(fifo_len / 4);
        if n == 0 {
            return moved;
        }
        let mut data = std::mem::take(&mut bus.dmac.scratch);
        data.clear();
        for w in bus.sif.fifo0.drain(..n * 4) {
            data.extend_from_slice(&w.to_le_bytes());
        }
        let ch = &mut bus.dmac.chans[c];
        let madr = ch.madr;
        ch.madr = madr.wrapping_add(n as u32 * 16);
        ch.qwc -= n as u32;
        ch.moved += n as u64;
        write_mem(&mut bus.ram, &mut bus.scratchpad, madr, &data);
        bus.code.note_write_range(madr, data.len());
        bus.dmac.scratch = data;
        if bus.dmac.chans[c].qwc == 0 && crate::sif::RPC_TRACE.load(std::sync::atomic::Ordering::Relaxed) {
            let p = bus.dmac.chans[c].pkt;
            crate::sif::trace_packet(bus, p, "IOP->EE");
        }
        moved = true;
    }
}

/// The channel's last data moved: STR clears at `at` (`Event::Dmac`).
fn complete_at(bus: &mut Bus, c: usize, at: u64) {
    bus.dmac.chans[c].busy = true;
    bus.sched.schedule_at(Event::Dmac(c as u8), at);
}

#[inline]
fn chan_active(bus: &Bus, c: usize) -> bool {
    let ch = &bus.dmac.chans[c];
    ch.chcr & CHCR_STR != 0 && !ch.busy && bus.dmac.can_run()
}

/// toIPU (channel 4): move up to `n` quadwords from memory into the IPU input buffer
/// (normal or source chain mode). The channel completes once its last quadword moved.
/// Returns the number of quadwords moved.
pub(crate) fn to_ipu_pull(bus: &mut Bus, n: usize) -> usize {
    let c = CH_TO_IPU;
    let mut moved = 0;
    let mut buf = std::mem::take(&mut bus.dmac.scratch);
    let mut tags = 0;
    while chan_active(bus, c) {
        let chain = (bus.dmac.chans[c].chcr >> 2) & 3 == 1;
        if bus.dmac.chans[c].qwc == 0 {
            if !chain || bus.dmac.chans[c].tag_end || tags >= MAX_TAGS_PER_SERVICE {
                let t = crate::ipu::dma_time(bus);
                complete_at(bus, c, t);
                break;
            }
            ipu_tag(bus);
            tags += 1;
            continue;
        }
        if moved >= n {
            break;
        }
        let ch = &mut bus.dmac.chans[c];
        let k = (ch.qwc as usize).min(n - moved);
        read_mem(&bus.ram, &bus.scratchpad, ch.madr, k * 16, &mut buf);
        ch.madr = ch.madr.wrapping_add(k as u32 * 16);
        ch.qwc -= k as u32;
        moved += k;
        bus.ipu.inbuf.extend_from_slice(&buf);
    }
    bus.dmac.scratch = buf;
    bus.ipu.stats.pulled_qw += moved as u64;
    moved
}

/// toIPU source chain: read the next tag at TADR (same tag rules as `run_chain`).
fn ipu_tag(bus: &mut Bus) {
    let c = CH_TO_IPU;
    let mut tag_buf = Vec::with_capacity(16);
    read_mem(&bus.ram, &bus.scratchpad, bus.dmac.chans[c].tadr, 16, &mut tag_buf);
    let tag = u64::from_le_bytes(tag_buf[..8].try_into().unwrap());
    let ch = &mut bus.dmac.chans[c];
    let qwc = (tag & 0xFFFF) as u32;
    let id = ((tag >> 28) & 7) as u32;
    let irq = tag >> 31 & 1 != 0;
    let addr = ((tag >> 32) as u32) & 0xFFFF_FFF0;
    ch.chcr = (ch.chcr & 0xFFFF) | (tag as u32 & 0xFFFF_0000);
    ch.qwc = qwc;
    let next = ch.tadr.wrapping_add(16);
    match id {
        0 => {
            ch.madr = addr;
            ch.tadr = next;
            ch.tag_end = true;
        }
        3 | 4 => {
            ch.madr = addr;
            ch.tadr = next;
        }
        2 => {
            ch.madr = next;
            ch.tadr = addr;
        }
        5 => {
            ch.madr = next;
            let ret = next.wrapping_add(qwc * 16);
            let asp = (ch.chcr >> 4) & 3;
            match asp {
                0 => ch.asr0 = ret,
                1 => ch.asr1 = ret,
                _ => {}
            }
            if asp < 2 {
                ch.chcr = (ch.chcr & !0x30) | ((asp + 1) << 4);
            }
            ch.tadr = addr;
        }
        6 => {
            ch.madr = next;
            let asp = (ch.chcr >> 4) & 3;
            if asp == 0 {
                ch.tadr = next.wrapping_add(qwc * 16);
                ch.tag_end = true;
            } else {
                ch.tadr = if asp == 1 { ch.asr0 } else { ch.asr1 };
                ch.chcr = (ch.chcr & !0x30) | ((asp - 1) << 4);
            }
        }
        _ => {
            // cnt (1) / end (7): data follows the tag.
            ch.madr = next;
            ch.tadr = next.wrapping_add(qwc * 16);
            if id == 7 {
                ch.tag_end = true;
            }
        }
    }
    if irq && ch.chcr & CHCR_TIE != 0 {
        ch.tag_end = true;
    }
}

/// fromIPU (channel 3, normal mode): move IPU output quadwords to memory while the channel
/// runs; it completes when QWC reaches 0.
pub(crate) fn from_ipu_drain(bus: &mut Bus) {
    let c = CH_FROM_IPU;
    while chan_active(bus, c) && bus.dmac.chans[c].qwc > 0 {
        let Some(q) = bus.ipu.outq.pop_front() else { break };
        let ch = &mut bus.dmac.chans[c];
        let madr = ch.madr;
        ch.madr = madr.wrapping_add(16);
        ch.qwc -= 1;
        let done = ch.qwc == 0;
        write_mem(&mut bus.ram, &mut bus.scratchpad, madr, &q.to_le_bytes());
        bus.code.note_write_range(madr, 16);
        if done {
            let t = crate::ipu::dma_time(bus);
            complete_at(bus, c, t);
        }
    }
}

/// `Event::Dmac(ch)` fired (transfer completion timing).
pub fn on_event(bus: &mut Bus, ch: u8) {
    let _p = crate::sprof::enter(crate::sprof::DMA);
    let c = ch as usize;
    if c >= NUM_CHANNELS || !bus.dmac.chans[c].busy {
        return;
    }
    let chan = &mut bus.dmac.chans[c];
    chan.busy = false;
    chan.chcr &= !CHCR_STR;
    bus.dmac.stat |= 1 << c;
}

/// Perform the data movement for channel `c`. Returns quadwords moved (tags included).
fn run_channel(bus: &mut Bus, c: usize) -> u64 {
    let mut ch = bus.dmac.chans[c];
    let mut buf = std::mem::take(&mut bus.dmac.scratch);
    let mode = (ch.chcr >> 2) & 3;
    let total;
    let t = bus.gs.prof.start();

    match c {
        CH_VIF1 if ch.chcr & CHCR_DIR == 0 => {
            // GS local->host data through the VIF1 FIFO; the rest waits for more data.
            let n = ch.qwc.min(bus.gs.download_available());
            buf.clear();
            for _ in 0..n {
                buf.extend_from_slice(&bus.gs.download_read().to_le_bytes());
            }
            write_mem(&mut bus.ram, &mut bus.scratchpad, ch.madr, &buf);
            bus.code.note_write_range(ch.madr, buf.len());
            ch.madr = ch.madr.wrapping_add(n * 16);
            ch.qwc -= n;
            total = n as u64;
        }
        // VIF0 (like every channel but VIF1 and SIF2) has a fixed direction: CHCR.DIR is
        // ignored and the data always goes memory -> VIF0 (games start chains with DIR = 0).
        CH_FROM_SPR => total = run_from_spr(bus, &mut ch, mode, &mut buf),
        _ => {
            if mode == 1 {
                total = run_chain(bus, c, &mut ch, &mut buf);
            } else {
                let n = ch.qwc;
                transfer(bus, c, &mut ch, n, &mut buf);
                ch.madr = ch.madr.wrapping_add(n * 16);
                ch.qwc = 0;
                total = n as u64;
            }
        }
    }

    let k = match c {
        CH_VIF1 => crate::gs::prof::P_DMA_VIF1,
        CH_GIF => crate::gs::prof::P_DMA_GIF,
        _ => crate::gs::prof::P_DMA_OTHER,
    };
    bus.gs.prof.stop(k, t);
    bus.dmac.chans[c] = ch;
    bus.dmac.scratch = buf;
    if c == CH_GIF {
        bus.sync_gs_irq();
    }
    total
}

/// Read `qwc` quadwords from `addr` and hand them to the channel's sink.
fn transfer(bus: &mut Bus, c: usize, ch: &mut Chan, qwc: u32, buf: &mut Vec<u8>) {
    if qwc == 0 {
        return;
    }
    read_mem(&bus.ram, &bus.scratchpad, ch.madr, qwc as usize * 16, buf);
    match c {
        CH_GIF => {
            bus.gs.stats[crate::gs::STAT_PATH3_QW] += qwc as u64;
            bus.gs.gif_transfer(buf)
        }
        CH_TO_SPR => {
            write_spr(&mut bus.scratchpad, ch.sadr, buf);
            ch.sadr = (ch.sadr + qwc * 16) & SPR_MASK as u32;
        }
        CH_VIF0 => crate::vif::dma_write(bus, 0, buf),
        CH_VIF1 => crate::vif::dma_write(bus, 1, buf),
        CH_SIF1 => {
            let f = &mut bus.sif.fifo1;
            for w in buf.chunks_exact(4) {
                f.push_back(u32::from_le_bytes(w.try_into().unwrap()));
            }
        }
        // SIF2: data is consumed (nothing is forwarded yet).
        _ => {}
    }
}

/// Source chain mode: tags are read from memory at TADR.
fn run_chain(bus: &mut Bus, c: usize, ch: &mut Chan, buf: &mut Vec<u8>) -> u64 {
    let mut total = 0u64;
    let mut tag_buf = Vec::with_capacity(16);
    for _ in 0..MAX_TAGS_PER_SERVICE {
        read_mem(&bus.ram, &bus.scratchpad, ch.tadr, 16, &mut tag_buf);
        let tag = u64::from_le_bytes(tag_buf[..8].try_into().unwrap());
        let qwc = (tag & 0xFFFF) as u32;
        let id = ((tag >> 28) & 7) as u32;
        let irq = tag >> 31 & 1 != 0;
        let addr = ((tag >> 32) as u32) & 0xFFFF_FFF0;
        ch.chcr = (ch.chcr & 0xFFFF) | (tag as u32 & 0xFFFF_0000);
        ch.qwc = qwc;
        total += 1 + qwc as u64;
        let mut end = false;
        // TTE: VIF channels receive the upper 64 bits of the tag before its data.
        if (c == CH_VIF0 || c == CH_VIF1) && ch.chcr & CHCR_TTE != 0 {
            let t: [u8; 8] = tag_buf[8..16].try_into().unwrap();
            crate::vif::dma_write(bus, c, &t);
        }
        // TTE on toSPR: the whole tag quadword is written to the scratchpad ahead of its data.
        if c == CH_TO_SPR && ch.chcr & CHCR_TTE != 0 {
            write_spr(&mut bus.scratchpad, ch.sadr, &tag_buf[..16]);
            ch.sadr = (ch.sadr + 16) & SPR_MASK as u32;
        }
        match id {
            0 => {
                // refe: data at ADDR, then end.
                ch.madr = addr;
                transfer(bus, c, ch, qwc, buf);
                ch.madr = ch.madr.wrapping_add(qwc * 16);
                ch.tadr = ch.tadr.wrapping_add(16);
                end = true;
            }
            1 | 2 | 5 | 6 | 7 => {
                // cnt/next/call/ret/end: data follows the tag.
                ch.madr = ch.tadr.wrapping_add(16);
                transfer(bus, c, ch, qwc, buf);
                ch.madr = ch.madr.wrapping_add(qwc * 16);
                match id {
                    1 | 7 => ch.tadr = ch.madr,
                    2 => ch.tadr = addr,
                    5 => {
                        let asp = (ch.chcr >> 4) & 3;
                        match asp {
                            0 => ch.asr0 = ch.madr,
                            1 => ch.asr1 = ch.madr,
                            _ => {}
                        }
                        if asp < 2 {
                            ch.chcr = (ch.chcr & !0x30) | ((asp + 1) << 4);
                        }
                        ch.tadr = addr;
                    }
                    _ => {
                        let asp = (ch.chcr >> 4) & 3;
                        if asp == 0 {
                            ch.tadr = ch.madr;
                            end = true;
                        } else {
                            ch.tadr = if asp == 1 { ch.asr0 } else { ch.asr1 };
                            ch.chcr = (ch.chcr & !0x30) | ((asp - 1) << 4);
                        }
                    }
                }
                if id == 7 {
                    end = true;
                }
            }
            _ => {
                // ref (3) / refs (4): data at ADDR, TADR moves to the next tag.
                ch.madr = addr;
                transfer(bus, c, ch, qwc, buf);
                ch.madr = ch.madr.wrapping_add(qwc * 16);
                ch.tadr = ch.tadr.wrapping_add(16);
            }
        }
        ch.qwc = 0;
        if end || (irq && ch.chcr & CHCR_TIE != 0) {
            break;
        }
    }
    total
}

/// fromSPR: copy from the scratchpad (SADR) to memory (MADR).
fn run_from_spr(bus: &mut Bus, ch: &mut Chan, mode: u32, buf: &mut Vec<u8>) -> u64 {
    fn copy(bus: &mut Bus, ch: &mut Chan, qwc: u32, buf: &mut Vec<u8>) {
        if qwc == 0 {
            return;
        }
        read_mem(&bus.ram, &bus.scratchpad, 0x8000_0000 | ch.sadr, qwc as usize * 16, buf);
        write_mem(&mut bus.ram, &mut bus.scratchpad, ch.madr, buf);
        bus.code.note_write_range(ch.madr, buf.len());
        ch.sadr = (ch.sadr + qwc * 16) & SPR_MASK as u32;
    }
    if mode != 1 {
        let n = ch.qwc;
        copy(bus, ch, n, buf);
        ch.madr = ch.madr.wrapping_add(n * 16);
        ch.qwc = 0;
        return n as u64;
    }
    let mut total = 0u64;
    let mut tag_buf = Vec::with_capacity(16);
    for _ in 0..MAX_TAGS_PER_SERVICE {
        // Destination chain: each tag sits in the scratchpad data stream at SADR (cnts / cnt:
        // QWC quadwords follow it and go to ADDR; end: the same, then stop).
        read_mem(&bus.ram, &bus.scratchpad, 0x8000_0000 | ch.sadr, 16, &mut tag_buf);
        let tag = u64::from_le_bytes(tag_buf[..8].try_into().unwrap());
        let qwc = (tag & 0xFFFF) as u32;
        let id = ((tag >> 28) & 7) as u32;
        let irq = tag >> 31 & 1 != 0;
        ch.chcr = (ch.chcr & 0xFFFF) | (tag as u32 & 0xFFFF_0000);
        ch.madr = ((tag >> 32) as u32) & 0xFFFF_FFF0;
        ch.sadr = (ch.sadr + 16) & SPR_MASK as u32;
        total += 1 + qwc as u64;
        copy(bus, ch, qwc, buf);
        ch.madr = ch.madr.wrapping_add(qwc * 16);
        ch.qwc = 0;
        if id == 7 || (irq && ch.chcr & CHCR_TIE != 0) {
            break;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIF: u32 = 0x1000_A000;
    const D_CTRL: u32 = 0x1000_E000;
    const D_STAT: u32 = 0x1000_E010;

    fn run_events(b: &mut Bus, cycles: u64) {
        b.sched.advance(cycles);
        while let Some((_, ev)) = b.sched.pop_due() {
            if let Event::Dmac(ch) = ev {
                on_event(b, ch);
            }
        }
    }

    fn tag(qwc: u32, id: u32, irq: bool, addr: u32) -> u128 {
        (qwc as u128) | ((id as u128) << 28) | ((irq as u128) << 31) | ((addr as u128) << 32)
    }

    #[test]
    fn gif_normal() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        b.write32(GIF + 0x10, 0x1000);
        b.write32(GIF + 0x20, 4);
        b.write32(GIF, 0x101); // STR, DIR
        assert_eq!(b.read32(GIF) & 0x100, 0x100);
        assert_eq!(b.read32(GIF + 0x20), 0);
        assert_eq!(b.read32(GIF + 0x10), 0x1040);
        assert_eq!(b.read32(D_STAT) & 4, 0);
        run_events(&mut b, 7);
        assert_eq!(b.read32(GIF) & 0x100, 0x100, "not done yet (8 cycles)");
        run_events(&mut b, 1);
        assert_eq!(b.read32(GIF) & 0x100, 0);
        assert_eq!(b.read32(D_STAT) & 0x3FF, 4);
        assert!(!b.int1());
        b.write32(D_STAT, 4 << 16); // unmask ch2
        assert!(b.int1());
        b.write32(D_STAT, 4); // clear
        assert!(!b.int1());
        assert_eq!(b.read32(D_STAT), 4 << 16);
    }

    #[test]
    fn waits_for_dmae_and_suspend() {
        let mut b = Bus::new();
        b.write32(GIF + 0x20, 1);
        b.write32(GIF, 0x101);
        run_events(&mut b, 100);
        assert_eq!(b.read32(GIF) & 0x100, 0x100, "DMAE clear: stays pending");
        b.write32(0x1000_F590, 1 << 16);
        b.write32(D_CTRL, 1);
        run_events(&mut b, 100);
        assert_eq!(b.read32(GIF + 0x20), 1, "suspended");
        b.write32(0x1000_F590, 0);
        run_events(&mut b, 100);
        assert_eq!(b.read32(GIF) & 0x100, 0);
        assert_eq!(b.read32(D_STAT) & 4, 4);
    }

    #[test]
    fn to_spr_chain_tte_writes_tags() {
        // TTE on toSPR stores each tag quadword in front of its data (games index the copied
        // records from the scratchpad base, tag included).
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        b.write128(0x1000, tag(1, 3, false, 0x3000)); // ref 1 qw from 0x3000
        b.write128(0x1010, tag(0, 7, false, 0)); // end
        b.write128(0x3000, 0xAAAA);
        b.write32(0x1000_D480, 0x100); // SADR
        b.write32(0x1000_D430, 0x1000); // TADR
        b.write32(0x1000_D400, 0x144); // STR | TTE | chain
        run_events(&mut b, 1000);
        assert_eq!(b.read32(0x1000_D400) & 0x100, 0);
        let q = |o: usize| u128::from_le_bytes(b.scratchpad[o..o + 16].try_into().unwrap());
        assert_eq!(q(0x100), tag(1, 3, false, 0x3000));
        assert_eq!(q(0x110), 0xAAAA);
        assert_eq!(q(0x120), tag(0, 7, false, 0));
    }

    #[test]
    fn vif0_chain_ignores_dir() {
        // Games start VIF0 chains with CHCR = 0x144 (DIR = 0): VIF0 has a fixed direction and
        // must still receive the data (here an MPG into VU0 micro memory).
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        b.write128(0x1000, tag(1, 7, false, 0) | ((0x4A01_0000u128) << 96)); // end, TTE word: MPG 1 at 0
        b.write128(0x1010, 0x3333_3333_4444_4444); // one instruction, then two NOP VIFcodes
        b.write32(0x1000_8030, 0x1000);
        b.write32(0x1000_8000, 0x144); // STR | TTE | chain, DIR = 0
        run_events(&mut b, 1000);
        assert_eq!(b.read32(0x1000_8000) & 0x100, 0);
        assert_eq!(u32::from_le_bytes(b.vu0.code[0..4].try_into().unwrap()), 0x4444_4444);
        assert_eq!(u32::from_le_bytes(b.vu0.code[4..8].try_into().unwrap()), 0x3333_3333);
    }

    #[test]
    fn gif_chain_all_tags() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        // 0x1000: cnt qwc=1, data at 0x1010
        // 0x1020: call qwc=1 -> 0x2000, data at 0x1030, asr0 = 0x1040
        // 0x2000: ret qwc=1, data at 0x2010 -> back to 0x1040
        // 0x1040: ref qwc=2 addr 0x3000, tadr -> 0x1050
        // 0x1050: next qwc=0 -> 0x4000
        // 0x4000: end qwc=1, data at 0x4010
        b.write128(0x1000, tag(1, 1, false, 0));
        b.write128(0x1020, tag(1, 5, false, 0x2000));
        b.write128(0x2000, tag(1, 6, false, 0));
        b.write128(0x1040, tag(2, 3, false, 0x3000));
        b.write128(0x1050, tag(0, 2, false, 0x4000));
        b.write128(0x4000, tag(1, 7, false, 0));
        b.write32(GIF + 0x30, 0x1000);
        b.write32(GIF, 0x105); // STR | MOD=chain | DIR
        assert_eq!(b.read32(GIF + 0x20), 0);
        assert_eq!(b.read32(GIF + 0x30), 0x4020);
        assert_eq!(b.read32(GIF + 0x10), 0x4020);
        assert_eq!(b.read32(GIF + 0x40), 0x1040);
        // tags: 6, data qw: 1+1+1+2+0+1 = 6 -> 12 qw -> 24 cycles
        run_events(&mut b, 23);
        assert_eq!(b.read32(GIF) & 0x100, 0x100);
        run_events(&mut b, 1);
        assert_eq!(b.read32(GIF) & 0x100, 0);
        assert_eq!(b.read32(D_STAT) & 4, 4);
    }

    #[test]
    fn gif_chain_refe_and_tie() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        b.write128(0x1000, tag(1, 1, true, 0)); // cnt with IRQ
        b.write128(0x1020, tag(1, 0, false, 0x5000));
        b.write32(GIF + 0x30, 0x1000);
        // Without TIE: continues to refe.
        b.write32(GIF, 0x105);
        assert_eq!(b.read32(GIF + 0x30), 0x1030);
        assert_eq!(b.read32(GIF + 0x10), 0x5010);
        run_events(&mut b, 100);
        // With TIE: stops after the IRQ tag.
        b.write32(GIF + 0x30, 0x1000);
        b.write32(GIF, 0x185);
        assert_eq!(b.read32(GIF + 0x30), 0x1020);
        assert_eq!(b.read32(GIF + 0x10), 0x1020);
        run_events(&mut b, 100);
        assert_eq!(b.read32(GIF) & 0x100, 0);
    }

    #[test]
    fn looping_chain_is_capped() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        b.write128(0x1000, tag(0, 2, false, 0x1000)); // next -> itself
        b.write32(GIF + 0x30, 0x1000);
        b.write32(GIF, 0x105);
        run_events(&mut b, 1 << 20);
        assert_eq!(b.read32(GIF) & 0x100, 0);
    }

    #[test]
    fn from_spr_destination_chain() {
        // fromSPR chain mode: the tags are in the scratchpad at SADR, each followed by its data.
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        let mut put = |o: usize, v: u128| b.scratchpad[o..o + 16].copy_from_slice(&v.to_le_bytes());
        put(0x150, tag(1, 1, false, 0x4000)); // cnt 1 qw -> 0x4000
        put(0x160, 0x1111);
        put(0x170, tag(2, 7, false, 0x5000)); // end 2 qw -> 0x5000
        put(0x180, 0x2222);
        put(0x190, 0x3333);
        put(0x0, tag(1, 3, false, 0x6000)); // must not be read (TADR = 0)
        b.write32(0x1000_D080, 0x150); // SADR
        b.write32(0x1000_D000, 0x104); // STR | chain
        run_events(&mut b, 1000);
        assert_eq!(b.read32(0x1000_D000) & 0x100, 0);
        assert_eq!(b.read32(0x4000), 0x1111);
        assert_eq!(b.read32(0x5000), 0x2222);
        assert_eq!(b.read32(0x5010), 0x3333);
        assert_eq!(b.read32(0x6000), 0);
        assert_eq!(b.read32(0x1000_D080), 0x1A0);
    }

    #[test]
    fn spr_copy() {
        let mut b = Bus::new();
        b.mmu.install_flat();
        b.write32(D_CTRL, 1);
        for i in 0..8u32 {
            b.write32(0x2000 + i * 4, 0xA0 + i);
        }
        // toSPR: RAM 0x2000 -> SPR 0x100, 2 qw.
        b.write32(0x1000_D400 + 0x10, 0x2000);
        b.write32(0x1000_D400 + 0x80, 0x100);
        b.write32(0x1000_D400 + 0x20, 2);
        b.write32(0x1000_D400, 0x101);
        assert_eq!(b.read32(0x7000_0100), 0xA0);
        assert_eq!(b.read32(0x7000_011C), 0xA7);
        run_events(&mut b, 4);
        assert_eq!(b.read32(D_STAT) & 0x200, 0x200);
        assert_eq!(b.read32(0x1000_D400) & 0x100, 0);
        // fromSPR: SPR 0x100 -> RAM 0x6000, 2 qw.
        b.write32(0x1000_D000 + 0x10, 0x6000);
        b.write32(0x1000_D000 + 0x80, 0x100);
        b.write32(0x1000_D000 + 0x20, 2);
        b.write32(0x1000_D000, 0x100);
        assert_eq!(b.read32(0x6000), 0xA0);
        assert_eq!(b.read32(0x601C), 0xA7);
        assert_eq!(b.read32(0x1000_D000 + 0x10), 0x6020);
        run_events(&mut b, 4);
        assert_eq!(b.read32(D_STAT) & 0x100, 0x100);
    }

    #[test]
    fn other_channels_complete() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        b.write32(0x1000_9000 + 0x20, 3);
        b.write32(0x1000_9000, 0x101);
        b.write32(0x1000_C400 + 0x20, 3);
        b.write32(0x1000_C400, 0x101);
        run_events(&mut b, 100);
        assert_eq!(b.read32(D_STAT) & 0x3FF, (1 << 1) | (1 << 6));
    }
}

crate::savestate::snap_struct!(Dmac { chans, ctrl, stat, pcr, sqwc, rbsr, rbor, stadr, enablew, scratch });
crate::savestate::snap_struct!(Chan { chcr, madr, qwc, tadr, asr0, asr1, sadr, busy, tag_end, moved, pkt });
