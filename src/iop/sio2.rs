//! SIO2 (pads / memory cards, 0x1F808200..0x1F80828F) and legacy SIO0 (0x1F801040..).
//!
//! Device byte 0x01 selects a DualShock (`pad.rs`), 0x81 a memory card (`mcd.rs`). Port 0
//! has a digital pad by default (the DualShock 2 protocol incl. analog mode is complete on
//! both ports; port 1 is unconnected until `pads[1].connected` is set); both card slots are
//! empty until a card is inserted.

use super::intc::INT_SIO2;
use super::mcd::MemCard;
use super::pad::Pad;
use crate::bus::Bus;
use crate::scheduler::Event;
use std::collections::VecDeque;

const EV_DONE: u8 = 0;
/// EE cycles until the "transfer complete" interrupt.
const XFER_DELAY: u64 = 2048;

pub const RECV1_OK: u32 = 0x1100;
pub const RECV1_NONE: u32 = 0x1D100;
/// RECV1 bits set when any packet of a transfer got no answer (besides its per-packet bit).
const RECV1_ERR: u32 = 0xC000;

/// RECV1 after a transfer of `n` packets, `failed` = bit mask of the unanswered packets.
/// Bit 16 + n flags packet n; bit 13 (a fatal transfer error for PADMAN) is never set.
/// A single packet to an empty port gives the familiar 0x1D100.
fn recv1_value(n: usize, failed: u32) -> u32 {
    if n == 0 {
        return RECV1_NONE;
    }
    if failed == 0 {
        RECV1_OK
    } else {
        RECV1_OK | RECV1_ERR | (failed & 0xFFFF) << 16
    }
}

pub struct Sio2 {
    pub send3: [u32; 16],
    pub send1: [u32; 4],
    pub send2: [u32; 4],
    pub fifo_in: VecDeque<u8>,
    pub fifo_out: VecDeque<u8>,
    pub ctrl: u32,
    pub recv1: u32,
    pub recv2: u32,
    pub recv3: u32,
    pub istat: u32,
    /// Controllers on port 0 / 1.
    pub pads: [Pad; 2],
    /// Memory cards in slot 0 / 1.
    pub cards: [Option<Box<MemCard>>; 2],
    /// Record every card / pad transfer in `trace` (diagnostics).
    /// Reply DMA armed before the data existed: (IOP RAM address, length).
    /// Length of the last command DMA (bytes).
    pub dma_in_len: usize,
    pub pending_out: Option<(u32, usize)>,
    pub trace_on: bool,
    pub trace: Vec<String>,
    /// Legacy SIO0 mode / ctrl / baud.
    pub sio0: [u16; 4],
}

impl Default for Sio2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sio2 {
    pub fn new() -> Self {
        Self {
            send3: [0; 16],
            send1: [0; 4],
            send2: [0; 4],
            fifo_in: VecDeque::new(),
            fifo_out: VecDeque::new(),
            ctrl: 0,
            recv1: RECV1_NONE,
            recv2: 0xF,
            recv3: 0,
            istat: 0,
            pads: [Pad::new(true), Pad::new(false)],
            cards: [None, None],
            dma_in_len: 0,
            pending_out: None,
            trace_on: false,
            trace: Vec::new(),
            sio0: [0; 4],
        }
    }

    /// Analog stick state of pad 0 (0..255, 128 = centre).
    pub fn set_analog(&mut self, lx: u8, ly: u8, rx: u8, ry: u8) {
        let p = &mut self.pads[0];
        p.lx = lx;
        p.ly = ly;
        p.rx = rx;
        p.ry = ry;
    }
}

fn process(bus: &mut Bus) {
    let buttons = bus.pad_buttons;
    let s = &mut bus.iop.sio2;
    // Bit 16 + n of RECV1 flags packet n as unanswered (no device); PADMAN checks each
    // packet of a multi-port transfer by its own bit.
    let mut failed: u32 = 0;
    // The BIOS DMAs one fixed-size block per packet (e.g. 144 bytes) although a packet
    // only uses its first TX bytes: with block input the packets start at block borders.
    let n_packets = s.send3.iter().take_while(|&&v| v != 0).count();
    let stride = if n_packets > 0 && s.dma_in_len > 0 && s.dma_in_len % n_packets == 0 { s.dma_in_len / n_packets } else { 0 };
    let block_in: Vec<u8> = if stride > 0 { s.fifo_in.drain(..).collect() } else { Vec::new() };
    let mut replies: Vec<Vec<u8>> = Vec::new();
    if s.trace_on && s.trace.len() < 200_000 {
        let now = bus.sched.now();
        let s3: Vec<String> = s.send3[..n_packets].iter().map(|v| format!("{v:08x}")).collect();
        s.trace.push(format!(
            "xfer t={now} ctrl {:08x} send3 [{}] send1 {:08x?} send2 {:08x?} fifo {} dma {}",
            s.ctrl,
            s3.join(" "),
            s.send1,
            s.send2,
            s.fifo_in.len() + block_in.len(),
            s.dma_in_len
        ));
    }
    s.dma_in_len = 0;
    for i in 0..16 {
        let s3 = s.send3[i];
        if s3 == 0 {
            break;
        }
        let port = (s3 & 3) as usize;
        let tx = ((s3 >> 8) & 0x1FF) as usize;
        let rx = ((s3 >> 18) & 0x1FF) as usize;
        let len = if tx == 0 { rx } else { tx };
        let input: Vec<u8> = if stride > 0 {
            (0..len).map(|k| block_in.get(i * stride + k).copied().unwrap_or(0)).collect()
        } else {
            (0..len).map(|_| s.fifo_in.pop_front().unwrap_or(0)).collect()
        };
        let mut present = false;
        let mut reply = vec![0xFF; len];
        match input.first() {
            Some(0x01) if port < 2 && s.pads[port].connected => {
                let b = if port == 0 { buttons } else { 0 };
                reply = s.pads[port].transfer(&input, b);
                present = true;
            }
            Some(0x81) => {
                let port = port & 1; // card slots appear as SIO2 ports 2 and 3 (the BIOS)
                if let Some(card) = s.cards[port].as_mut() {
                    reply = card.transfer(&input, if rx > 0 { rx.max(len) } else { len });
                    reply.resize(len, 0xFF);
                    present = true;
                }
            }
            _ => {}
        }
        if s.trace_on && s.trace.len() < 200_000 {
            let n = input.len().min(24);
            s.trace.push(format!(
                "p{port} tx{tx} rx{rx} {} in={:02x?}{} out={:02x?}{}",
                if present { "ok" } else { "--" },
                &input[..n],
                if input.len() > n { ".." } else { "" },
                &reply[..reply.len().min(24)],
                if reply.len() > 24 { ".." } else { "" }
            ));
        }
        if !present {
            failed |= 1 << i;
        }
        replies.push(reply);
    }
    s.recv1 = recv1_value(n_packets, failed);
    s.recv2 = 0xF;
    s.recv3 = 0;
    match s.pending_out.take() {
        Some((madr, len)) => {
            // reply DMA was armed before the transfer: store each reply at its block
            let out_stride = if stride > 0 { stride } else if n_packets > 0 { len / n_packets } else { 0 };
            for (i, r) in replies.iter().enumerate() {
                let mut a = (madr as usize + i * out_stride) & 0x1F_FFFF;
                for b in r {
                    bus.iop.ram[a] = *b;
                    a = (a + 1) & 0x1F_FFFF;
                }
            }
        }
        None => {
            for r in replies {
                s.fifo_out.extend(r);
            }
        }
    }
}

fn reg_read(bus: &mut Bus, off: u32, size: u32) -> u32 {
    let s = &mut bus.iop.sio2;
    if off == 0x264 {
        let mut v = 0u32;
        for i in 0..size {
            v |= (s.fifo_out.pop_front().unwrap_or(0xFF) as u32) << (8 * i);
        }
        return v;
    }
    let base = off & !3;
    let v = match base {
        0x200..=0x23F => s.send3[((base - 0x200) / 4) as usize],
        0x240..=0x24F => s.send1[((base - 0x240) / 4) as usize],
        0x250..=0x25F => s.send2[((base - 0x250) / 4) as usize],
        0x268 => s.ctrl,
        0x26C => s.recv1,
        0x270 => s.recv2,
        0x274 => s.recv3,
        0x280 => s.istat,
        _ => 0,
    };
    match size {
        4 => v,
        2 => (v >> ((off & 2) * 8)) & 0xFFFF,
        _ => (v >> ((off & 3) * 8)) & 0xFF,
    }
}

/// `size` is 1, 2 or 4 bytes.
pub fn read(bus: &mut Bus, addr: u32, size: u32) -> u32 {
    let a = addr & 0x1FFF_FFFF;
    if (0x1F80_1040..0x1F80_1060).contains(&a) {
        let o = a - 0x1F80_1040;
        return match o & !3 {
            0x0 => 0xFFFF_FFFF >> (32 - 8 * size.min(4)), // data: nothing connected
            0x4 => 0x5,                                   // TX ready (bit0) + TX empty (bit2)
            0x8 => match o & 0xE {
                0x8 => bus.iop.sio2.sio0[0] as u32,
                0xA => bus.iop.sio2.sio0[1] as u32,
                _ => 0,
            },
            0xC => match o & 0xE {
                0xE => bus.iop.sio2.sio0[3] as u32,
                _ => 0,
            },
            _ => 0,
        };
    }
    if (0x1F80_8200..0x1F80_8290).contains(&a) {
        return reg_read(bus, a - 0x1F80_8000, size);
    }
    0
}

pub fn write(bus: &mut Bus, addr: u32, val: u32, size: u32) {
    let a = addr & 0x1FFF_FFFF;
    if (0x1F80_1040..0x1F80_1060).contains(&a) {
        let o = a - 0x1F80_1040;
        let s = &mut bus.iop.sio2;
        match o {
            0x8 => s.sio0[0] = val as u16,
            0xA => s.sio0[1] = val as u16,
            0xE => s.sio0[3] = val as u16,
            _ => {}
        }
        return;
    }
    if !(0x1F80_8200..0x1F80_8290).contains(&a) {
        return;
    }
    let off = a - 0x1F80_8000;
    let s = &mut bus.iop.sio2;
    match off {
        0x260 => {
            for i in 0..size.min(4) {
                s.fifo_in.push_back((val >> (8 * i)) as u8);
            }
        }
        0x268 => {
            if val & 0xC != 0 {
                s.fifo_in.clear();
                s.fifo_out.clear();
            }
            s.ctrl = val & !0xD;
            if val & 1 != 0 {
                process(bus);
                bus.sched.schedule(Event::Sio2(EV_DONE), XFER_DELAY);
            }
        }
        0x280 => s.istat &= !val,
        0x200..=0x25F => {
            let base = off & !3;
            let sh = match size {
                4 => 0,
                2 => (off & 2) * 8,
                _ => (off & 3) * 8,
            };
            let mask = match size {
                4 => 0xFFFF_FFFFu32,
                2 => 0xFFFF,
                _ => 0xFF,
            };
            let slot: &mut u32 = match base {
                0x200..=0x23F => &mut s.send3[((base - 0x200) / 4) as usize],
                0x240..=0x24F => &mut s.send1[((base - 0x240) / 4) as usize],
                _ => &mut s.send2[((base - 0x250) / 4) as usize],
            };
            *slot = (*slot & !(mask << sh)) | ((val & mask) << sh);
        }
        _ => {}
    }
}

/// IOP DMA channel 11 (RAM -> SIO2 command FIFO).
pub fn dma_in(bus: &mut Bus, data: &[u8]) {
    if bus.iop.sio2.trace_on { let n = data.len(); bus.iop.sio2.trace.push(format!("dma_in len {n}")); }
    bus.iop.sio2.fifo_in.extend(data.iter().copied());
    bus.iop.sio2.dma_in_len = data.len();
}

/// IOP DMA channel 12 (SIO2 response FIFO -> RAM).
/// The BIOS arms the reply DMA before it starts the transfer. If the reply is not there yet
/// the request is remembered and `process` stores the reply at `madr` when it exists.
pub fn dma_out(bus: &mut Bus, madr: u32, len: usize) -> Vec<u8> {
    let s = &mut bus.iop.sio2;
    if s.trace_on {
        let n = s.fifo_out.len();
        s.trace.push(format!("dma_out len {len} avail {n}"));
    }
    s.pending_out = if s.fifo_out.is_empty() { Some((madr, len)) } else { None };
    (0..len).map(|_| s.fifo_out.pop_front().unwrap_or(0xFF)).collect()
}

/// `Event::Sio2(id)` fired: transfer complete.
pub fn on_event(bus: &mut Bus, id: u8) {
    if id == EV_DONE {
        bus.iop.sio2.istat |= 1;
        bus.iop.intc.raise(INT_SIO2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(bus: &mut Bus, port: u32, bytes: &[u8]) -> Vec<u8> {
        write(bus, 0x1F80_8268, 0xC, 4);
        write(bus, 0x1F80_8200, port | ((bytes.len() as u32) << 8), 4);
        write(bus, 0x1F80_8204, 0, 4);
        dma_in(bus, bytes);
        write(bus, 0x1F80_8268, 1, 4);
        dma_out(bus, 0x1000, bytes.len())
    }

    #[test]
    fn pad_read_active_low() {
        let mut bus = Bus::new();
        bus.pad_buttons = (1 << 3) | (1 << 14); // Start + Cross
        let r = run(&mut bus, 0, &[0x01, 0x42, 0, 0, 0]);
        assert_eq!(r, vec![0xFF, 0x41, 0x5A, 0xF7, 0xBF]);
        assert_eq!(read(&mut bus, 0x1F80_826C, 4), RECV1_OK);
        assert_eq!(read(&mut bus, 0x1F80_8270, 4), 0xF);
        bus.sched.advance(XFER_DELAY);
        let (_, ev) = bus.sched.pop_due().unwrap();
        assert_eq!(ev, Event::Sio2(EV_DONE));
        on_event(&mut bus, EV_DONE);
        assert_ne!(bus.iop.intc.stat & (1 << INT_SIO2), 0);
    }

    /// One transfer polling both ports (the early PADMAN does this): RECV1 flags only the
    /// unanswered packet (bit 16 + index), so the pad on port 0 is not taken as missing.
    #[test]
    fn recv1_flags_each_unanswered_packet() {
        let mut bus = Bus::new();
        bus.pad_buttons = BTN_TEST;
        write(&mut bus, 0x1F80_8268, 0xC, 4);
        write(&mut bus, 0x1F80_8200, 0x0014_0540, 4); // port 0, 5 bytes
        write(&mut bus, 0x1F80_8204, 0x0014_0541, 4); // port 1, 5 bytes
        write(&mut bus, 0x1F80_8208, 0, 4);
        for b in [0x01, 0x42, 0, 0, 0, 0x01, 0x42, 0, 0, 0] {
            write(&mut bus, 0x1F80_8260, b, 1);
        }
        write(&mut bus, 0x1F80_8268, 1, 4);
        let recv1 = read(&mut bus, 0x1F80_826C, 4);
        assert_eq!(recv1 & (1 << 16), 0, "port 0 answered");
        assert_ne!(recv1 & (1 << 17), 0, "port 1 is empty");
        assert_eq!(recv1 & (1 << 13), 0);
        let r: Vec<u32> = (0..10).map(|_| read(&mut bus, 0x1F80_8264, 1)).collect();
        assert_eq!(r[..5], [0xFF, 0x41, 0x5A, 0xFF, 0xBF]);
        assert_eq!(r[5..], [0xFF; 5]);
        // both answered / both missing
        assert_eq!(recv1_value(2, 0), RECV1_OK);
        assert_eq!(recv1_value(1, 1), RECV1_NONE);
        assert_eq!(recv1_value(2, 3), RECV1_OK | RECV1_ERR | 0x3_0000);
    }
    const BTN_TEST: u16 = 1 << 14; // Cross

    /// 0x41 reports the reply-byte mask only in analog mode; 0x40 answers there too.
    #[test]
    fn query_mask_depends_on_mode() {
        let mut bus = Bus::new();
        run(&mut bus, 0, &[0x01, 0x43, 0, 1, 0]);
        let r = run(&mut bus, 0, &[0x01, 0x41, 0, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A]);
        assert_eq!(r, vec![0xFF, 0xF3, 0x5A, 0, 0, 0, 0, 0, 0]);
        run(&mut bus, 0, &[0x01, 0x44, 0, 1, 3, 0, 0, 0, 0]);
        let r = run(&mut bus, 0, &[0x01, 0x41, 0, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A]);
        assert_eq!(r, vec![0xFF, 0xF3, 0x5A, 0xFF, 0xFF, 0x03, 0x00, 0x00, 0x5A]);
        let r = run(&mut bus, 0, &[0x01, 0x40, 0, 0, 2, 0, 0, 0, 0]);
        assert_eq!(r, vec![0xFF, 0xF3, 0x5A, 0x00, 0x00, 0x02, 0x00, 0x00, 0x5A]);
    }

    #[test]
    fn config_mode() {
        let mut bus = Bus::new();
        let r = run(&mut bus, 0, &[0x01, 0x43, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(r[1], 0x41);
        let r = run(&mut bus, 0, &[0x01, 0x45, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(r[..4], [0xFF, 0xF3, 0x5A, 0x03]);
        run(&mut bus, 0, &[0x01, 0x43, 0, 0, 0, 0, 0, 0, 0]);
        let r = run(&mut bus, 0, &[0x01, 0x42, 0, 0, 0]);
        assert_eq!(r[1], 0x41);
    }

    #[test]
    fn not_connected_and_reset() {
        let mut bus = Bus::new();
        assert_eq!(run(&mut bus, 1, &[0x01, 0x42, 0, 0, 0]), vec![0xFF; 5]);
        assert_eq!(read(&mut bus, 0x1F80_826C, 4), RECV1_NONE);
        assert_eq!(run(&mut bus, 0, &[0x81, 0x11, 0, 0]), vec![0xFF; 4]);
        assert_eq!(read(&mut bus, 0x1F80_826C, 4), RECV1_NONE);
        dma_in(&mut bus, &[1, 2, 3]);
        write(&mut bus, 0x1F80_8268, 0x4, 4);
        assert!(bus.iop.sio2.fifo_in.is_empty());
        write(&mut bus, 0x1F80_8260, 0x55, 1);
        assert_eq!(bus.iop.sio2.fifo_in.len(), 1);
        assert_eq!(read(&mut bus, 0x1F80_1044, 4) & 5, 5);
        assert_eq!(read(&mut bus, 0x1F80_1040, 1), 0xFF);
    }

    #[test]
    fn libpad_init_sequence_enables_analog_and_pressure() {
        let mut bus = Bus::new();
        bus.pad_buttons = 1 << 14; // Cross
        bus.iop.sio2.set_analog(10, 20, 30, 40);
        // enter config, query model, set analog + lock, vibration map, pressure mask, exit
        run(&mut bus, 0, &[0x01, 0x43, 0, 1, 0, 0, 0, 0, 0]);
        let r = run(&mut bus, 0, &[0x01, 0x45, 0, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A]);
        assert_eq!(r, vec![0xFF, 0xF3, 0x5A, 3, 2, 0, 2, 1, 0]);
        run(&mut bus, 0, &[0x01, 0x44, 0, 1, 3, 0, 0, 0, 0]);
        let r = run(&mut bus, 0, &[0x01, 0x4D, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(r[3..], [0, 1, 0xFF, 0xFF, 0xFF, 0xFF]);
        let r = run(&mut bus, 0, &[0x01, 0x4F, 0, 0xFF, 0xFF, 3, 0, 0, 0]);
        assert_eq!(r[1], 0xF3);
        run(&mut bus, 0, &[0x01, 0x43, 0, 0, 0, 0, 0, 0, 0]);
        // 0x79 poll: 18 data bytes, sticks rx ry lx ly, pressure from the digital state
        let mut cmd = vec![0x01, 0x42, 0, 0x01, 0xFF];
        cmd.resize(21, 0);
        let r = run(&mut bus, 0, &cmd);
        assert_eq!(&r[..3], &[0xFF, 0x79, 0x5A]);
        assert_eq!(&r[3..5], &[0xFF, 0xBF]);
        assert_eq!(&r[5..9], &[30, 40, 10, 20]);
        assert_eq!(r[9 + 6], 0xFF); // cross pressure
        assert_eq!(r[9 + 4], 0x00); // triangle pressure
        // vibration: small motor on, large motor 0xFF
        assert_eq!(bus.iop.sio2.pads[0].rumble, [0xFF, 0xFF]);
    }

    #[test]
    fn analog_mode_without_pressure_and_port1() {
        let mut bus = Bus::new();
        run(&mut bus, 0, &[0x01, 0x43, 0, 1, 0, 0, 0, 0, 0]);
        run(&mut bus, 0, &[0x01, 0x44, 0, 1, 0, 0, 0, 0, 0]);
        run(&mut bus, 0, &[0x01, 0x43, 0, 0, 0, 0, 0, 0, 0]);
        let r = run(&mut bus, 0, &[0x01, 0x42, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(r[1], 0x73);
        assert_eq!(&r[5..9], &[0x80; 4]);
        // port 1 is unconnected until enabled
        assert_eq!(run(&mut bus, 1, &[0x01, 0x42, 0, 0, 0]), vec![0xFF; 5]);
        bus.iop.sio2.pads[1].connected = true;
        assert_eq!(run(&mut bus, 1, &[0x01, 0x42, 0, 0, 0])[1], 0x41);
    }

    #[test]
    fn memory_card_via_sio2_ports() {
        let mut bus = Bus::new();
        // no card: not present
        assert_eq!(run(&mut bus, 2, &[0x81, 0x11, 0, 0]), vec![0xFF; 4]);
        assert_eq!(read(&mut bus, 0x1F80_826C, 4), RECV1_NONE);
        bus.iop.sio2.cards[0] = Some(Box::new(MemCard::new_formatted()));
        // card slots 0/1 appear as SIO2 ports 2/3
        assert_eq!(run(&mut bus, 2, &[0x81, 0x11, 0, 0]), vec![0xFF, 0, 0x2B, 0x55]);
        assert_eq!(read(&mut bus, 0x1F80_826C, 4), RECV1_OK);
        assert_eq!(run(&mut bus, 3, &[0x81, 0x11, 0, 0]), vec![0xFF; 4]);
    }
}
