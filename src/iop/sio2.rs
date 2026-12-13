//! SIO2 (pads / memory cards, 0x1F808200..0x1F80828F) and legacy SIO0 (0x1F801040..).
//! Port 0 has a digital pad (DualShock protocol); everything else is not connected.

use super::intc::INT_SIO2;
use crate::bus::Bus;
use crate::scheduler::Event;
use std::collections::VecDeque;

const EV_DONE: u8 = 0;
/// EE cycles until the "transfer complete" interrupt.
const XFER_DELAY: u64 = 2048;

pub const RECV1_OK: u32 = 0x1100;
pub const RECV1_NONE: u32 = 0x1D100;

#[derive(Default)]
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
    /// Pad 0 in config (escape) mode.
    pub pad_config: bool,
    /// Legacy SIO0 mode / ctrl / baud.
    pub sio0: [u16; 4],
}

impl Sio2 {
    pub fn new() -> Self {
        Self { recv1: RECV1_NONE, recv2: 0xF, ..Default::default() }
    }
}

/// Build the pad reply to `input` (reply has the same length).
fn pad_reply(s: &mut Sio2, input: &[u8], buttons: u16) -> Vec<u8> {
    let len = input.len();
    let cmd = input.get(1).copied().unwrap_or(0);
    let p = input.get(3).copied().unwrap_or(0);
    let id: u8 = if s.pad_config { 0xF3 } else { 0x41 };
    let b = !buttons;
    let (data, filler): (Vec<u8>, u8) = match cmd {
        0x42 => (vec![b as u8, (b >> 8) as u8], 0xFF),
        0x43 => {
            let d = if s.pad_config { vec![0; 6] } else { vec![b as u8, (b >> 8) as u8] };
            s.pad_config = p == 1;
            (d, 0)
        }
        0x44 => (vec![0; 6], 0),
        0x45 => (vec![0x03, 0x02, 0x00, 0x02, 0x01, 0x00], 0),
        0x46 => {
            if p == 0 {
                (vec![0x00, 0x00, 0x01, 0x02, 0x00, 0x0A], 0)
            } else {
                (vec![0x00, 0x00, 0x01, 0x01, 0x01, 0x14], 0)
            }
        }
        0x47 => (vec![0x00, 0x00, 0x02, 0x00, 0x01, 0x00], 0),
        0x4C => (vec![0x00, 0x00, 0x00, if p == 0 { 0x04 } else { 0x07 }, 0x00, 0x00], 0),
        0x4D => (vec![0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF], 0xFF),
        0x4F => (vec![0x00, 0x00, 0x00, 0x00, 0x5A, 0x00], 0),
        _ => (vec![0; 6], 0), // 0x40, 0x41, unknown
    };
    let mut out = vec![filler; len];
    let hdr = [0xFF, id, 0x5A];
    for (i, v) in hdr.iter().chain(data.iter()).enumerate() {
        if i < len {
            out[i] = *v;
        }
    }
    out
}

fn process(bus: &mut Bus) {
    let buttons = bus.pad_buttons;
    let s = &mut bus.iop.sio2;
    let mut recv1 = RECV1_NONE;
    for i in 0..16 {
        let s3 = s.send3[i];
        if s3 == 0 {
            break;
        }
        let port = s3 & 3;
        let mut len = ((s3 >> 8) & 0x1FF) as usize;
        if len == 0 {
            len = ((s3 >> 18) & 0x1FF) as usize;
        }
        let input: Vec<u8> = (0..len).map(|_| s.fifo_in.pop_front().unwrap_or(0)).collect();
        let (reply, present) = match input.first() {
            Some(0x01) if port == 0 => (pad_reply(s, &input, buttons), true),
            _ => (vec![0xFF; len], false),
        };
        recv1 = if present { RECV1_OK } else { RECV1_NONE };
        s.fifo_out.extend(reply);
    }
    s.recv1 = recv1;
    s.recv2 = 0xF;
    s.recv3 = 0;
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
    bus.iop.sio2.fifo_in.extend(data.iter().copied());
}

/// IOP DMA channel 12 (SIO2 response FIFO -> RAM).
pub fn dma_out(bus: &mut Bus, len: usize) -> Vec<u8> {
    let s = &mut bus.iop.sio2;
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
        dma_out(bus, bytes.len())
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
}
