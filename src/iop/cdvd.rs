//! CDVD drive (0x1F402004..0x1F40203F, byte registers). No-disc implementation.
//!
//! N commands (0x04) complete after ~1 ms via `Event::Cdvd(EV_NCMD_DONE)`; S commands
//! (0x16) complete immediately and queue their result bytes in a FIFO read at 0x18.
//! A disc image can be plugged into `disc` / `sector_size` later.

use super::intc::INT_CDVD;
use crate::bus::Bus;
use crate::scheduler::Event;

pub const EV_NCMD_DONE: u8 = 0;
/// ~1 ms in EE cycles.
const NCMD_DELAY: u64 = 294_912;

pub const NVRAM_SIZE: usize = 1024;

/// N status bits.
const NSTAT_READY: u8 = 0x40;
const NSTAT_BUSY: u8 = 0x80;
/// Interrupt status bits.
pub const INTR_DATA_READY: u8 = 0x01;
pub const INTR_COMPLETE: u8 = 0x02;

pub struct Cdvd {
    pub n_cmd: u8,
    pub n_params: Vec<u8>,
    pub n_busy: bool,
    pub error: u8,
    pub intr_stat: u8,
    /// 0x0A drive status.
    pub status: u8,
    /// 0x0B sticky status.
    pub tray_state: u8,
    /// 0x0F disc type (0 = no disc).
    pub disc_type: u8,
    pub s_cmd: u8,
    pub s_params: Vec<u8>,
    pub s_result: std::collections::VecDeque<u8>,
    pub nvram: Vec<u8>,
    /// Backing storage for the key / xor / misc registers (indexed by low byte of address).
    pub regs: [u8; 0x40],
    /// Future: disc image bytes and its sector size (2048 / 2352 / 2340).
    pub disc: Option<Vec<u8>>,
    pub sector_size: usize,
    unknown_seen: [bool; 256],
    /// Config access state (S-commands 0x40..0x43).
    pub cfg_write: bool,
    pub cfg_area: u8,
    pub cfg_index: usize,
}

impl Default for Cdvd {
    fn default() -> Self {
        Self {
            n_cmd: 0,
            n_params: Vec::new(),
            n_busy: false,
            error: 0,
            intr_stat: 0,
            status: 0x0A,
            tray_state: 0x04,
            disc_type: 0,
            s_cmd: 0,
            s_params: Vec::new(),
            s_result: Default::default(),
            nvram: default_nvram(),
            regs: [0; 0x40],
            disc: None,
            sector_size: 2048,
            unknown_seen: [false; 256],
            cfg_write: false,
            cfg_area: 0,
            cfg_index: 0,
        }
    }
}

impl Cdvd {
    pub fn new() -> Self {
        Self::default()
    }
}

fn bcd(v: u8) -> u8 {
    ((v / 10) << 4) | (v % 10)
}

pub fn read8(bus: &mut Bus, addr: u32) -> u8 {
    let c = &mut bus.iop.cdvd;
    let off = (addr & 0xFF) as usize;
    match off {
        0x04 => c.n_cmd,
        0x05 => {
            if c.n_busy {
                NSTAT_BUSY
            } else {
                NSTAT_READY
            }
        }
        0x06 => c.error,
        0x07 => 0,
        0x08 => c.intr_stat,
        0x0A => c.status,
        0x0B => c.tray_state,
        0x0F => c.disc_type,
        0x16 => c.s_cmd,
        0x17 => {
            if c.s_result.is_empty() {
                0x40
            } else {
                0
            }
        }
        0x18 => c.s_result.pop_front().unwrap_or(0),
        o if o < 0x40 => c.regs[o],
        _ => 0,
    }
}

pub fn write8(bus: &mut Bus, addr: u32, val: u8) {
    let off = (addr & 0xFF) as usize;
    match off {
        0x04 => start_ncmd(bus, val),
        0x05 => bus.iop.cdvd.n_params.push(val),
        0x07 => {
            // Break: abort the pending command and complete it.
            let c = &mut bus.iop.cdvd;
            if c.n_busy {
                bus.sched.cancel(Event::Cdvd(EV_NCMD_DONE));
                c.n_busy = false;
                c.intr_stat |= INTR_COMPLETE;
                bus.iop.intc.raise(INT_CDVD);
            }
        }
        0x08 => bus.iop.cdvd.intr_stat &= !val,
        0x16 => start_scmd(bus, val),
        0x17 => bus.iop.cdvd.s_params.push(val),
        o if o < 0x40 => bus.iop.cdvd.regs[o] = val,
        _ => {}
    }
}

fn start_ncmd(bus: &mut Bus, cmd: u8) {
    let c = &mut bus.iop.cdvd;
    c.n_cmd = cmd;
    c.n_params.clear();
    c.error = 0;
    match cmd {
        // Reads / seeks without a disc fail: report an error code.
        0x05 | 0x06 | 0x08 | 0x09 | 0x0C | 0x0E | 0x0F => {
            if c.disc.is_none() {
                c.error = 0x20; // guessed: "no disc"/not-ready style error
            }
        }
        _ => {}
    }
    c.n_busy = true;
    bus.sched.schedule(Event::Cdvd(EV_NCMD_DONE), NCMD_DELAY);
}

fn push_unknown(bus: &mut Bus, cmd: u8) {
    let c = &mut bus.iop.cdvd;
    if !c.unknown_seen[cmd as usize] {
        c.unknown_seen[cmd as usize] = true;
        let msg = format!("[cdvd] unknown S-cmd 0x{:02X}\n", cmd);
        bus.iop.tty.extend_from_slice(msg.as_bytes());
    }
}

/// NVRAM layout for BIOS v1.70+ (PCSX2 `nvmlayouts[1]`).
const NVM_CONFIG0: usize = 0x270;
const NVM_CONFIG1: usize = 0x2B0;
const NVM_CONFIG2: usize = 0x200;
const NVM_CONSOLE_ID: usize = 0x1C8;
const NVM_ILINK_ID: usize = 0x1E0;
const NVM_MODEL_NUM: usize = 0x1B0;
const NVM_REGPARAMS: usize = 0x180;
const NVM_MAC: usize = 0x198;

/// Mechacon version reported by S-command 0x03:0x00 (PCSX2 default `mecha.ver`).
const MECHA_VER: [u8; 4] = [0x03, 0x06, 0x02, 0x00];

/// Fresh NVRAM: zeroed except a dummy i.LINK ID (as PCSX2 creates it).
fn default_nvram() -> Vec<u8> {
    let mut n = vec![0u8; NVRAM_SIZE];
    n[NVM_ILINK_ID..NVM_ILINK_ID + 8].copy_from_slice(&[0x00, 0xAC, 0xFF, 0xFF, 0xFF, 0xFF, 0xB9, 0x86]);
    n
}

fn nvm(c: &Cdvd, off: usize, len: usize) -> Vec<u8> {
    (0..len).map(|i| c.nvram.get(off + i).copied().unwrap_or(0)).collect()
}

fn config_base(c: &Cdvd) -> Option<usize> {
    let (area, blocks) = match c.cfg_area {
        0 => (NVM_CONFIG0, 4),
        1 => (NVM_CONFIG1, 2),
        _ => (NVM_CONFIG2, 7),
    };
    (c.cfg_index < blocks).then(|| area + c.cfg_index * 16)
}

/// S commands, result sizes and contents follow PCSX2 (`cdvdWrite16`).
fn start_scmd(bus: &mut Bus, cmd: u8) {
    let p = std::mem::take(&mut bus.iop.cdvd.s_params);
    let arg = |i: usize| p.get(i).copied().unwrap_or(0);
    let c = &mut bus.iop.cdvd;
    c.s_cmd = cmd;
    c.s_result.clear();
    let mut res: Vec<u8> = Vec::new();
    let mut unknown = false;
    match cmd {
        0x01 => res.push(0),             // GetDiscType
        0x02 => res.extend([0u8; 11]),   // ReadSubQ
        0x03 => match arg(0) {
            0x00 => res.extend(MECHA_VER),
            0x30 => res.extend([c.status, 0]),
            0x44 => {
                let id: Vec<u8> = (1..9).map(arg).collect();
                c.nvram[NVM_CONSOLE_ID..NVM_CONSOLE_ID + 8].copy_from_slice(&id);
                res.push(0);
            }
            0x45 => {
                res.push(0);
                res.extend(nvm(c, NVM_CONSOLE_ID, 8));
            }
            0xFD => res.extend([0, 0x04, 0x12, 0x10, 0x01, 0x30]), // ReadRenewalDate
            _ => res.push(0x80),
        },
        0x05 => res.push(0), // TrayReqState
        0x06 => res.push(0), // TrayCtrl
        0x08 => {
            // ReadRTC: 0, sec, min, hour, 0, day, month, year (BCD). Fixed 2004-01-01 00:00:00.
            res.extend([0, bcd(0), bcd(0), bcd(0), 0, bcd(1), bcd(1), bcd(4)]);
        }
        0x0A => {
            // ReadNVM (2:3): word address, bytes returned swapped.
            let a = ((arg(0) as usize) << 8) | arg(1) as usize;
            if a < 512 {
                res.extend([0, c.nvram[a * 2 + 1], c.nvram[a * 2]]);
            } else {
                res.push(0xFF);
            }
        }
        0x0B => {
            let a = ((arg(0) as usize) << 8) | arg(1) as usize;
            if a < 512 {
                c.nvram[a * 2] = arg(3);
                c.nvram[a * 2 + 1] = arg(2);
                res.push(0);
            } else {
                res.push(0xFF);
            }
        }
        0x12 => {
            res.push(0);
            res.extend(nvm(c, NVM_ILINK_ID, 8));
        }
        0x13 => {
            let id: Vec<u8> = (0..8).map(arg).collect();
            c.nvram[NVM_ILINK_ID..NVM_ILINK_ID + 8].copy_from_slice(&id);
            res.push(0);
        }
        0x15 => res.push(5), // ForbidDVDP
        0x17 => {
            // ReadModelNumber (1:9)
            res.push(0);
            res.extend(nvm(c, NVM_MODEL_NUM + arg(0) as usize, 8));
        }
        0x18 => {
            let off = NVM_MODEL_NUM + arg(0) as usize;
            for i in 0..8 {
                if let Some(b) = c.nvram.get_mut(off + i) {
                    *b = arg(1 + i);
                }
            }
            res.push(0);
        }
        0x1A => res.push(1), // BootCertify: success
        0x1E => res.extend([0x00, 0x14, 0x00, 0x00, 0x00]), // Remote2Read
        0x20 => res.extend([0x00, 0x14, 0x00]),             // Remote2_6
        0x22 => res.extend([0u8; 10]),                      // ReadWakeUpTime
        0x26 => res.extend([0u8; 3]),
        0x27 => res.extend([0u8; 13]), // GetPS1BootParam
        0x2E => res.extend([0u8; 2]),  // GetMediumRemoval
        0x36 => {
            // ReadRegionParams (0:15): [0, 1 << mecha major, 0, regparams[8], 0...]
            res.extend([0, 1 << MECHA_VER[0], 0]);
            res.extend(nvm(c, NVM_REGPARAMS, 8));
            res.extend([0u8; 4]);
        }
        0x37 => {
            res.push(0);
            res.extend(nvm(c, NVM_MAC, 8));
        }
        0x40 => {
            // OpenConfig (3:1): read/write, area, block count.
            c.cfg_write = arg(0) != 0;
            c.cfg_area = arg(1);
            c.cfg_index = 0;
            res.push(0);
        }
        0x41 => {
            // ReadConfig (0:16)
            let r = match config_base(c) {
                Some(b) => nvm(c, b, 16),
                None => vec![0; 16],
            };
            c.cfg_index += 1;
            res.extend(r);
        }
        0x42 => {
            // WriteConfig (16:1)
            if let Some(b) = config_base(c) {
                for i in 0..16 {
                    c.nvram[b + i] = arg(i);
                }
            }
            c.cfg_index += 1;
            res.push(0);
        }
        0x43 => res.push(0), // CloseConfig
        // Single-byte "ok" commands (various setters / controls).
        0x09 | 0x0C | 0x0F | 0x14 | 0x16 | 0x19 | 0x1B | 0x1C | 0x1D | 0x1F | 0x21 | 0x24
        | 0x28 | 0x29 | 0x2A | 0x2B | 0x2C | 0x2D | 0x2F | 0x38 | 0x3E => res.push(0),
        _ => {
            unknown = true;
            res.push(0);
        }
    }
    c.s_result.extend(res);
    if unknown {
        push_unknown(bus, cmd);
    }
}

/// IOP DMA channel 3 (CDVD -> RAM): produce up to `len` bytes of sector data.
/// No disc: always empty.
pub fn dma_read(_bus: &mut Bus, _len: usize) -> Vec<u8> {
    Vec::new()
}

/// `Event::Cdvd(id)` fired.
pub fn on_event(bus: &mut Bus, id: u8) {
    if id == EV_NCMD_DONE {
        let c = &mut bus.iop.cdvd;
        c.n_busy = false;
        c.intr_stat |= INTR_COMPLETE;
        bus.iop.intc.raise(INT_CDVD);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scmd(bus: &mut Bus, cmd: u8, params: &[u8]) -> Vec<u8> {
        for &p in params {
            write8(bus, 0x1F40_2017, p);
        }
        write8(bus, 0x1F40_2016, cmd);
        let mut out = Vec::new();
        while read8(bus, 0x1F40_2017) & 0x40 == 0 {
            out.push(read8(bus, 0x1F40_2018));
        }
        out
    }

    #[test]
    fn mechacon_version() {
        let mut bus = Bus::new();
        assert_eq!(scmd(&mut bus, 0x03, &[0x00]), vec![0x03, 0x06, 0x02, 0x00]);
    }

    #[test]
    fn rtc_and_config() {
        let mut bus = Bus::new();
        let r = scmd(&mut bus, 0x08, &[]);
        assert_eq!(r.len(), 8);
        assert_eq!(r[0], 0);
        assert_eq!(scmd(&mut bus, 0x41, &[]).len(), 16);
        assert_eq!(scmd(&mut bus, 0x7E, &[]), vec![0]);
        assert!(!bus.iop.tty.is_empty());
        assert_eq!(read8(&mut bus, 0x1F40_2017), 0x40);
    }

    #[test]
    fn pcsx2_result_sizes_nvm_and_config() {
        let mut bus = Bus::new();
        let r = scmd(&mut bus, 0x36, &[]);
        assert_eq!(r.len(), 15);
        assert_eq!(&r[..3], &[0, 1 << MECHA_VER[0], 0]);
        assert_eq!(scmd(&mut bus, 0x22, &[]).len(), 10);
        assert_eq!(scmd(&mut bus, 0x12, &[]), vec![0, 0x00, 0xAC, 0xFF, 0xFF, 0xFF, 0xFF, 0xB9, 0x86]);
        // NVM words are stored byte-swapped and read back as written.
        assert_eq!(scmd(&mut bus, 0x0B, &[0x01, 0x00, 0x12, 0x34]), vec![0]);
        assert_eq!(bus.iop.cdvd.nvram[0x200], 0x34);
        assert_eq!(scmd(&mut bus, 0x0A, &[0x01, 0x00]), vec![0, 0x12, 0x34]);
        // Config area 1 (two blocks): write one block, read it back.
        scmd(&mut bus, 0x40, &[1, 1, 1]);
        let blk: Vec<u8> = (1..=16).collect();
        assert_eq!(scmd(&mut bus, 0x42, &blk), vec![0]);
        scmd(&mut bus, 0x43, &[]);
        scmd(&mut bus, 0x40, &[0, 1, 2]);
        assert_eq!(scmd(&mut bus, 0x41, &[]), blk);
        assert_eq!(scmd(&mut bus, 0x41, &[]), vec![0; 16]);
        assert_eq!(scmd(&mut bus, 0x41, &[]), vec![0; 16], "past the area");
    }

    #[test]
    fn ncmd_completion() {
        let mut bus = Bus::new();
        write8(&mut bus, 0x1F40_2004, 0x09);
        assert_eq!(read8(&mut bus, 0x1F40_2005), 0x80);
        assert!(bus.sched.pop_due().is_none());
        bus.sched.advance(NCMD_DELAY);
        let (_, ev) = bus.sched.pop_due().unwrap();
        assert_eq!(ev, Event::Cdvd(EV_NCMD_DONE));
        on_event(&mut bus, EV_NCMD_DONE);
        assert_eq!(read8(&mut bus, 0x1F40_2005), 0x40);
        assert_eq!(read8(&mut bus, 0x1F40_2008) & 2, 2);
        assert!(bus.iop.intc.stat & (1 << INT_CDVD) != 0);
        write8(&mut bus, 0x1F40_2008, 2);
        assert_eq!(read8(&mut bus, 0x1F40_2008), 0);
        assert!(dma_read(&mut bus, 2048).is_empty());
    }
}
