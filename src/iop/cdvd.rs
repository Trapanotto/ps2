//! CDVD drive (0x1F402004..0x1F40203F, byte registers) and mechacon S-commands.
//!
//! Two modes:
//! * **No disc this session** (`drive == None`): the behaviour the BIOS menu was brought up
//!   with and that the no-disc state hashes depend on. N commands complete after ~1 ms
//!   (`Event::Cdvd(EV_NCMD_DONE)`) without doing anything; reads report error 0x20.
//! * **Drive** (`drive == Some`, from the first `insert` on; also after an eject): tray,
//!   spindle, seek and read emulation against a `disc::Disc`. Sectors are read one by one on
//!   the scheduler (rotation speed and seek distance, `Timing`), queued in the drive buffer
//!   and moved into IOP RAM by IOP DMA channel 3 block by block (`dma_service`).
//!
//! Register map (offsets from 0x1F402000; PCSX2 `cdvdRead`/`cdvdWrite` naming):
//! 04 N-command / 05 N-status (0x40 ready, 0x80 busy) and N-parameter FIFO / 06 error /
//! 07 break / 08 interrupt reason (bit 0 data ready, bit 1 command complete; write 1 to
//! clear) / 0A drive status (0x00 stop, 0x01 tray open, 0x02 spin, 0x06 read, 0x0A pause,
//! 0x12 seek) / 0B sticky status (status bits seen since the last S-command 05) / 0F disc
//! type / 16 S-command / 17 S-status (0x40: result FIFO empty) and S-parameter FIFO / 18 S
//! result FIFO / 20-24, 28-2C, 30-34, 38 disc key / 39 key XOR / 3A decryption setting.
//! The CDVD interrupt is IOP INTC line 2. The EE sees the same registers (`bus.rs`): OSDSYS
//! reads the disc type at 0x1F40200F directly to decide whether a disc can be started.

use super::intc::INT_CDVD;
use crate::bus::Bus;
use crate::disc::{self, Disc};
use crate::scheduler::Event;

pub const EV_NCMD_DONE: u8 = 0;
/// Drive events: seek finished, one sector read, tray / detection finished.
pub const EV_SEEK: u8 = 1;
pub const EV_SECTOR: u8 = 2;
pub const EV_TRAY: u8 = 3;
/// ~1 ms in EE cycles.
const NCMD_DELAY: u64 = 294_912;
const EE_CLOCK: u64 = crate::system::EE_CLOCK;

pub const NVRAM_SIZE: usize = 1024;

/// N status bits.
const NSTAT_READY: u8 = 0x40;
const NSTAT_BUSY: u8 = 0x80;
/// Interrupt status bits.
pub const INTR_DATA_READY: u8 = 0x01;
pub const INTR_COMPLETE: u8 = 0x02;

/// Drive status values (register 0x0A).
pub const ST_STOP: u8 = 0x00;
pub const ST_TRAY_OPEN: u8 = 0x01;
pub const ST_SPIN: u8 = 0x02;
pub const ST_READ: u8 = 0x06;
pub const ST_PAUSE: u8 = 0x0A;
pub const ST_SEEK: u8 = 0x12;

/// Error register values (cdvdman `SCECdEr*`).
pub const ERR_ABORT: u8 = 0x01;
pub const ERR_NODISC: u8 = 0x12;
pub const ERR_LSN: u8 = 0x20;
pub const ERR_PARAM: u8 = 0x22;
pub const ERR_TRAY: u8 = 0x31;
pub const ERR_EOM: u8 = 0x32;

/// Sectors the drive buffers ahead of DMA before it pauses reading.
const BUFFER_SECTORS: usize = 16;

/// Drive timing model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Timing {
    /// Default: constant read rate at the selected spindle speed (outer-edge CAV rate), 1 ms
    /// for any non-contiguous seek, no spin-up delay, short detection.
    Fast,
    /// CAV read rate rising from 40% at the hub to 100% at the outer edge, seek times from
    /// the seek distance (contiguous / ~33 ms short / 100 ms full stroke), spin-up 330 ms,
    /// disc detection 500 ms.
    Accurate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    /// ReadCd: 2048 / 2328 / 2340 bytes per sector.
    Cd,
    /// ReadCdda / ReadXCdda: 2352 bytes per sector.
    Cdda,
    /// ReadDvd: 2064-byte sectors with ID header.
    Dvd,
}

#[derive(Clone, Copy, Debug)]
pub struct ReadOp {
    pub kind: ReadKind,
    pub next: u64,
    pub left: u32,
    pub block: usize,
}

/// State of the emulated drive (see the module docs).
pub struct Drive {
    pub timing: Timing,
    pub tray_open: bool,
    /// Disc type is being detected (after the tray closed).
    pub detecting: bool,
    pub status: u8,
    pub sticky: u8,
    /// Spindle running (not stopped).
    pub spinning: bool,
    /// Head position (LBA of the next sector under it).
    pub pos: u64,
    pub read: Option<ReadOp>,
    /// A sector event is pending / reading paused because the buffer is full.
    pub stalled: bool,
    pub break_req: bool,
    /// Data waiting for IOP DMA channel 3.
    pub fifo: std::collections::VecDeque<u8>,
    /// The data in `fifo` is the whole answer of a command that has completed (GetToc): a
    /// longer DMA request ends with what is there.
    pub fifo_final: bool,
    pub retry: u8,
    pub spindle: u8,
    pub key: [u8; 16],
    pub key_xor: u8,
    pub dec_set: u8,
    pub stats: DriveStats,
}

#[derive(Default, Clone, Debug)]
pub struct DriveStats {
    pub ncmds: [u32; 32],
    pub sectors: u64,
    pub dma_bytes: u64,
    pub seeks: u32,
}

/// MagicGate / mechacon authentication scratch state (PCSX2 `cdvd.mg_*`).
#[derive(Default)]
pub struct MagicGate {
    pub buffer: Vec<u8>,
    pub maxsize: usize,
    pub datatype: u8,
    pub kbit: [u8; 16],
    pub kcon: [u8; 16],
}

impl Drive {
    fn new(timing: Timing) -> Self {
        Drive {
            timing,
            tray_open: false,
            detecting: false,
            status: ST_PAUSE,
            sticky: ST_PAUSE,
            spinning: true,
            pos: 0,
            read: None,
            stalled: false,
            break_req: false,
            fifo: Default::default(),
            fifo_final: false,
            retry: 0,
            spindle: 0,
            key: [0; 16],
            key_xor: 0,
            dec_set: 0,
            stats: DriveStats::default(),
        }
    }
    fn set_status(&mut self, s: u8) {
        self.status = s;
        self.sticky |= s;
    }
}

pub struct Cdvd {
    pub n_cmd: u8,
    pub n_params: Vec<u8>,
    pub n_busy: bool,
    pub error: u8,
    pub intr_stat: u8,
    /// 0x0A drive status (no-disc mode).
    pub status: u8,
    /// 0x0B sticky status (no-disc mode).
    pub tray_state: u8,
    /// 0x0F disc type (no-disc mode: 0).
    pub disc_type: u8,
    pub s_cmd: u8,
    pub s_params: Vec<u8>,
    pub s_result: std::collections::VecDeque<u8>,
    pub nvram: Vec<u8>,
    /// Backing storage for the key / xor / misc registers (indexed by low byte of address).
    pub regs: [u8; 0x40],
    /// The inserted disc (None: empty or no disc).
    pub disc: Option<Box<Disc>>,
    /// Drive emulation, present once a disc has been inserted (see the module docs).
    pub drive: Option<Box<Drive>>,
    /// Timing used when the drive is created.
    pub timing: Timing,
    unknown_seen: [bool; 256],
    /// Config access state (S-commands 0x40..0x43).
    pub cfg_write: bool,
    pub cfg_area: u8,
    pub cfg_index: usize,
    /// Mechacon authentication / MagicGate state (S-commands 0x80..0x97). Lives outside
    /// the drive: memory card authentication uses it with no disc inserted.
    pub mg: MagicGate,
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
            drive: None,
            timing: Timing::Fast,
            unknown_seen: [false; 256],
            cfg_write: false,
            cfg_area: 0,
            cfg_index: 0,
            mg: MagicGate::default(),
        }
    }
}

impl Cdvd {
    pub fn new() -> Self {
        Self::default()
    }

    /// Disc type as register 0x0F reports it.
    pub fn disc_type_reg(&self) -> u8 {
        match &self.drive {
            None => self.disc_type,
            Some(d) if d.tray_open => disc::TYPE_NODISC,
            Some(d) if d.detecting => disc::TYPE_DETECT,
            Some(_) => self.disc.as_ref().map_or(disc::TYPE_NODISC, |d| d.info.type_code),
        }
    }
}

fn bcd(v: u8) -> u8 {
    ((v / 10) << 4) | (v % 10)
}

fn log(bus: &mut Bus, msg: &str) {
    bus.iop.tty.extend_from_slice(msg.as_bytes());
}

/// Inserts a disc. `hot`: the machine is running, so this behaves like closing the tray
/// (the type reads "detecting" for a while and the sticky status shows the tray was open);
/// otherwise the disc is already in the drive at power-on.
pub fn insert(bus: &mut Bus, d: Disc, hot: bool) {
    let timing = bus.iop.cdvd.timing;
    let c = &mut bus.iop.cdvd;
    c.disc = Some(Box::new(d));
    let drive = c.drive.get_or_insert_with(|| Box::new(Drive::new(timing)));
    drive.read = None;
    drive.fifo.clear();
    drive.pos = 0;
    if hot {
        drive.tray_open = false;
        drive.detecting = true;
        drive.spinning = true;
        drive.sticky |= ST_TRAY_OPEN;
        drive.set_status(ST_SPIN);
        let t = detect_time(timing);
        bus.sched.cancel(Event::Cdvd(EV_TRAY));
        bus.sched.schedule(Event::Cdvd(EV_TRAY), t);
    } else {
        drive.tray_open = false;
        drive.detecting = false;
        drive.spinning = true;
        drive.status = ST_PAUSE;
        drive.sticky = ST_PAUSE;
    }
}

/// Opens the tray and removes the disc (the drive stays in drive mode: status "tray open").
pub fn eject(bus: &mut Bus) -> Option<Box<Disc>> {
    let timing = bus.iop.cdvd.timing;
    let c = &mut bus.iop.cdvd;
    if c.drive.is_none() && c.disc.is_none() {
        return None; // nothing inserted this session: keep the no-disc behaviour
    }
    let disc = c.disc.take();
    let drive = c.drive.get_or_insert_with(|| Box::new(Drive::new(timing)));
    drive.tray_open = true;
    drive.detecting = false;
    drive.spinning = false;
    drive.set_status(ST_TRAY_OPEN);
    let aborted = abort_read(bus, ERR_TRAY);
    bus.sched.cancel(Event::Cdvd(EV_TRAY));
    if aborted {
        complete(bus, INTR_COMPLETE);
    }
    disc
}

fn detect_time(t: Timing) -> u64 {
    match t {
        Timing::Fast => EE_CLOCK / 20,
        Timing::Accurate => EE_CLOCK / 2,
    }
}

/// Drop a read in progress; returns true if a command was running.
fn abort_read(bus: &mut Bus, err: u8) -> bool {
    let c = &mut bus.iop.cdvd;
    let busy = c.n_busy;
    if let Some(d) = c.drive.as_mut() {
        d.read = None;
        d.stalled = false;
        d.break_req = false;
        d.fifo.clear();
    }
    if busy {
        c.error = err;
        bus.sched.cancel(Event::Cdvd(EV_SEEK));
        bus.sched.cancel(Event::Cdvd(EV_SECTOR));
        bus.sched.cancel(Event::Cdvd(EV_NCMD_DONE));
    }
    busy
}

/// Diagnostics: log register accesses to stderr (`examples/bios.rs --cdvd-trace`).
pub static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn read8(bus: &mut Bus, addr: u32) -> u8 {
    let v = read8_inner(bus, addr);
    if TRACE.load(std::sync::atomic::Ordering::Relaxed) {
        let off = addr & 0xFF;
        // Polled status registers only when they change.
        static LAST: std::sync::Mutex<[u16; 0x40]> = std::sync::Mutex::new([0xFFFF; 0x40]);
        let mut l = LAST.lock().unwrap();
        if off >= 0x40 || l[off as usize] != v as u16 || off == 0x18 {
            if off < 0x40 {
                l[off as usize] = v as u16;
            }
            eprintln!("[cdvd] t={} r {:02x} = {:02x}", bus.sched.now(), off, v);
        }
    }
    v
}

fn read8_inner(bus: &mut Bus, addr: u32) -> u8 {
    let c = &mut bus.iop.cdvd;
    let off = (addr & 0xFF) as usize;
    if let Some(d) = c.drive.as_ref() {
        match off {
            0x0A => return d.status,
            0x0B => return d.sticky,
            0x0F => return c.disc_type_reg(),
            0x20..=0x24 => return d.key[off - 0x20],
            0x28..=0x2C => return d.key[off - 0x28 + 5],
            0x30..=0x34 => return d.key[off - 0x30 + 10],
            0x38 => return d.key[15],
            0x39 => return d.key_xor,
            0x3A => return d.dec_set,
            _ => {}
        }
    }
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
    if TRACE.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[cdvd] t={} w {:02x} = {:02x}", bus.sched.now(), addr & 0xFF, val);
    }
    let off = (addr & 0xFF) as usize;
    match off {
        0x04 => start_ncmd(bus, val),
        0x05 => bus.iop.cdvd.n_params.push(val),
        0x07 => {
            if bus.iop.cdvd.drive.is_some() {
                drive_break(bus);
                return;
            }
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
        0x3A if bus.iop.cdvd.drive.is_some() => {
            let d = bus.iop.cdvd.drive.as_mut().unwrap();
            d.dec_set = val;
        }
        o if o < 0x40 => bus.iop.cdvd.regs[o] = val,
        _ => {}
    }
}

fn start_ncmd(bus: &mut Bus, cmd: u8) {
    if bus.iop.cdvd.drive.is_some() {
        drive_ncmd(bus, cmd);
        return;
    }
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

// ---- drive mode: N commands ----------------------------------------------------------------

fn le32(p: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([p.get(o).copied().unwrap_or(0), p.get(o + 1).copied().unwrap_or(0), p.get(o + 2).copied().unwrap_or(0), p.get(o + 3).copied().unwrap_or(0)])
}

/// Rate in bytes per second at 1x: CD 75 * 2048, DVD 675 * 2048.
const CD_1X: u64 = 153_600;
const DVD_1X: u64 = 1_382_400;

/// Spindle speed factor from the mechacon spindle byte (read parameter 9). The mapping of
/// the low bits (0/1 = maximum / nominal, 2 = 1x, 3 = 2x, 4 = 4x, 5 = 12x) follows the
/// `SCECdSpin*` order and is not verified against hardware.
fn speed(dvd: bool, spindle: u8) -> u64 {
    let max = if dvd { 4 } else { 24 };
    let s = match spindle & 7 {
        2 => 1,
        3 => 2,
        4 => 4,
        5 => 12,
        _ => max,
    };
    s.min(max)
}

/// EE cycles to read one sector of `block` bytes at `lsn`.
fn sector_cycles(d: &Drive, dvd: bool, total: u64, lsn: u64, block: usize) -> u64 {
    let rate = if dvd { DVD_1X } else { CD_1X } * speed(dvd, d.spindle);
    let base = EE_CLOCK * block as u64 / rate;
    match d.timing {
        Timing::Fast => base,
        // CAV: angular speed constant, linear rate grows with the radius.
        Timing::Accurate => {
            let frac = (lsn.min(total) * 1000 / total.max(1)) as u64;
            base * 1000 / (400 + 600 * frac / 1000).max(1)
        }
    }
}

/// EE cycles to move the head from `from` to `to` (and spin up if stopped).
fn seek_cycles(d: &Drive, dvd: bool, from: u64, to: u64) -> u64 {
    let delta = from.abs_diff(to);
    let spinup = if d.spinning {
        0
    } else {
        match d.timing {
            Timing::Fast => 0,
            Timing::Accurate => EE_CLOCK / 3,
        }
    };
    let contiguous = if dvd { 16 } else { 8 };
    let seek = if delta < contiguous {
        0
    } else {
        match d.timing {
            Timing::Fast => EE_CLOCK / 1000,
            Timing::Accurate => {
                if delta < if dvd { 14_764 } else { 4_371 } {
                    EE_CLOCK / 30
                } else {
                    EE_CLOCK / 10
                }
            }
        }
    };
    spinup + seek
}

fn drive_ncmd(bus: &mut Bus, cmd: u8) {
    let params = std::mem::take(&mut bus.iop.cdvd.n_params);
    let c = &mut bus.iop.cdvd;
    if c.n_busy {
        // A new command replaces one still running (cdvdman waits for ready, so this only
        // happens after a break that has not completed yet).
        bus.sched.cancel(Event::Cdvd(EV_SEEK));
        bus.sched.cancel(Event::Cdvd(EV_SECTOR));
        bus.sched.cancel(Event::Cdvd(EV_NCMD_DONE));
    }
    let c = &mut bus.iop.cdvd;
    c.n_cmd = cmd;
    c.error = 0;
    c.n_busy = true;
    let present = c.disc.is_some();
    let total = c.disc.as_ref().map_or(0, |d| d.info.sectors);
    let dvd = c.disc.as_ref().is_some_and(|d| d.info.dvd);
    let d = c.drive.as_mut().unwrap();
    d.stats.ncmds[(cmd & 31) as usize] += 1;
    d.break_req = false;
    let ready = present && !d.tray_open && !d.detecting;
    let mut delay = NCMD_DELAY;
    match cmd {
        0x00 | 0x01 => {} // Sync / Nop
        0x02 => {
            // Standby: spin up, seek to 0, pause.
            if ready {
                delay = seek_cycles(d, dvd, d.pos, 0).max(NCMD_DELAY);
                d.pos = 0;
                d.spinning = true;
                d.set_status(ST_PAUSE);
            } else {
                c.error = ERR_NODISC;
            }
        }
        0x03 => {
            // Stop
            d.read = None;
            d.fifo.clear();
            d.spinning = false;
            if !d.tray_open {
                d.set_status(ST_STOP);
            }
        }
        0x04 => {
            // Pause
            d.read = None;
            if ready {
                d.spinning = true;
                d.set_status(ST_PAUSE);
            }
        }
        0x05 => {
            // Seek
            let lsn = le32(&params, 0) as u64;
            if !ready {
                c.error = ERR_NODISC;
            } else if lsn >= total {
                c.error = ERR_LSN;
            } else {
                delay = seek_cycles(d, dvd, d.pos, lsn).max(NCMD_DELAY);
                d.stats.seeks += 1;
                d.pos = lsn;
                d.spinning = true;
                d.set_status(ST_SEEK);
            }
        }
        0x06 | 0x07 | 0x08 | 0x0E => {
            let lsn = le32(&params, 0) as u64;
            let n = le32(&params, 4);
            let (kind, block) = match cmd {
                0x06 => (
                    ReadKind::Cd,
                    match params.get(10).copied().unwrap_or(0) {
                        1 => 2328,
                        2 => 2340,
                        _ => 2048,
                    },
                ),
                0x08 => (ReadKind::Dvd, 2064),
                _ => (
                    ReadKind::Cdda,
                    match params.get(10).copied().unwrap_or(0) {
                        1 => 2368,
                        2 => 2448,
                        _ => 2352,
                    },
                ),
            };
            d.retry = params.get(8).copied().unwrap_or(0);
            d.spindle = params.get(9).copied().unwrap_or(0);
            d.fifo.clear();
            d.fifo_final = false;
            if !ready {
                c.error = ERR_NODISC;
            } else if lsn >= total || lsn + n as u64 > total {
                c.error = ERR_LSN;
            } else if n == 0 {
                d.set_status(ST_PAUSE);
            } else {
                let t = seek_cycles(d, dvd, d.pos, lsn);
                if t > 0 {
                    d.stats.seeks += 1;
                }
                d.read = Some(ReadOp { kind, next: lsn, left: n, block });
                d.pos = lsn;
                d.spinning = true;
                d.stalled = false;
                d.set_status(if t > 0 { ST_SEEK } else { ST_READ });
                bus.sched.schedule(Event::Cdvd(EV_SEEK), t.max(1));
                return;
            }
        }
        0x09 => {
            // GetToc: the table goes out through DMA channel 3.
            if ready {
                let toc = toc(c.disc.as_ref().unwrap());
                let d = c.drive.as_mut().unwrap();
                d.fifo.clear();
                d.fifo.extend(toc);
                d.fifo_final = true;
            } else {
                c.error = ERR_NODISC;
            }
        }
        0x0C => {
            // ReadKey (PCSX2 cdvdReadKey).
            let arg2 = le32(&params, 3);
            let serial = c.disc.as_ref().and_then(|d| d.info.serial.clone());
            let d = c.drive.as_mut().unwrap();
            d.key = read_key(serial.as_deref(), arg2);
            d.key_xor = 0;
        }
        _ => {} // 0x0F ChgSpdlCtrl and unknown commands just complete
    }
    bus.sched.schedule(Event::Cdvd(EV_NCMD_DONE), delay);
    // Data already queued (GetToc) can move as soon as DMA asks for it.
    dma_service(bus);
}

fn drive_break(bus: &mut Bus) {
    let c = &mut bus.iop.cdvd;
    if !c.n_busy {
        return;
    }
    // A running read ends at the next sector boundary; anything else (including a read
    // stalled on a full buffer) right away.
    let reading = c.drive.as_ref().is_some_and(|d| d.read.is_some() && !d.stalled);
    if reading {
        c.drive.as_mut().unwrap().break_req = true;
    } else {
        abort_read(bus, ERR_ABORT);
        complete(bus, INTR_COMPLETE);
    }
}

/// End of the current N command: ready, interrupt.
fn complete(bus: &mut Bus, bits: u8) {
    let c = &mut bus.iop.cdvd;
    c.n_busy = false;
    c.intr_stat |= bits;
    if let Some(d) = c.drive.as_mut() {
        if d.status == ST_SEEK || d.status == ST_READ {
            d.set_status(ST_PAUSE);
        }
    }
    bus.iop.intc.raise(INT_CDVD);
}

/// MSF (BCD) of an LSN (+150 sectors lead-in).
fn msf(lsn: u64) -> [u8; 3] {
    let l = lsn + 150;
    [bcd((l / 4500) as u8), bcd(((l / 75) % 60) as u8), bcd((l % 75) as u8)]
}

/// The drive's sector descrambling, selected through register 0x3A before a read (used by
/// `rom0:PS2LOGO` for the logo sectors 0..11 of PS2 discs). Bit 0: XOR with key byte 4 of the
/// last ReadKey; bit 1: rotate right by bits 4..6. Same behaviour as PCSX2; not verified on
/// hardware.
fn decrypt(buf: &mut [u8], dec_set: u8, key4: u8) {
    let shift = ((dec_set >> 4) & 7) as u32;
    for b in buf.iter_mut() {
        if dec_set & 1 != 0 {
            *b ^= key4;
        }
        if dec_set & 2 != 0 {
            *b = b.rotate_right(shift);
        }
    }
}

/// Sector data in the format of the running read.
fn format_sector(d: &mut Disc, op: &ReadOp, layer1: Option<u64>, out: &mut Vec<u8>) -> Result<(), String> {
    let mut data = [0u8; disc::SECTOR];
    if !d.layout.audio || op.kind != ReadKind::Cdda {
        d.src.read(op.next, &mut data)?;
    }
    let start = out.len();
    match (op.kind, op.block) {
        (ReadKind::Cd, 2048) => out.extend_from_slice(&data),
        // Mode 2 form 1 without sync/header/subheader: user data, then EDC/ECC (zero here).
        (ReadKind::Cd, 2328) => out.extend_from_slice(&data),
        (ReadKind::Cd, _) => {
            // 2340: header (MSF, mode 2), subheader (data, form 1), user data, EDC/ECC.
            let m = msf(op.next);
            out.extend_from_slice(&[m[0], m[1], m[2], 2, 0, 0, 8, 0, 0, 0, 8, 0]);
            out.extend_from_slice(&data);
        }
        (ReadKind::Dvd, _) => {
            // ID (layer, sector number + 0x30000), IED, CPR_MAI, data, EDC (PCSX2 layout).
            let (layer, n) = match layer1 {
                Some(l1) if op.next >= l1 => (1u8, op.next - l1 + 0x30000),
                _ => (0u8, op.next + 0x30000),
            };
            out.extend_from_slice(&[0x20 | layer, (n >> 16) as u8, (n >> 8) as u8, n as u8, 0, 0, 0, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&data);
        }
        (ReadKind::Cdda, _) => {
            if d.layout.audio {
                // Audio sectors: only the first 2048 bytes of each 2352-byte frame are
                // available through the sector source; the rest reads as silence.
                d.src.read(op.next, &mut data)?;
                out.extend_from_slice(&data);
            } else {
                // Data sector read as CD-DA: sync, header, mode 2 subheader, data.
                let m = msf(op.next);
                out.extend_from_slice(&[0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0]);
                out.extend_from_slice(&[m[0], m[1], m[2], 2, 0, 0, 8, 0, 0, 0, 8, 0]);
                out.extend_from_slice(&data);
            }
        }
    }
    out.resize(start + op.block, 0);
    Ok(())
}

/// Table of contents as the drive returns it (PCSX2 `cdvdGetToc` / ISO reader layout).
fn toc(d: &Disc) -> Vec<u8> {
    let i = &d.info;
    if i.dvd {
        let mut t = vec![0u8; 2064];
        match i.layer1_start {
            None => {
                t[..6].copy_from_slice(&[0x04, 0x02, 0xF2, 0x00, 0x86, 0x72]);
                t[16..20].copy_from_slice(&[0x00, 0x03, 0x00, 0x00]);
            }
            Some(l1) => {
                t[..6].copy_from_slice(&[0x24, 0x02, 0xF2, 0x00, 0x41, 0x95]);
                t[14] = 0x60; // dual layer, parallel track path (as PCSX2 reports it)
                t[16..20].copy_from_slice(&[0x00, 0x03, 0x00, 0x00]);
                let l = (l1 + 0x30000 - 1) as u32;
                t[20..24].copy_from_slice(&l.to_be_bytes());
            }
        }
        t
    } else {
        // One track: data (0x41) or audio (0x01).
        let mut t = vec![0u8; 1024];
        let track_type = if d.layout.audio { 0x01 } else { 0x41 };
        t[0] = 0x41;
        t[2] = 0xA0;
        t[7] = bcd(1);
        t[12] = 0xA1;
        t[17] = bcd(1);
        t[22] = 0xA2;
        let end = msf(i.sectors.saturating_sub(150));
        t[27] = end[0];
        t[28] = end[1];
        t[30 + 10] = track_type;
        t[32 + 10] = bcd(1);
        let start = msf(0);
        t[37 + 10..40 + 10].copy_from_slice(&start);
        t
    }
}

/// Disc key as PCSX2 derives it from the serial (`cdvdReadKey`). `arg2` is the sector the
/// BIOS asks about (75 for the logo/boot check).
pub fn read_key(serial: Option<&str>, arg2: u32) -> [u8; 16] {
    let mut key = [0u8; 16];
    let (mut numbers, mut letters) = (0i64, 0i64);
    if let Some(s) = serial {
        let b = s.as_bytes();
        if b.len() >= 10 {
            numbers = s[5..10].parse().unwrap_or(0);
            letters = ((b[3] & 0x7F) as i64) | ((b[2] & 0x7F) as i64) << 7 | ((b[1] & 0x7F) as i64) << 14 | ((b[0] & 0x7F) as i64) << 21;
        }
    }
    let key_0_3 = (((numbers & 0x1FC00) >> 10) | ((0x01FF_FFFF & letters) << 7)) as u32;
    let key_4 = (((numbers & 0x0001F) << 3) | ((0x0E00_0000 & letters) >> 25)) as u8;
    let key_14 = (((numbers & 0x003E0) >> 2) | 0x04) as u8;
    key[..4].copy_from_slice(&key_0_3.to_le_bytes());
    key[4] = key_4;
    match arg2 {
        75 => {
            key[14] = key_14;
            key[15] = 0x05;
        }
        4246 => {
            key[..5].copy_from_slice(&[0x07, 0xF7, 0xF2, 0x01, 0x00]);
            key[15] = 0x01;
        }
        _ => key[15] = 0x01,
    }
    key
}

/// Moves drive buffer data into IOP RAM through DMA channel 3 while the channel is active,
/// in whole blocks (BCR low half = words per block, high half = blocks left). Completes the
/// channel when the last block is in, and restarts a read stalled on a full buffer.
/// Returns true if the drive handles channel 3 (drive mode).
pub fn dma_service(bus: &mut Bus) -> bool {
    use super::dma::CH_CDVD;
    if bus.iop.cdvd.drive.is_none() {
        return false;
    }
    let started = bus.iop.dma.dma3_ready();
    if started {
        loop {
            let ch = bus.iop.dma.ch[CH_CDVD];
            let bsize = ((ch.bcr & 0xFFFF).max(1) * 4) as usize;
            let blocks = ch.bcr >> 16;
            let d = bus.iop.cdvd.drive.as_mut().unwrap();
            let fin = d.fifo_final && !bus.iop.cdvd.n_busy;
            let d = bus.iop.cdvd.drive.as_mut().unwrap();
            if blocks == 0 || (d.fifo.len() < bsize && !(fin && !d.fifo.is_empty())) {
                if blocks == 0 || (fin && d.fifo.is_empty()) {
                    super::dma::cdvd_done(bus);
                }
                break;
            }
            let n = bsize.min(d.fifo.len());
            let data: Vec<u8> = d.fifo.drain(..n).collect();
            d.stats.dma_bytes += n as u64;
            super::dma::cdvd_block(bus, &data, bsize);
        }
    }
    // Restart reading once the buffer has room again.
    let d = bus.iop.cdvd.drive.as_mut().unwrap();
    if d.stalled && d.read.is_some() && d.fifo.len() < BUFFER_SECTORS * 2064 {
        d.stalled = false;
        bus.sched.schedule(Event::Cdvd(EV_SECTOR), 1);
    }
    true
}

/// Next sector event of the running read.
fn schedule_sector(bus: &mut Bus) {
    let c = &bus.iop.cdvd;
    let (Some(d), Some(disc)) = (c.drive.as_ref(), c.disc.as_ref()) else { return };
    let Some(op) = d.read else { return };
    let t = sector_cycles(d, disc.info.dvd, disc.info.sectors, op.next, op.block);
    bus.sched.schedule(Event::Cdvd(EV_SECTOR), t.max(1));
}

fn on_sector(bus: &mut Bus) {
    let c = &mut bus.iop.cdvd;
    let (Some(d), Some(disc)) = (c.drive.as_mut(), c.disc.as_mut()) else { return };
    let Some(mut op) = d.read else { return };
    if d.break_req {
        d.read = None;
        d.break_req = false;
        d.fifo.clear();
        c.error = ERR_ABORT;
        complete(bus, INTR_COMPLETE);
        return;
    }
    if d.fifo.len() >= BUFFER_SECTORS * op.block {
        // Buffer full: wait for DMA (dma_service restarts the read).
        d.stalled = true;
        return;
    }
    let mut buf = Vec::with_capacity(op.block);
    let layer1 = disc.info.layer1_start;
    if let Err(e) = format_sector(disc, &op, layer1, &mut buf) {
        d.read = None;
        c.error = ERR_EOM;
        let msg = format!("[cdvd] read error at LSN {}: {e}\n", op.next);
        log(bus, &msg);
        complete(bus, INTR_COMPLETE);
        return;
    }
    if d.dec_set & 3 != 0 {
        decrypt(&mut buf, d.dec_set, d.key[4]);
    }
    d.fifo.extend(buf);
    d.stats.sectors += 1;
    op.next += 1;
    op.left -= 1;
    d.pos = op.next;
    if op.left == 0 {
        d.read = None;
        dma_service(bus);
        complete(bus, INTR_DATA_READY | INTR_COMPLETE);
        return;
    }
    d.read = Some(op);
    dma_service(bus);
    schedule_sector(bus);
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

/// Offset of the BIT (block information table) in a KELF header written with S-command
/// 0x8D, modelled on PCSX2 `mg_BIToffset`: 0x20 header bytes, 16 bytes per entry counted at
/// 0x1C, an optional length-prefixed field when bit 0 of the flags at 0x1A is set, then the
/// Kbit and Kc keys (0x20 bytes) right before the BIT. Approximate; only used when KELF
/// files are decrypted (not by the plain-ELF disc boot path).
fn mg_bit_offset(buf: &[u8]) -> usize {
    let g = |o: usize| buf.get(o).copied().unwrap_or(0) as usize;
    let mut ofs = 0x20 + 0x10 * (g(0x1C) | g(0x1D) << 8);
    if (g(0x1A) | g(0x1B) << 8) & 1 != 0 {
        ofs += g(ofs) + 1;
    }
    ofs + 0x20
}

/// S-commands 0x80..0x97 (mechacon authentication and MagicGate), answered the way PCSX2
/// does without real mechacon keys: every step reports success with fixed data.
fn mg_scmd(mg: &mut MagicGate, cmd: u8, p: &[u8], res: &mut Vec<u8>) -> bool {
    let arg = |i: usize| p.get(i).copied().unwrap_or(0);
    match cmd {
        0x80 | 0x81 => {
            mg.datatype = 0;
            res.push(0);
        }
        0x82 | 0x83 | 0x86 | 0x87 => res.push(0),
        0x84 => res.extend([0, 0x21, 0xDC, 0x31, 0x96, 0xCE, 0x72, 0xE0, 0xC8, 0x69, 0xDA, 0x34, 0x9B]),
        0x85 => res.extend([0, 0xEB, 0x01, 0xC7, 0xA9, 0x3F, 0x9C, 0x5B, 0x19, 0x31, 0xA0, 0xB3, 0xA3]),
        0x88 | 0x8F => {
            let mut r = 0;
            if mg.datatype == 1 {
                let b = &mg.buffer;
                let bit = mg_bit_offset(b);
                if bit >= 0x20 && bit + 8 <= b.len() {
                    mg.kbit.copy_from_slice(&b[bit - 0x20..bit - 0x10]);
                    mg.kcon.copy_from_slice(&b[bit - 0x10..bit]);
                } else {
                    r = 0x80;
                }
            }
            res.push(r);
        }
        0x8D => {
            // sceMgWriteData
            let mut r = 0;
            if mg.buffer.len() + p.len() > mg.maxsize.max(mg.buffer.len()) && mg.maxsize > 0 {
                r = 0x80;
            } else {
                mg.buffer.extend_from_slice(p);
            }
            res.push(r);
        }
        0x8E => {
            // sceMgReadData
            let n = mg.buffer.len().min(16);
            res.extend(mg.buffer.drain(..n));
        }
        0x90 => {
            // sceMgWriteHeaderStart
            mg.buffer.clear();
            mg.datatype = 1;
            mg.maxsize = arg(3) as usize | (arg(4) as usize) << 8;
            res.push(0);
        }
        0x91 => {
            // sceMgReadBITLength
            let bit = mg_bit_offset(&mg.buffer);
            let n = 8 + 16 * mg.buffer.get(bit + 4).copied().unwrap_or(0) as usize;
            let tail: Vec<u8> = mg.buffer.iter().skip(bit).take(n).copied().collect();
            mg.buffer = tail;
            mg.maxsize = 0;
            let size = mg.buffer.len();
            res.extend([if mg.datatype == 1 { 0 } else { 0x80 }, size as u8, (size >> 8) as u8]);
        }
        0x92 => {
            // sceMgWriteDatainLength
            mg.buffer.clear();
            mg.datatype = 0;
            mg.maxsize = arg(0) as usize | (arg(1) as usize) << 8;
            res.push(0);
        }
        0x93 => {
            // sceMgWriteDataoutLength
            let n = arg(0) as usize | (arg(1) as usize) << 8;
            let ok = n == mg.buffer.len() && mg.datatype == 0;
            if ok {
                mg.maxsize = 0;
            }
            res.push(if ok { 0 } else { 0x80 });
        }
        0x94 | 0x95 => {
            let o = if cmd == 0x94 { 0 } else { 8 };
            res.push(0);
            res.extend_from_slice(&mg.kbit[o..o + 8]);
        }
        0x96 | 0x97 => {
            let o = if cmd == 0x96 { 0 } else { 8 };
            res.push(0);
            res.extend_from_slice(&mg.kcon[o..o + 8]);
        }
        _ => return false,
    }
    true
}

/// Sub-Q channel at the current head position (S-command 0x02).
fn subq(pos: u64) -> [u8; 10] {
    let rel = msf(pos.saturating_sub(150).max(0));
    let abs = msf(pos);
    [0x41, bcd(1), bcd(1), rel[0], rel[1], rel[2], 0, abs[0], abs[1], abs[2]]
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
    // Drive mode: commands that depend on the disc / tray.
    if let Some(d) = c.drive.as_mut() {
        let handled = match cmd {
            0x02 => {
                res.push(0);
                res.extend(subq(d.pos));
                true
            }
            0x03 if arg(0) == 0x30 => {
                res.extend([d.status, 0]);
                true
            }
            0x05 => {
                // TrayReqState: report and reset the sticky "tray was opened" state.
                d.sticky = d.status;
                res.push(0);
                true
            }
            0x06 => {
                // TrayCtrl: 0 open, 1 close.
                res.push(0);
                let open = arg(0) == 0;
                if open != d.tray_open {
                    d.tray_open = open;
                    if open {
                        d.read = None;
                        d.spinning = false;
                        d.set_status(ST_TRAY_OPEN);
                    } else {
                        d.detecting = c.disc.is_some();
                        let t = detect_time(d.timing);
                        if d.detecting {
                            d.set_status(ST_SPIN);
                            bus.sched.cancel(Event::Cdvd(EV_TRAY));
                            bus.sched.schedule(Event::Cdvd(EV_TRAY), t);
                        } else {
                            d.set_status(ST_STOP);
                        }
                    }
                }
                true
            }
            _ => false,
        };
        if handled {
            bus.iop.cdvd.s_result.extend(res);
            return;
        }
    }
    let c = &mut bus.iop.cdvd;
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
        // Mechacon authentication (card and KELF): handled with or without a disc.
        0x80..=0x97 if mg_scmd(&mut c.mg, cmd, &p, &mut res) => {}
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

/// IOP DMA channel 3 (CDVD -> RAM) without the drive: produce up to `len` bytes of sector
/// data. No disc: always empty.
pub fn dma_read(_bus: &mut Bus, _len: usize) -> Vec<u8> {
    Vec::new()
}

/// `Event::Cdvd(id)` fired.
pub fn on_event(bus: &mut Bus, id: u8) {
    match id {
        EV_NCMD_DONE => {
            if bus.iop.cdvd.drive.is_some() {
                complete(bus, INTR_COMPLETE);
                dma_service(bus);
                return;
            }
            let c = &mut bus.iop.cdvd;
            c.n_busy = false;
            c.intr_stat |= INTR_COMPLETE;
            bus.iop.intc.raise(INT_CDVD);
        }
        EV_SEEK => {
            let c = &mut bus.iop.cdvd;
            let Some(d) = c.drive.as_mut() else { return };
            if d.read.is_none() {
                return;
            }
            d.set_status(ST_READ);
            schedule_sector(bus);
        }
        EV_SECTOR => on_sector(bus),
        EV_TRAY => {
            let c = &mut bus.iop.cdvd;
            if let Some(d) = c.drive.as_mut() {
                if d.detecting {
                    d.detecting = false;
                    d.set_status(ST_PAUSE);
                    let msg = match &c.disc {
                        Some(disc) => format!("[cdvd] disc detected: {}\n", disc.describe()),
                        None => String::new(),
                    };
                    log(bus, &msg);
                }
            }
        }
        _ => {}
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
    fn card_auth_scmds_without_disc() {
        // Memory card authentication runs with an empty drive: every step answers
        // "success" with the full result length, and nothing is reported as unknown.
        let mut bus = Bus::new();
        assert!(bus.iop.cdvd.drive.is_none());
        for c in [0x80u8, 0x81, 0x82, 0x83, 0x86, 0x87, 0x88, 0x8F] {
            assert_eq!(scmd(&mut bus, c, &[0; 8]), vec![0], "S-cmd {c:02x}");
        }
        for c in [0x84u8, 0x85] {
            let r = scmd(&mut bus, c, &[]);
            assert_eq!((r.len(), r[0]), (13, 0), "S-cmd {c:02x}");
        }
        assert!(!String::from_utf8_lossy(&bus.iop.tty).contains("unknown S-cmd"));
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

    #[test]
    fn key_matches_pcsx2_formula() {
        // SLUS-20002: numbers 20002, letters S L U S.
        let k = read_key(Some("SLUS-20002"), 75);
        let numbers = 20002u32;
        let letters = (b'S' as u32) | (b'U' as u32) << 7 | (b'L' as u32) << 14 | (b'S' as u32) << 21;
        let k03 = ((numbers & 0x1FC00) >> 10) | ((0x01FF_FFFF & letters) << 7);
        assert_eq!(&k[..4], &k03.to_le_bytes());
        assert_eq!(k[4], (((numbers & 0x1F) << 3) | ((0x0E00_0000 & letters) >> 25)) as u8);
        assert_eq!(k[14], (((numbers & 0x3E0) >> 2) | 4) as u8);
        assert_eq!(k[15], 5);
        assert_eq!(read_key(None, 0)[15], 1);
    }

    // ---- drive mode ----

    use crate::disc::mkiso::{build, Options};
    use crate::disc::{Layout, MemSource};

    fn test_disc(dvd: bool) -> (Disc, Vec<u8>) {
        let data: Vec<u8> = (0..40 * 2048u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let files = vec![
            ("SYSTEM.CNF".to_string(), b"BOOT2 = cdrom0:\\SLPS_999.99;1\r\nVER = 1.00\r\n".to_vec()),
            ("DATA.BIN".to_string(), data.clone()),
        ];
        let img = build(&files, &Options { udf_vrs: dvd, ..Options::default() }).unwrap();
        let disc = Disc::new(Box::new(MemSource(img.flatten())), Layout::ISO, "test.iso");
        (disc, data)
    }

    fn run_until_idle(bus: &mut Bus, max: u64) {
        let end = bus.sched.now() + max;
        while bus.sched.now() < end {
            let next = bus.sched.next_timestamp().min(end);
            bus.sched.set_now(next);
            while let Some((_, ev)) = bus.sched.pop_due() {
                match ev {
                    Event::Cdvd(i) => on_event(bus, i),
                    Event::IopDma(c) => crate::iop::dma::on_event(bus, c),
                    _ => {}
                }
            }
            if !bus.iop.cdvd.n_busy && bus.iop.dma.ch[3].chcr & 0x0100_0000 == 0 && bus.sched.next_timestamp() == u64::MAX {
                break;
            }
        }
    }

    fn ncmd(bus: &mut Bus, cmd: u8, params: &[u8]) {
        for &p in params {
            write8(bus, 0x1F40_2005, p);
        }
        write8(bus, 0x1F40_2004, cmd);
    }

    fn start_dma3(bus: &mut Bus, addr: u32, block_words: u32, blocks: u32) {
        bus.iop_write32(0x1F80_10F0, 8 << 12); // DPCR: ch3 enable
        bus.iop_write32(0x1F80_10F4, (1 << 23) | (1 << 19));
        bus.iop_write32(0x1F80_10B0, addr);
        bus.iop_write32(0x1F80_10B4, block_words | blocks << 16);
        bus.iop_write32(0x1F80_10B8, 0x0100_0000);
    }

    #[test]
    fn drive_reads_sectors_through_dma3() {
        let mut bus = Bus::new();
        let (disc, data) = test_disc(false);
        let lba = {
            let mut src = MemSource(Vec::new());
            std::mem::swap(&mut src, &mut MemSource(Vec::new()));
            let mut d = disc;
            let iso = crate::disc::iso::Iso::open(d.src.as_mut()).unwrap();
            let e = iso.lookup(d.src.as_mut(), "DATA.BIN").unwrap();
            insert(&mut bus, d, false);
            e.lba
        };
        assert_eq!(read8(&mut bus, 0x1F40_200F), disc::TYPE_PS2CD);
        assert_eq!(read8(&mut bus, 0x1F40_200A), ST_PAUSE);
        // ReadCd 3 sectors, 2048 bytes; DMA in 128-byte blocks.
        start_dma3(&mut bus, 0x1_0000, 32, 3 * 16);
        let mut p = Vec::new();
        p.extend_from_slice(&(lba as u32 + 2).to_le_bytes());
        p.extend_from_slice(&3u32.to_le_bytes());
        p.extend_from_slice(&[0, 0, 0]);
        ncmd(&mut bus, 0x06, &p);
        assert_eq!(read8(&mut bus, 0x1F40_2005), NSTAT_BUSY);
        run_until_idle(&mut bus, EE_CLOCK);
        assert_eq!(read8(&mut bus, 0x1F40_2005), NSTAT_READY);
        assert_eq!(read8(&mut bus, 0x1F40_2006), 0);
        assert_eq!(read8(&mut bus, 0x1F40_2008), INTR_DATA_READY | INTR_COMPLETE);
        assert_eq!(&bus.iop.ram[0x1_0000..0x1_0000 + 3 * 2048], &data[2 * 2048..5 * 2048]);
        assert_eq!(bus.iop_read32(0x1F80_10B8) & 0x0100_0000, 0, "DMA done");
        assert_ne!(bus.iop.dma.dicr & (1 << 27), 0, "DMA flag");
        // ReadDvd on the same data: 2064-byte sectors with header.
        start_dma3(&mut bus, 0x2_0000, 2064 / 4, 2);
        let mut p = Vec::new();
        p.extend_from_slice(&(lba as u32).to_le_bytes());
        p.extend_from_slice(&2u32.to_le_bytes());
        p.extend_from_slice(&[0, 0, 0]);
        ncmd(&mut bus, 0x08, &p);
        run_until_idle(&mut bus, EE_CLOCK);
        let s1 = 0x2_0000 + 2064;
        let n = lba as u32 + 1 + 0x30000;
        assert_eq!(&bus.iop.ram[s1..s1 + 4], &[0x20, (n >> 16) as u8, (n >> 8) as u8, n as u8]);
        assert_eq!(&bus.iop.ram[s1 + 12..s1 + 12 + 2048], &data[2048..4096]);
    }

    #[test]
    fn drive_out_of_range_break_toc_key_and_tray() {
        let mut bus = Bus::new();
        let (disc, _) = test_disc(true);
        let sectors = disc.info.sectors as u32;
        insert(&mut bus, disc, false);
        assert_eq!(read8(&mut bus, 0x1F40_200F), disc::TYPE_PS2DVD);
        // Read past the end: error.
        let mut p = (sectors - 1).to_le_bytes().to_vec();
        p.extend_from_slice(&2u32.to_le_bytes());
        p.extend_from_slice(&[0, 0, 0]);
        ncmd(&mut bus, 0x06, &p);
        run_until_idle(&mut bus, EE_CLOCK);
        assert_eq!(read8(&mut bus, 0x1F40_2006), ERR_LSN);
        // A long read without DMA stalls on the buffer; break ends it with an abort error.
        let mut p = 20u32.to_le_bytes().to_vec();
        p.extend_from_slice(&((sectors - 30) as u32).to_le_bytes());
        p.extend_from_slice(&[0, 0, 0]);
        ncmd(&mut bus, 0x06, &p);
        run_until_idle(&mut bus, EE_CLOCK / 4);
        assert!(bus.iop.cdvd.n_busy);
        assert!(bus.iop.cdvd.drive.as_ref().unwrap().stalled);
        write8(&mut bus, 0x1F40_2007, 1);
        assert!(!bus.iop.cdvd.n_busy, "a stalled read breaks at once");
        assert_eq!(read8(&mut bus, 0x1F40_2006), ERR_ABORT);
        // GetToc (DVD, single layer) through DMA.
        start_dma3(&mut bus, 0x4_0000, 2064 / 4, 1);
        ncmd(&mut bus, 0x09, &[0]);
        run_until_idle(&mut bus, EE_CLOCK);
        assert_eq!(&bus.iop.ram[0x4_0000..0x4_0006], &[0x04, 0x02, 0xF2, 0x00, 0x86, 0x72]);
        // ReadKey for sector 75.
        ncmd(&mut bus, 0x0C, &[0, 0, 0, 75, 0, 0, 0]);
        run_until_idle(&mut bus, EE_CLOCK);
        assert_eq!(read8(&mut bus, 0x1F40_2038), 5);
        assert_eq!(read8(&mut bus, 0x1F40_2020), read_key(Some("SLPS-99999"), 75)[0]);
        // Eject: tray open, no disc type; TrayReqState resets the sticky status.
        assert!(eject(&mut bus).is_some());
        assert_eq!(read8(&mut bus, 0x1F40_200A), ST_TRAY_OPEN);
        assert_eq!(read8(&mut bus, 0x1F40_200F), disc::TYPE_NODISC);
        assert_eq!(read8(&mut bus, 0x1F40_200B) & ST_TRAY_OPEN, ST_TRAY_OPEN);
        // Hot insert: detecting, then the type.
        let (disc, _) = test_disc(false);
        insert(&mut bus, disc, true);
        assert_eq!(read8(&mut bus, 0x1F40_200F), disc::TYPE_DETECT);
        run_until_idle(&mut bus, EE_CLOCK);
        assert_eq!(read8(&mut bus, 0x1F40_200F), disc::TYPE_PS2CD);
        assert_eq!(scmd(&mut bus, 0x05, &[]), vec![0]);
        assert_eq!(read8(&mut bus, 0x1F40_200B), ST_PAUSE);
    }
}

crate::savestate::snap_struct!(Cdvd { n_cmd, n_params, n_busy, error, intr_stat, status, tray_state, disc_type, s_cmd, s_params, s_result, nvram, regs, drive, timing, unknown_seen, cfg_write, cfg_area, cfg_index, mg } skip { disc });
impl Default for Drive {
    fn default() -> Self {
        Self::new(Timing::Fast)
    }
}
