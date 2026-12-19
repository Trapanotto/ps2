//! VIF0 (0x10003800) / VIF1 (0x10003C00) and their FIFOs (0x10004000 / 0x10005000).
//!
//! The VIFcode decoder is a state machine fed with little-endian 32-bit words; data may arrive
//! split at any word boundary (and UNPACK units at any byte boundary) across calls. When the
//! VIF stalls (i-bit, FBRST.STP / FBK) incoming data is queued and replayed on FBRST.STC.

use crate::bus::Bus;

const STAT_VEW: u32 = 1 << 2;
const STAT_MRK: u32 = 1 << 6;
const STAT_DBF: u32 = 1 << 7;
const STAT_VSS: u32 = 1 << 8;
const STAT_VFS: u32 = 1 << 9;
const STAT_VIS: u32 = 1 << 10;
const STAT_INT: u32 = 1 << 11;
const STAT_ER0: u32 = 1 << 12;
const STAT_ER1: u32 = 1 << 13;
const STAT_FDR: u32 = 1 << 23;

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum St {
    #[default]
    Cmd,
    Mask,
    Row(u8),
    Col(u8),
    /// MPG: `left` bytes to go, `pos` = byte position in micro memory.
    Mpg { left: u32, pos: u32 },
    /// DIRECT/DIRECTHL: bytes still to forward.
    Direct { left: u32 },
    Unpack,
}

#[derive(Default, Clone, Copy)]
struct Unpack {
    /// Destination base (quadword index, TOPS already added).
    addr: u32,
    vn: u32,
    vl: u32,
    usn: bool,
    m: bool,
    /// Bytes per input unit.
    unit: u32,
    /// Writes still to perform (counts filling writes too).
    left: u32,
    /// Slot position (counts skipped slots too).
    pos: u32,
    cl: u32,
    wl: u32,
    filling: bool,
    /// Trailing alignment padding still to swallow.
    pad_left: u32,
}

#[derive(Default)]
pub struct Vif {
    stat: u32,
    err: u32,
    mark: u32,
    cl: u32,
    wl: u32,
    mode: u32,
    num: u32,
    mask: u32,
    code: u32,
    itops: u32,
    base: u32,
    ofst: u32,
    tops: u32,
    /// XITOP / XTOP values (published here; the Vu struct has no fields for them).
    pub itop: u16,
    pub top: u16,
    row: [u32; 4],
    col: [[u32; 4]; 4],
    /// MSKPATH3 bit (VIF1); stored only.
    pub mskpath3: bool,

    st: St,
    up: Unpack,
    pend_irq: bool,
    stalled: bool,
    queue: Vec<u8>,
    ubuf: [u8; 16],
    ublen: usize,
    /// VIF1: a local->host transfer started (or BUSDIR changed) during the current EE slice;
    /// a waiting DMA channel 1 is serviced once the slice has ended (`after_slice`).
    dl_service: bool,
}

impl Vif {
    pub fn new() -> Self {
        Self::default()
    }

    fn reset(&mut self) {
        let keep = (self.base, self.ofst, self.mskpath3);
        let (itop, top) = (self.itop, self.top);
        *self = Self::default();
        self.base = keep.0;
        self.ofst = keep.1;
        self.mskpath3 = keep.2;
        self.itop = itop;
        self.top = top;
    }
}

/// Register read; `n` selects VIF0/VIF1, `addr` is the physical address.
pub fn read(bus: &mut Bus, n: usize, addr: u32) -> u32 {
    let v = &bus.vif[n];
    let off = addr & 0x3F0;
    match off {
        0x00 => {
            let mut s = v.stat & !(STAT_VEW);
            // VPS: 0 idle, 1 waiting for data, 3 stalled with data pending.
            let vps = if v.stalled && !v.queue.is_empty() {
                3
            } else if v.st != St::Cmd {
                1
            } else {
                0
            };
            s |= vps;
            if n == 0 {
                s &= !(STAT_DBF | STAT_FDR);
            } else {
                // FQC: local->host quadwords waiting in the FIFO (it holds 16).
                s |= bus.gs.download_available().min(16) << 24;
            }
            s
        }
        0x10 => 0,
        0x20 => v.err,
        0x30 => v.mark,
        0x40 => v.cl | (v.wl << 8),
        0x50 => v.mode,
        0x60 => v.num,
        0x70 => v.mask,
        0x80 => v.code,
        0x90 => v.itops,
        0xA0 if n == 1 => v.base,
        0xB0 if n == 1 => v.ofst,
        0xC0 if n == 1 => v.tops,
        0xD0 => v.itop as u32,
        0xE0 if n == 1 => v.top as u32,
        0x100..=0x130 => v.row[((off - 0x100) >> 4) as usize],
        0x140..=0x170 => v.col[((off - 0x140) >> 4) as usize][(addr as usize >> 2) & 3],
        _ => 0,
    }
}

pub fn write(bus: &mut Bus, n: usize, addr: u32, val: u32) {
    let off = addr & 0x3F0;
    match off {
        0x00 => {
            if n == 1 {
                let v = &mut bus.vif[n];
                v.stat = (v.stat & !STAT_FDR) | (val & STAT_FDR);
            }
        }
        0x10 => {
            if val & 1 != 0 {
                bus.vif[n].reset();
            }
            let v = &mut bus.vif[n];
            if val & 2 != 0 {
                v.stat |= STAT_VFS;
                v.stalled = true;
            }
            if val & 4 != 0 {
                v.stat |= STAT_VSS;
                v.stalled = true;
            }
            if val & 8 != 0 {
                v.stat &= !(STAT_VSS | STAT_VFS | STAT_VIS | STAT_INT | STAT_ER0 | STAT_ER1);
                v.pend_irq = false;
                if v.stalled {
                    v.stalled = false;
                    let q = std::mem::take(&mut v.queue);
                    process(bus, n, &q);
                }
            }
        }
        0x20 => bus.vif[n].err = val & 7,
        0x30 => {
            let v = &mut bus.vif[n];
            v.mark = val & 0xFFFF;
            v.stat &= !STAT_MRK;
        }
        0x40 => {
            let v = &mut bus.vif[n];
            v.cl = val & 0xFF;
            v.wl = (val >> 8) & 0xFF;
        }
        0x50 => bus.vif[n].mode = val & 3,
        0x60 => bus.vif[n].num = val & 0xFF,
        0x70 => bus.vif[n].mask = val,
        0x80 => bus.vif[n].code = val,
        0x90 => bus.vif[n].itops = val & 0x3FF,
        0xA0 if n == 1 => bus.vif[n].base = val & 0x3FF,
        0xB0 if n == 1 => bus.vif[n].ofst = val & 0x3FF,
        0x100..=0x130 => bus.vif[n].row[((off - 0x100) >> 4) as usize] = val,
        0x140..=0x170 => bus.vif[n].col[((off - 0x140) >> 4) as usize][(addr as usize >> 2) & 3] = val,
        _ => {}
    }
}

/// One quadword written to the VIF FIFO by the EE.
pub fn write_fifo(bus: &mut Bus, n: usize, val: u128) {
    process(bus, n, &val.to_le_bytes());
}

/// One quadword read from the VIF FIFO by the EE: VIF1 hands out GS local->host data while
/// BUSDIR = 1 (0 when there is none, like an empty FIFO).
pub fn read_fifo(bus: &mut Bus, n: usize) -> u128 {
    if n == 1 {
        bus.gs.download_read()
    } else {
        0
    }
}

/// After GS activity (`Bus::sync_gs_irq`): a local->host transfer started or BUSDIR changed.
/// End the EE slice right here (an event at the current cycle) so that nothing reads the FIFO
/// before the data exists (the WebGPU renderer fetches it between slices), and let a waiting
/// VIF1 DMA run after the slice.
pub fn gs_download_event(bus: &mut Bus) {
    if bus.gs.take_download_event() {
        bus.vif[1].dl_service = true;
        bus.sched.schedule(crate::scheduler::Event::Vif(1), 0);
    }
}

/// Between EE slices (`System::run_frame`, after a WebGPU readback has been delivered).
pub fn after_slice(bus: &mut Bus) {
    if std::mem::take(&mut bus.vif[1].dl_service) {
        crate::dmac::service(bus);
    }
}

/// Data arriving from EE DMA channel `n` (0 = VIF0, 1 = VIF1). `data.len()` is a multiple
/// of 4; VIFcode state persists across calls.
pub fn dma_write(bus: &mut Bus, n: usize, data: &[u8]) {
    process(bus, n, data);
}

/// `Event::Vif(n)` fired.
pub fn on_event(_bus: &mut Bus, _n: u8) {}

// ---------------------------------------------------------------------------------------------

fn process(bus: &mut Bus, n: usize, mut d: &[u8]) {
    let _p = crate::sprof::enter(crate::sprof::VIF);
    loop {
        if bus.vif[n].stalled {
            bus.vif[n].queue.extend_from_slice(d);
            return;
        }
        match bus.vif[n].st {
            St::Cmd => {
                if d.len() < 4 {
                    return;
                }
                let w = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                d = &d[4..];
                exec_code(bus, n, w);
            }
            St::Mask | St::Row(_) | St::Col(_) => {
                if d.len() < 4 {
                    return;
                }
                let w = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                d = &d[4..];
                let v = &mut bus.vif[n];
                let done = match v.st {
                    St::Mask => {
                        v.mask = w;
                        true
                    }
                    St::Row(i) => {
                        v.row[i as usize] = w;
                        if i == 3 {
                            true
                        } else {
                            v.st = St::Row(i + 1);
                            false
                        }
                    }
                    St::Col(i) => {
                        v.col[(i >> 2) as usize][(i & 3) as usize] = w;
                        if i == 15 {
                            true
                        } else {
                            v.st = St::Col(i + 1);
                            false
                        }
                    }
                    _ => unreachable!(),
                };
                if done {
                    end_cmd(bus, n);
                }
            }
            St::Mpg { left, pos } => {
                if d.is_empty() {
                    return;
                }
                let code = if n == 0 { &mut bus.vu0.code } else { &mut bus.vu1.code };
                let cmask = code.len() - 1;
                let take = (left as usize).min(d.len()) & !3;
                if take == 0 {
                    return;
                }
                let mut p = pos as usize;
                if p + take <= code.len() {
                    // No wrap-around: one copy.
                    code[p..p + take].copy_from_slice(&d[..take]);
                    p += take;
                } else {
                    for w in d[..take].chunks_exact(4) {
                        let a = p & cmask;
                        code[a..a + 4].copy_from_slice(w);
                        p += 4;
                    }
                }
                if n == 1 {
                    bus.vu1.note_code_write(); // VU1 recompiler: re-validate compiled code
                }
                d = &d[take..];
                let left = left - take as u32;
                if left == 0 {
                    end_cmd(bus, n);
                } else {
                    bus.vif[n].st = St::Mpg { left, pos: (p & cmask) as u32 };
                }
            }
            St::Direct { left } => {
                if d.is_empty() {
                    return;
                }
                let mut left = left as usize;
                let v = &mut bus.vif[n];
                if v.ublen == 0 && d.len() >= 16 {
                    let take = left.min(d.len()) & !15;
                    bus.gs.stats[crate::gs::STAT_PATH2_QW] += (take / 16) as u64;
                    bus.gs.gif_transfer_path(2, &d[..take]);
                    d = &d[take..];
                    left -= take;
                } else {
                    let take = (16 - v.ublen).min(d.len());
                    v.ubuf[v.ublen..v.ublen + take].copy_from_slice(&d[..take]);
                    v.ublen += take;
                    d = &d[take..];
                    if v.ublen == 16 {
                        v.ublen = 0;
                        let q = v.ubuf;
                        bus.gs.stats[crate::gs::STAT_PATH2_QW] += 1;
                        bus.gs.gif_transfer_path(2, &q);
                        left -= 16;
                    }
                }
                bus.sync_gs_irq();
                if left == 0 {
                    end_cmd(bus, n);
                } else {
                    bus.vif[n].st = St::Direct { left: left as u32 };
                }
            }
            St::Unpack => {
                if unpack_step(bus, n, &mut d) {
                    end_cmd(bus, n);
                } else {
                    return;
                }
            }
        }
    }
}

/// Command finished: go back to VIFcode decoding and take a pending i-bit stall.
fn end_cmd(bus: &mut Bus, n: usize) {
    let v = &mut bus.vif[n];
    v.st = St::Cmd;
    if v.pend_irq {
        v.pend_irq = false;
        v.stat |= STAT_INT | STAT_VIS;
        v.stalled = true;
        bus.intc.raise(if n == 0 { crate::intc::INT_VIF0 } else { crate::intc::INT_VIF1 });
    }
}

fn exec_code(bus: &mut Bus, n: usize, w: u32) {
    let v = &mut bus.vif[n];
    v.code = w;
    let cmd = (w >> 24) & 0x7F;
    let imm = w & 0xFFFF;
    let num = (w >> 16) & 0xFF;
    if w >> 31 != 0 && v.err & 1 == 0 {
        v.pend_irq = true;
    }
    match cmd {
        0x00 => {}
        0x01 => {
            v.cl = imm & 0xFF;
            v.wl = imm >> 8;
        }
        0x02 if n == 1 => {
            v.ofst = imm & 0x3FF;
            v.stat &= !STAT_DBF;
            v.tops = v.base;
        }
        0x03 if n == 1 => v.base = imm & 0x3FF,
        0x04 => v.itops = imm & 0x3FF,
        0x05 => v.mode = imm & 3,
        0x06 if n == 1 => v.mskpath3 = imm & 0x8000 != 0,
        0x07 => {
            v.mark = imm;
            v.stat |= STAT_MRK;
        }
        0x10 | 0x11 | 0x13 => {}
        0x14 | 0x15 => {
            start_vu(bus, n, Some(imm * 8));
        }
        0x17 => start_vu(bus, n, None),
        0x20 => {
            v.st = St::Mask;
            return;
        }
        0x30 => {
            v.st = St::Row(0);
            return;
        }
        0x31 => {
            v.st = St::Col(0);
            return;
        }
        0x4A => {
            let words = if num == 0 { 256 } else { num };
            let len = if n == 0 { 0x1000 } else { 0x4000 };
            v.st = St::Mpg { left: words * 8, pos: (imm * 8) & (len - 1) };
            return;
        }
        0x50 | 0x51 if n == 1 => {
            let q = if imm == 0 { 65536 } else { imm };
            v.st = St::Direct { left: q * 16 };
            v.ublen = 0;
            return;
        }
        0x60..=0x7F => {
            let vn = (cmd >> 2) & 3;
            let vl = cmd & 3;
            if vl == 3 && vn != 3 {
                bad_code(bus, n);
                return;
            }
            let numw = if num == 0 { 256 } else { num };
            let (mut cl, mut wl) = (v.cl, v.wl);
            if wl == 0 {
                cl = 1;
                wl = 1;
            }
            let filling = cl < wl;
            let reads = if filling { numw / wl * cl + (numw % wl).min(cl) } else { numw };
            let unit = if vl == 3 { 2 } else { (vn + 1) * (4 >> vl) };
            let total = reads * unit;
            let flg = imm & 0x8000 != 0;
            let mut addr = imm & 0x3FF;
            if n == 1 && flg {
                addr += v.tops;
            }
            v.up = Unpack {
                addr,
                vn,
                vl,
                usn: imm & 0x4000 != 0,
                m: cmd & 0x10 != 0,
                unit,
                left: numw,
                pos: 0,
                cl,
                wl,
                filling,
                pad_left: (4 - (total & 3)) & 3,
            };
            v.num = numw & 0xFF;
            v.ublen = 0;
            v.st = St::Unpack;
            return;
        }
        _ => {
            bad_code(bus, n);
            return;
        }
    }
    end_cmd(bus, n);
}

fn bad_code(bus: &mut Bus, n: usize) {
    let v = &mut bus.vif[n];
    v.stat |= STAT_ER1;
    if v.err & 4 == 0 {
        v.pend_irq = true;
    }
    end_cmd(bus, n);
}

/// Double-buffer swap (VIF1) and micro program start.
fn start_vu(bus: &mut Bus, n: usize, start: Option<u32>) {
    let v = &mut bus.vif[n];
    if n == 1 {
        v.top = v.tops as u16;
        let add = if v.stat & STAT_DBF != 0 { 0 } else { v.ofst };
        v.tops = (v.base + add) & 0x3FF;
        v.stat ^= STAT_DBF;
    }
    v.itop = v.itops as u16;
    let (top, itop) = (v.top, v.itop);
    let vu = if n == 0 { &mut bus.vu0 } else { &mut bus.vu1 };
    vu.top = top;
    vu.itop = itop;
    let t = bus.gs.prof.start();
    crate::vu::run(bus, n, start);
    if n == 1 {
        bus.gs.prof.stop(crate::gs::prof::P_VU1, t);
    }
}

#[inline]
fn decode(vn: u32, vl: u32, usn: bool, b: &[u8]) -> [u32; 4] {
    if vl == 3 {
        let v = u16::from_le_bytes([b[0], b[1]]) as u32;
        return [(v & 31) << 3, ((v >> 5) & 31) << 3, ((v >> 10) & 31) << 3, ((v >> 15) & 1) << 7];
    }
    let mut o = [0u32; 4];
    for (c, o) in o.iter_mut().enumerate().take(vn as usize + 1) {
        *o = match vl {
            0 => u32::from_le_bytes([b[c * 4], b[c * 4 + 1], b[c * 4 + 2], b[c * 4 + 3]]),
            1 => {
                let x = u16::from_le_bytes([b[c * 2], b[c * 2 + 1]]);
                if usn {
                    x as u32
                } else {
                    x as i16 as i32 as u32
                }
            }
            _ => {
                if usn {
                    b[c] as u32
                } else {
                    b[c] as i8 as i32 as u32
                }
            }
        };
    }
    if vn == 0 {
        o = [o[0]; 4];
    }
    o
}

/// Run the UNPACK as far as the available input allows. Returns true when complete.
fn unpack_step(bus: &mut Bus, n: usize, d: &mut &[u8]) -> bool {
    let Bus { vif, vu0, vu1, .. } = bus;
    let v = &mut vif[n];
    let mem: &mut [u8] = if n == 0 { &mut vu0.data } else { &mut vu1.data };
    let qmask = (mem.len() >> 4) as u32 - 1;
    let mut up = v.up;
    let unit = up.unit as usize;
    let (mode, mask, col) = (v.mode, v.mask, v.col);
    while up.left > 0 {
        let (p, fill) = if up.filling {
            let p = up.pos % up.wl;
            (p, p >= up.cl)
        } else {
            let p = up.pos % up.cl;
            if p >= up.wl {
                up.pos += 1;
                continue;
            }
            (p, false)
        };
        let vals = if fill {
            [0u32; 4]
        } else if v.ublen == 0 && d.len() >= unit {
            let r = decode(up.vn, up.vl, up.usn, &d[..unit]);
            *d = &d[unit..];
            r
        } else {
            let take = (unit - v.ublen).min(d.len());
            v.ubuf[v.ublen..v.ublen + take].copy_from_slice(&d[..take]);
            v.ublen += take;
            *d = &d[take..];
            if v.ublen < unit {
                v.up = up;
                v.num = up.left & 0xFF;
                return false;
            }
            v.ublen = 0;
            decode(up.vn, up.vl, up.usn, &v.ubuf[..unit])
        };
        let j = p.min(3) as usize;
        let qa = ((up.addr + up.pos) & qmask) as usize * 16;
        if !up.m && (mode == 0 || mode == 3) {
            // Common case (no write mask, no row arithmetic): the quadword as decoded.
            let q = &mut mem[qa..qa + 16];
            for (c, x) in vals.iter().enumerate() {
                q[c * 4..c * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            up.pos += 1;
            up.left -= 1;
            continue;
        }
        for (c, &x) in vals.iter().enumerate() {
            let sel = if up.m { (mask >> (j * 8 + c * 2)) & 3 } else { 0 };
            let out = match sel {
                0 => match mode {
                    1 => x.wrapping_add(v.row[c]),
                    2 => {
                        v.row[c] = v.row[c].wrapping_add(x);
                        v.row[c]
                    }
                    _ => x,
                },
                1 => v.row[c],
                2 => col[j][c],
                _ => continue,
            };
            mem[qa + c * 4..qa + c * 4 + 4].copy_from_slice(&out.to_le_bytes());
        }
        up.pos += 1;
        up.left -= 1;
    }
    let take = (up.pad_left as usize).min(d.len());
    *d = &d[take..];
    up.pad_left -= take as u32;
    v.up = up;
    v.num = 0;
    up.pad_left == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Bus;

    const V1: u32 = 0x1000_3C00;

    fn bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn feed(bus: &mut Bus, n: usize, w: &[u32]) {
        dma_write(bus, n, &bytes(w));
    }
    fn code(cmd: u32, num: u32, imm: u32) -> u32 {
        (cmd << 24) | (num << 16) | imm
    }
    fn qw(bus: &Bus, i: usize) -> [u32; 4] {
        let d = &bus.vu1.data[i * 16..i * 16 + 16];
        let mut o = [0u32; 4];
        for c in 0..4 {
            o[c] = u32::from_le_bytes([d[c * 4], d[c * 4 + 1], d[c * 4 + 2], d[c * 4 + 3]]);
        }
        o
    }
    fn clear(bus: &mut Bus) {
        bus.vu1.data.iter_mut().for_each(|b| *b = 0);
    }

    #[test]
    fn simple_registers() {
        let mut bus = Bus::new();
        feed(&mut bus, 1, &[code(0x01, 0, 0x0204), code(0x05, 0, 2), code(0x20, 0, 0), 0xAABBCCDD]);
        assert_eq!(read(&mut bus, 1, V1 + 0x40), 0x0204);
        assert_eq!(read(&mut bus, 1, V1 + 0x50), 2);
        assert_eq!(read(&mut bus, 1, V1 + 0x70), 0xAABBCCDD);
        feed(&mut bus, 1, &[code(0x30, 0, 0), 1, 2, 3, 4, code(0x31, 0, 0)]);
        for i in 0..16 {
            feed(&mut bus, 1, &[100 + i]);
        }
        assert_eq!(read(&mut bus, 1, V1 + 0x110), 2);
        assert_eq!(read(&mut bus, 1, V1 + 0x130), 4);
        assert_eq!(read(&mut bus, 1, V1 + 0x140), 100);
        assert_eq!(read(&mut bus, 1, V1 + 0x174), 113);
        feed(&mut bus, 1, &[code(0x07, 0, 0x1234), code(0x04, 0, 0x55)]);
        assert_eq!(read(&mut bus, 1, V1 + 0x30), 0x1234);
        assert_eq!(read(&mut bus, 1, V1) & STAT_MRK, STAT_MRK);
        assert_eq!(read(&mut bus, 1, V1 + 0x90), 0x55);
        write(&mut bus, 1, V1 + 0x30, 0);
        assert_eq!(read(&mut bus, 1, V1) & STAT_MRK, 0);
    }

    #[test]
    fn mpg_loads_micro_memory() {
        let mut bus = Bus::new();
        feed(&mut bus, 1, &[code(0x4A, 2, 1), 0x11, 0x22, 0x33, 0x44]);
        assert_eq!(&bus.vu1.code[8..12], &0x11u32.to_le_bytes());
        assert_eq!(&bus.vu1.code[20..24], &0x44u32.to_le_bytes());
        assert_eq!(read(&mut bus, 1, V1) & 3, 0);
    }

    fn one(bus: &mut Bus, cmd: u32, imm: u32, num: u32, data: &[u8]) {
        let mut b = bytes(&[code(cmd, num, imm)]);
        b.extend_from_slice(data);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        dma_write(bus, 1, &b);
    }

    #[test]
    fn unpack_families() {
        let mut bus = Bus::new();
        one(&mut bus, 0x60, 0, 2, &[1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(qw(&bus, 0), [1; 4]);
        assert_eq!(qw(&bus, 1), [0xFFFF_FFFF; 4]);
        clear(&mut bus);
        one(&mut bus, 0x61, 0, 2, &[0xFE, 0xFF, 5, 0]);
        assert_eq!(qw(&bus, 0), [0xFFFF_FFFE; 4]);
        assert_eq!(qw(&bus, 1), [5; 4]);
        clear(&mut bus);
        one(&mut bus, 0x62, 0, 3, &[0x80, 7, 9]);
        assert_eq!(qw(&bus, 0), [0xFFFF_FF80; 4]);
        assert_eq!(qw(&bus, 2), [9; 4]);
        clear(&mut bus);
        one(&mut bus, 0x64, 0, 1, &[1, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(qw(&bus, 0), [1, 2, 0, 0]);
        clear(&mut bus);
        one(&mut bus, 0x65, 0, 1, &[1, 0, 0xFF, 0xFF]);
        assert_eq!(qw(&bus, 0), [1, 0xFFFF_FFFF, 0, 0]);
        clear(&mut bus);
        one(&mut bus, 0x66, 0, 1, &[3, 0xFF]);
        assert_eq!(qw(&bus, 0), [3, 0xFFFF_FFFF, 0, 0]);
        clear(&mut bus);
        one(&mut bus, 0x68, 0, 1, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 0]);
        clear(&mut bus);
        one(&mut bus, 0x69, 0, 1, &[1, 0, 2, 0, 3, 0]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 0]);
        clear(&mut bus);
        one(&mut bus, 0x6A, 0, 1, &[1, 2, 3]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 0]);
        clear(&mut bus);
        one(&mut bus, 0x6C, 0, 1, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 4]);
        clear(&mut bus);
        one(&mut bus, 0x6D, 0, 1, &[1, 0, 2, 0, 3, 0, 4, 0]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 4]);
        clear(&mut bus);
        one(&mut bus, 0x6E, 0, 1, &[1, 2, 3, 0x84]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 0xFFFF_FF84]);
        clear(&mut bus);
        // V4-5: r=31 g=0 b=31 a=1
        let px: u16 = 31 | (31 << 10) | (1 << 15);
        one(&mut bus, 0x6F, 0, 1, &px.to_le_bytes());
        assert_eq!(qw(&bus, 0), [0xF8, 0, 0xF8, 0x80]);
        // The padding word was swallowed: next code decodes normally.
        feed(&mut bus, 1, &[code(0x07, 0, 9)]);
        assert_eq!(read(&mut bus, 1, V1 + 0x30), 9);
    }

    #[test]
    fn unpack_usn_flg_tops() {
        let mut bus = Bus::new();
        one(&mut bus, 0x66, 0x4000 | 3, 1, &[0xFE, 0x80]);
        assert_eq!(qw(&bus, 3), [0xFE, 0x80, 0, 0]);
        // BASE=0x10, OFFSET=0x20 => TOPS=0x10
        feed(&mut bus, 1, &[code(0x03, 0, 0x10), code(0x02, 0, 0x20)]);
        assert_eq!(read(&mut bus, 1, V1 + 0xC0), 0x10);
        one(&mut bus, 0x60, 0x8000 | 2, 1, &[7, 0, 0, 0]);
        assert_eq!(qw(&bus, 0x12), [7; 4]);
    }

    #[test]
    fn masked_unpack_with_row_col_and_modes() {
        let mut bus = Bus::new();
        feed(&mut bus, 1, &[code(0x30, 0, 0), 10, 20, 30, 40]);
        feed(&mut bus, 1, &[code(0x31, 0, 0)]);
        feed(&mut bus, 1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        // write cycle 0: X=data, Y=row, Z=col, W=protect
        feed(&mut bus, 1, &[code(0x20, 0, 0), 0b11_10_01_00]);
        // pre-fill dest so protect is visible
        one(&mut bus, 0x6C, 0, 1, &bytes(&[0xAA; 4]));
        assert_eq!(qw(&bus, 0), [0xAA; 4]);
        one(&mut bus, 0x7C, 0, 1, &bytes(&[0x55, 0x66, 0x77, 0x88]));
        assert_eq!(qw(&bus, 0), [0x55, 20, 3, 0xAA]);
        // Mode 1: data + row (all unmasked)
        feed(&mut bus, 1, &[code(0x05, 0, 1)]);
        one(&mut bus, 0x6C, 1, 1, &bytes(&[1, 1, 1, 1]));
        assert_eq!(qw(&bus, 1), [11, 21, 31, 41]);
        // Mode 2: row accumulates
        feed(&mut bus, 1, &[code(0x05, 0, 2)]);
        one(&mut bus, 0x6C, 1, 1, &bytes(&[1, 1, 1, 1]));
        assert_eq!(qw(&bus, 1), [11, 21, 31, 41]);
        assert_eq!(read(&mut bus, 1, V1 + 0x100), 11);
    }

    #[test]
    fn skipping_and_filling_writes() {
        let mut bus = Bus::new();
        // CL=4, WL=2: 4 vectors land at qw 0,1,4,5.
        feed(&mut bus, 1, &[code(0x01, 0, 0x0204)]);
        let d: Vec<u32> = (1..=16).collect();
        one(&mut bus, 0x6C, 0, 4, &bytes(&d));
        assert_eq!(qw(&bus, 0), [1, 2, 3, 4]);
        assert_eq!(qw(&bus, 1), [5, 6, 7, 8]);
        assert_eq!(qw(&bus, 2), [0; 4]);
        assert_eq!(qw(&bus, 4), [9, 10, 11, 12]);
        assert_eq!(qw(&bus, 5), [13, 14, 15, 16]);
        clear(&mut bus);
        // CL=1, WL=3, mode 1 with row: fill writes come from row; 3 writes = 1 read.
        feed(&mut bus, 1, &[code(0x01, 0, 0x0301), code(0x05, 0, 1), code(0x30, 0, 0), 100, 200, 300, 400]);
        one(&mut bus, 0x60, 0, 3, &[5, 0, 0, 0]);
        assert_eq!(qw(&bus, 0), [105, 205, 305, 405]);
        assert_eq!(qw(&bus, 1), [100, 200, 300, 400]);
        assert_eq!(qw(&bus, 2), [100, 200, 300, 400]);
    }

    #[test]
    fn split_unpack() {
        let mut bus = Bus::new();
        let d: Vec<u32> = (1..=8).collect();
        let mut all = bytes(&[code(0x6C, 2, 0)]);
        all.extend(bytes(&d));
        // split after 3 words
        dma_write(&mut bus, 1, &all[..12]);
        assert_ne!(read(&mut bus, 1, V1) & 3, 0);
        dma_write(&mut bus, 1, &all[12..]);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 4]);
        assert_eq!(qw(&bus, 1), [5, 6, 7, 8]);
        // 3-byte units across word boundary
        clear(&mut bus);
        let mut all = bytes(&[code(0x6A, 3, 0)]);
        all.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0]);
        dma_write(&mut bus, 1, &all[..8]);
        dma_write(&mut bus, 1, &all[8..]);
        assert_eq!(qw(&bus, 1), [4, 5, 6, 0]);
        assert_eq!(qw(&bus, 2), [7, 8, 9, 0]);
    }

    #[test]
    fn direct_forwards_to_gif() {
        let mut bus = Bus::new();
        // GIF packet: A+D, 5 regs: FRAME_1, SCISSOR_1, PRIM, RGBAQ, XYZ2 x2 -> sprite
        let ad = |r: u64, v: u64| [v as u32, (v >> 32) as u32, r as u32, 0u32];
        let xyz = |x: u32, y: u32| ((x << 4) as u64) | (((y << 4) as u64) << 16);
        let mut w: Vec<u32> = vec![code(0x50, 0, 8)];
        w.extend_from_slice(&[7 | 0x8000, 1 << 28, 0xE, 0]); // NLOOP=7, EOP, packed NREG=1 (A+D)
        w.extend_from_slice(&ad(0x4C, 10 << 16));
        w.extend_from_slice(&ad(0x4E, 1 << 32));
        w.extend_from_slice(&ad(0x40, 639 << 16 | (447u64 << 48)));
        w.extend_from_slice(&ad(0x00, 6));
        w.extend_from_slice(&ad(0x01, 0x10 | 0x20 << 8 | 0x30 << 16 | 0x80 << 24 | (0x3F80_0000u64 << 32)));
        w.extend_from_slice(&ad(0x05, xyz(2, 2)));
        w.extend_from_slice(&ad(0x05, xyz(6, 6)));
        // split in the middle of a quadword
        let b = bytes(&w);
        dma_write(&mut bus, 1, &b[..38]);
        dma_write(&mut bus, 1, &b[38..]);
        let p = crate::gs::vram::read_pixel(&bus.gs.vram, crate::gs::vram::PSMCT32, 0, 10, 3, 3);
        assert_eq!(p, 0x8030_2010);
        let p = crate::gs::vram::read_pixel(&bus.gs.vram, crate::gs::vram::PSMCT32, 0, 10, 6, 6);
        assert_eq!(p, 0);
    }

    #[test]
    fn interrupt_stall_and_resume() {
        let mut bus = Bus::new();
        feed(&mut bus, 1, &[code(0x07, 0, 1) | 0x8000_0000, code(0x07, 0, 2), code(0x07, 0, 3)]);
        assert_eq!(read(&mut bus, 1, V1 + 0x30), 1);
        let s = read(&mut bus, 1, V1);
        assert_eq!(s & (STAT_INT | STAT_VIS), STAT_INT | STAT_VIS);
        write(&mut bus, 1, V1 + 0x10, 8); // STC
        assert_eq!(read(&mut bus, 1, V1 + 0x30), 3);
        assert_eq!(read(&mut bus, 1, V1) & (STAT_INT | STAT_VIS), 0);
        // MII masks the interrupt.
        write(&mut bus, 1, V1 + 0x20, 1);
        feed(&mut bus, 1, &[code(0x07, 0, 5) | 0x8000_0000, code(0x07, 0, 6)]);
        assert_eq!(read(&mut bus, 1, V1 + 0x30), 6);
        // Stall in the middle of a packet resumes in order.
        write(&mut bus, 1, V1 + 0x20, 0);
        feed(&mut bus, 1, &[code(0x00, 0, 0) | 0x8000_0000, code(0x6C, 1, 0), 1, 2, 3, 4]);
        assert_eq!(qw(&bus, 0), [0; 4]);
        write(&mut bus, 1, V1 + 0x10, 8);
        assert_eq!(qw(&bus, 0), [1, 2, 3, 4]);
    }

    #[test]
    fn mscal_double_buffer() {
        let mut bus = Bus::new();
        feed(&mut bus, 1, &[code(0x03, 0, 0x10), code(0x02, 0, 0x20), code(0x04, 0, 0x7)]);
        feed(&mut bus, 1, &[code(0x14, 0, 0)]);
        assert_eq!(bus.vif[1].top, 0x10);
        assert_eq!(bus.vif[1].itop, 7);
        assert_eq!(read(&mut bus, 1, V1 + 0xC0), 0x30);
        assert_eq!(read(&mut bus, 1, V1) & STAT_DBF, STAT_DBF);
        feed(&mut bus, 1, &[code(0x17, 0, 0)]);
        assert_eq!(bus.vif[1].top, 0x30);
        assert_eq!(read(&mut bus, 1, V1 + 0xC0), 0x10);
        assert_eq!(read(&mut bus, 1, V1) & STAT_DBF, 0);
    }

    /// GS local->host data through the VIF1 FIFO: VIF1 DMA (CHCR.DIR = 0) started before the
    /// transfer waits for it, a partial DMA leaves the rest for EE FIFO reads, VIF1_STAT.FQC
    /// and BUSDIR behave.
    #[test]
    fn gs_download_via_dma_and_fifo() {
        let mut bus = Bus::new();
        let ad = |regs: &[(u64, u64)]| {
            let mut p = Vec::new();
            p.extend_from_slice(&(regs.len() as u64 | 1 << 15 | 1 << 60).to_le_bytes());
            p.extend_from_slice(&0xEu64.to_le_bytes());
            for &(r, v) in regs {
                p.extend_from_slice(&v.to_le_bytes());
                p.extend_from_slice(&r.to_le_bytes());
            }
            p
        };
        // Upload 8x8 CT32 at block 0x100 (values = index).
        let up = ad(&[(0x50, (0x100u64 << 32) | (1 << 48)), (0x51, 0), (0x52, 8 | (8 << 32)), (0x53, 0)]);
        bus.gs.gif_transfer(&up);
        let mut img = Vec::new();
        img.extend_from_slice(&(16u64 | 1 << 15 | 2 << 58).to_le_bytes());
        img.extend_from_slice(&0u64.to_le_bytes());
        for i in 0..64u32 {
            img.extend_from_slice(&(0x5000_0000 + i).to_le_bytes());
        }
        bus.gs.gif_transfer(&img);

        bus.write32(0x1000_E000, 1); // DMAE
        bus.write64(0x1200_1040, 1); // BUSDIR
        // VIF1 DMA to memory first: 10 quadwords to 0x8000.
        bus.write32(0x1000_9010, 0x8000);
        bus.write32(0x1000_9020, 10);
        bus.write32(0x1000_9000, 0x100);
        assert_eq!(bus.read32(0x1000_9020), 10, "waits for data");
        assert_eq!(bus.read32(0x1000_9000) & 0x100, 0x100);
        // TRXDIR = 1 for the 8x8 rectangle: 16 quadwords.
        bus.gs.gif_transfer(&ad(&[(0x50, 0x100 | (1 << 16)), (0x51, 0), (0x52, 8 | (8 << 32)), (0x53, 1)]));
        bus.sync_gs_irq();
        after_slice(&mut bus);
        assert_eq!(bus.read32(0x1000_9020), 0);
        for i in 0..40u32 {
            let a = 0x8000 + i as usize * 4;
            assert_eq!(u32::from_le_bytes(bus.ram[a..a + 4].try_into().unwrap()), 0x5000_0000 + i);
        }
        // 6 quadwords left: FQC, then EE FIFO reads.
        assert_eq!((bus.read32(V1) >> 24) & 0x1F, 6);
        let q = bus.read128(0x1000_5000);
        assert_eq!(q as u32, 0x5000_0000 + 40);
        assert_eq!((bus.read32(V1) >> 24) & 0x1F, 5);
        bus.write64(0x1200_1040, 0); // BUSDIR back: FIFO looks empty
        assert_eq!((bus.read32(V1) >> 24) & 0x1F, 0);
        assert_eq!(bus.read128(0x1000_5000), 0);
        bus.write64(0x1200_1040, 1);
        assert_eq!(bus.read128(0x1000_5000) as u32, 0x5000_0000 + 44);
    }
}

impl Vif {
    /// Diagnostics: decoder state, last VIFcode, stall / queue.
    pub fn describe(&self) -> String {
        format!(
            "stat {:08x} err {:x} code {:08x} st {} stalled {} pend_irq {} queue {} B cl/wl {}/{} mode {} itops {:x} top {:x} tops {:x} base {:x} ofst {:x}",
            self.stat,
            self.err,
            self.code,
            match self.st {
                St::Cmd => "cmd",
                St::Mask => "mask",
                St::Row(_) => "row",
                St::Col(_) => "col",
                St::Mpg { .. } => "mpg",
                St::Direct { .. } => "direct",
                St::Unpack => "unpack",
            },
            self.stalled,
            self.pend_irq,
            self.queue.len(),
            self.cl,
            self.wl,
            self.mode,
            self.itops,
            self.top,
            self.tops,
            self.base,
            self.ofst
        )
    }
}

// ---- save states (`crate::savestate`) ----
crate::savestate::snap_struct!(Vif {
    stat, err, mark, cl, wl, mode, num, mask, code, itops, base, ofst, tops, itop, top, row, col, mskpath3,
    st, up, pend_irq, stalled, queue, ubuf, ublen, dl_service
});
crate::savestate::snap_struct!(Unpack { addr, vn, vl, usn, m, unit, left, pos, cl, wl, filling, pad_left });
impl crate::savestate::Snap for St {
    fn save(&self, w: &mut crate::savestate::Writer) {
        let t: (u8, u32, u32) = match *self {
            St::Cmd => (0, 0, 0),
            St::Mask => (1, 0, 0),
            St::Row(n) => (2, n as u32, 0),
            St::Col(n) => (3, n as u32, 0),
            St::Mpg { left, pos } => (4, left, pos),
            St::Direct { left } => (5, left, 0),
            St::Unpack => (6, 0, 0),
        };
        crate::savestate::Snap::save(&t, w);
    }
    fn load(&mut self, r: &mut crate::savestate::Reader) -> crate::savestate::Res {
        let mut t = (0u8, 0u32, 0u32);
        crate::savestate::Snap::load(&mut t, r)?;
        *self = match t {
            (0, ..) => St::Cmd,
            (1, ..) => St::Mask,
            (2, n, _) => St::Row(n as u8),
            (3, n, _) => St::Col(n as u8),
            (4, left, pos) => St::Mpg { left, pos },
            (5, left, _) => St::Direct { left },
            (6, ..) => St::Unpack,
            _ => return Err("save state: bad VIF state tag".into()),
        };
        Ok(())
    }
}
