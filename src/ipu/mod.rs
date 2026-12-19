//! IPU (image processing unit, MPEG-1/2 decoder): registers 0x10002000..0x10002030, input
//! FIFO 0x10007010 (EE writes), output FIFO 0x10007000 (EE reads), DMA channels 4 (toIPU,
//! pulled by the IPU) and 3 (fromIPU, fed by the IPU), INTC line 8.
//!
//! # Model
//!
//! * **Input.** `inbuf` holds the quadwords that the IPU has taken in and not fully consumed:
//!   the decoder's current and next quadword (IPU_BP.FP, up to 2) and the input FIFO
//!   (IFC, up to 8). The read pointer `rd` is a bit offset into it (always inside the first
//!   quadword after a commit, = IPU_BP.BP). Before every unit of work, and whenever the IPU
//!   is kicked, the buffer is topped up to 10 quadwords from the toIPU DMA channel, like the
//!   hardware DMA keeps the FIFO full. Data is pulled from RAM only when there is room, so
//!   D4_MADR / D4_QWC advance as the IPU consumes data.
//! * **Commands** run in units: one macroblock for IDEC / CSC / PACK, the whole command for
//!   the others. A unit is decoded transactionally from `rd`: if the input runs dry
//!   (`Stop::Starve`), nothing is committed, more data is pulled (exactly what the decoder
//!   found missing) and the unit is retried; if no more data can be had the command waits
//!   until the EE writes the input FIFO or a toIPU DMA starts. A unit that needs more than
//!   the 10 visible quadwords pulls them into the hidden part of `inbuf` (the hardware keeps
//!   that information in its decoder pipeline); IPU_BP / IPU_CTRL report at most 2 + 8.
//! * **Output** of a unit goes to `outq`; it drains into the fromIPU DMA channel as long as
//!   that runs. The next unit starts only when `outq` is empty; a command is complete when
//!   its last unit is done and at most 8 quadwords (the output FIFO) remain. IPU_CTRL.OFC
//!   shows at most 8.
//! * **Timing.** Each unit costs a fixed number of EE cycles (`COST_*`, a guess, not
//!   measured). The IPU has its own clock `clock`: a unit starts at max(clock, now) and ends
//!   cost cycles later. Data moves immediately, but BUSY clears and the IPU interrupt is
//!   raised by `Event::Ipu` at the end time of the command's last unit; DMA completions
//!   (D3 / D4 STR clear, D_STAT) are scheduled no earlier than the IPU clock. All progress is
//!   triggered by EE stores to IPU / DMAC registers and by scheduler events, so it happens
//!   at the same cycle in step, block and JIT modes. Exception: an EE read of the output
//!   FIFO can let a stalled command continue; an event scheduled by that is seen at the next
//!   block boundary in block / JIT mode (loads do not end blocks). Games normally drain the
//!   IPU by DMA.
//!
//! Decoding follows ISO/IEC 13818-2 (MPEG-2) / 11172-2 (MPEG-1): VLC tables in `vlc`,
//! inverse quantisation with the loaded matrices and mismatch control (MPEG-2) or
//! oddification (MPEG-1), zigzag / alternate scan, IDCT in `idct`, colour conversion in
//! `csc`. Not modelled: concealment motion vectors in IDEC, 4:2:2 / 4:4:4, the exact
//! hardware CSC coefficients and dither matrix.

pub mod csc;
pub mod idct;
pub mod vlc;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use crate::bus::Bus;
use crate::scheduler::Event;
use csc::Thresholds;
use vlc::{tables, K_BAD, K_COEF, K_EOB, K_ESC};

pub const IPU_CMD: u32 = 0x1000_2000;
pub const IPU_CTRL: u32 = 0x1000_2010;
pub const IPU_BP: u32 = 0x1000_2020;
pub const IPU_TOP: u32 = 0x1000_2030;
pub const IPU_OUT_FIFO: u32 = 0x1000_7000;
pub const IPU_IN_FIFO: u32 = 0x1000_7010;

/// IPU_CTRL fields.
const CTRL_CBP_SHIFT: u32 = 8;
const CTRL_ECD: u32 = 1 << 14;
const CTRL_SCD: u32 = 1 << 15;
const CTRL_IDP_SHIFT: u32 = 16;
const CTRL_AS: u32 = 1 << 20;
const CTRL_IVF: u32 = 1 << 21;
const CTRL_QST: u32 = 1 << 22;
const CTRL_MP1: u32 = 1 << 23;
const CTRL_PCT_SHIFT: u32 = 24;
const CTRL_RST: u32 = 1 << 30;
/// Bits software can write (IDP, AS, IVF, QST, MP1, PCT).
const CTRL_WRITABLE: u32 = 0x0773_0000;

/// Input quadwords held by the IPU at most outside a command unit (2 decoder + 8 FIFO).
const IN_DEPTH: usize = 10;
/// Output FIFO depth in quadwords.
const OUT_DEPTH: usize = 8;

/// Cost of a unit of work in EE cycles (guesses; the hardware decodes roughly one
/// macroblock per 1000-2000 bus cycles, enough for MP@ML in real time).
const COST_SIMPLE: u64 = 8;
const COST_VLC: u64 = 16;
const COST_SETIQ: u64 = 64;
const COST_SETVQ: u64 = 32;
const COST_MB_BASE: u64 = 128;
const COST_BLOCK: u64 = 256;
const COST_CSC_MB: u64 = 512;
const COST_PACK_MB: u64 = 384;

pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57,
    50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
pub const ALTERNATE: [u8; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19, 27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28,
    5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53, 61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];
/// Default intra quantiser matrix (raster order).
pub const DEFAULT_INTRA: [u8; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29, 34, 37, 40, 22, 26,
    27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
];
/// Non-linear quantiser_scale (q_scale_type = 1).
const NONLINEAR_QS: [i32; 32] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 104, 112];

// ---- bitstream reader -------------------------------------------------------------------

/// Why a unit stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The stream ends before bit position `.0` (relative to the buffer start).
    Starve(usize),
    /// Invalid code or coefficient overflow (IPU_CTRL.ECD).
    Bad,
}
pub type R<T> = Result<T, Stop>;

/// MSB-first bit reader over the IPU input buffer (bytes in memory order).
pub struct Reader<'a> {
    buf: &'a [u8],
    pub pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }
    /// Bits available after the read position.
    #[inline]
    pub fn avail(&self) -> usize {
        (self.buf.len() * 8).saturating_sub(self.pos)
    }
    /// Next 32 bits, zero-padded past the end of the data.
    #[inline]
    pub fn peek(&self) -> u32 {
        let i = self.pos >> 3;
        let w = if i + 8 <= self.buf.len() {
            u64::from_be_bytes(self.buf[i..i + 8].try_into().unwrap())
        } else {
            let mut b = [0u8; 8];
            let n = self.buf.len().saturating_sub(i).min(8);
            if n > 0 {
                b[..n].copy_from_slice(&self.buf[i..i + n]);
            }
            u64::from_be_bytes(b)
        };
        ((w << (self.pos & 7)) >> 32) as u32
    }
    #[inline]
    pub fn need(&self, n: u32) -> R<()> {
        let p = self.pos + n as usize;
        if p > self.buf.len() * 8 {
            Err(Stop::Starve(p))
        } else {
            Ok(())
        }
    }
    #[inline]
    pub fn skip(&mut self, n: u32) -> R<()> {
        self.need(n)?;
        self.pos += n as usize;
        Ok(())
    }
    /// Read `n` (0..=32) bits.
    #[inline]
    pub fn get(&mut self, n: u32) -> R<u32> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.peek() >> (32 - n);
        self.skip(n)?;
        Ok(v)
    }
    pub fn bytes(&mut self, out: &mut [u8]) -> R<()> {
        self.need(out.len() as u32 * 8)?;
        if self.pos & 7 == 0 {
            let i = self.pos >> 3;
            out.copy_from_slice(&self.buf[i..i + out.len()]);
            self.pos += out.len() * 8;
        } else {
            for b in out.iter_mut() {
                *b = self.get(8)? as u8;
            }
        }
        Ok(())
    }
    /// Next 23 bits are zero (a start code prefix follows).
    pub fn at_start_code(&self) -> R<bool> {
        self.need(23)?;
        Ok(self.peek() >> 9 == 0)
    }
}

// ---- macroblock decoding ----------------------------------------------------------------

/// Decoding parameters from IPU_CTRL and the loaded matrices.
#[derive(Clone)]
pub struct Params {
    pub idp: u32,
    pub alt_scan: bool,
    pub ivf: bool,
    pub qst: bool,
    pub mpeg1: bool,
    pub pct: u32,
    /// Quantiser matrices in raster order: [0] intra, [1] non-intra.
    pub iq: [[u8; 64]; 2],
}

impl Params {
    fn qscale(&self, code: u32) -> i32 {
        if self.qst && !self.mpeg1 {
            NONLINEAR_QS[(code & 31) as usize]
        } else {
            2 * (code & 31) as i32
        }
    }
}

fn escape(r: &mut Reader, mpeg1: bool) -> R<(u32, i32)> {
    r.skip(6)?;
    let run = r.get(6)?;
    let level = if mpeg1 {
        let l = r.get(8)?;
        match l {
            0 => r.get(8)? as i32,
            0x80 => r.get(8)? as i32 - 256,
            _ => l as u8 as i8 as i32,
        }
    } else {
        let l = r.get(12)?;
        ((l << 20) as i32) >> 20
    };
    Ok((run, level))
}

/// Decode the AC (or, for non-intra blocks, all) coefficients of a block into `blk`
/// (raster order, dequantised). `intra`: DC already in `blk[0]`.
fn coefficients(r: &mut Reader, p: &Params, intra: bool, qs: i32, blk: &mut [i32; 64]) -> R<u32> {
    let t = tables();
    let tab = if intra && p.ivf && !p.mpeg1 { &t.b15 } else { &t.b14 };
    let scan = if p.alt_scan && !p.mpeg1 { &ALTERNATE } else { &ZIGZAG };
    let w = &p.iq[!intra as usize];
    let mut i: i32 = if intra { 0 } else { -1 };
    let mut n = 0u32;
    let mut first = !intra;
    loop {
        let pk = r.peek();
        let (run, level) = if first && pk >> 31 != 0 {
            // First coefficient of a non-intra block: "1s" is (0, 1).
            r.skip(1)?;
            let s = r.get(1)?;
            (0, if s != 0 { -1 } else { 1 })
        } else {
            let (kind, run, level, len) = tab.lookup(pk);
            match kind {
                K_EOB => {
                    r.skip(len)?;
                    break;
                }
                K_COEF => {
                    r.skip(len)?;
                    let s = r.get(1)?;
                    (run, if s != 0 { -level } else { level })
                }
                K_ESC => escape(r, p.mpeg1)?,
                _ => {
                    debug_assert_eq!(kind, K_BAD);
                    r.need(16)?;
                    return Err(Stop::Bad);
                }
            }
        };
        first = false;
        i += run as i32 + 1;
        if i > 63 {
            return Err(Stop::Bad);
        }
        let pos = scan[i as usize] as usize;
        let wq = w[pos] as i32 * qs;
        let mut v = if intra { (2 * level * wq) / 32 } else { ((2 * level + level.signum()) * wq) / 32 };
        if p.mpeg1 && v & 1 == 0 {
            v -= v.signum();
        }
        blk[pos] = v.clamp(-2048, 2047);
        n += 1;
    }
    if !p.mpeg1 {
        // Mismatch control: make the sum of all coefficients odd via the last one.
        let sum: i32 = blk.iter().sum();
        if sum & 1 == 0 {
            blk[63] ^= 1;
        }
    }
    Ok(n)
}

/// Intra block: DC (differential against `dc_pred[cc]`) and AC coefficients, dequantised.
fn intra_block(r: &mut Reader, p: &Params, cc: usize, qs: i32, dc_pred: &mut [i32; 3], blk: &mut [i32; 64]) -> R<()> {
    blk.fill(0);
    let t = tables();
    let vlc = if cc == 0 { &t.dc_luma } else { &t.dc_chroma };
    let (len, size) = vlc.lookup(r.peek());
    if len == 0 {
        r.need(vlc.max_len())?;
        return Err(Stop::Bad);
    }
    r.skip(len)?;
    let size = size as u32;
    let diff = if size == 0 {
        0
    } else {
        let v = r.get(size)? as i32;
        if v < 1 << (size - 1) { v - (1 << size) + 1 } else { v }
    };
    dc_pred[cc] += diff;
    let dc_mult = if p.mpeg1 { 8 } else { 8 >> p.idp };
    blk[0] = (dc_pred[cc] * dc_mult).clamp(-2048, 2047);
    if p.mpeg1 && p.pct == 4 {
        // D pictures: DC only, followed by end_of_macroblock (handled by the caller).
        return Ok(());
    }
    coefficients(r, p, true, qs, blk)?;
    Ok(())
}

fn dc_reset(p: &Params) -> i32 {
    if p.mpeg1 { 128 } else { 1 << (7 + p.idp) }
}

/// One decoded macroblock: Y 16x16, Cb 8x8, Cr 8x8 (IDCT output, -256..255).
pub struct Mb {
    pub y: [i16; 256],
    pub cb: [i16; 64],
    pub cr: [i16; 64],
}

impl Mb {
    fn new() -> Self {
        Self { y: [0; 256], cb: [0; 64], cr: [0; 64] }
    }
    /// Store block `k` (0..5) after the IDCT; `field`: dct_type = 1 (luma blocks hold fields).
    fn put(&mut self, k: usize, field: bool, blk: &[i32; 64]) {
        match k {
            0..=3 => {
                let x0 = (k & 1) * 8;
                let (y0, step) = if field { (k >> 1, 2) } else { ((k >> 1) * 8, 1) };
                for row in 0..8 {
                    let d = (y0 + row * step) * 16 + x0;
                    for col in 0..8 {
                        self.y[d + col] = blk[row * 8 + col] as i16;
                    }
                }
            }
            4 => self.cb.iter_mut().zip(blk.iter()).for_each(|(d, s)| *d = *s as i16),
            _ => self.cr.iter_mut().zip(blk.iter()).for_each(|(d, s)| *d = *s as i16),
        }
    }
    fn raw8(&self) -> csc::Raw8 {
        let mut o = [0u8; 384];
        for (d, s) in o.iter_mut().zip(self.y.iter().chain(self.cb.iter()).chain(self.cr.iter())) {
            *d = (*s).clamp(0, 255) as u8;
        }
        o
    }
}

/// Decode the six blocks of a macroblock (4:2:0). `cbp`: coded blocks (bit 5 = block 0) for
/// non-intra macroblocks. Returns the number of coded blocks.
fn mb_blocks(r: &mut Reader, p: &Params, intra: bool, cbp: u32, field: bool, qs: i32, dc_pred: &mut [i32; 3], mb: &mut Mb) -> R<u32> {
    let mut blk = [0i32; 64];
    let mut coded = 0;
    for k in 0..6 {
        if intra {
            intra_block(r, p, if k < 4 { 0 } else { k - 3 }, qs, dc_pred, &mut blk)?;
        } else if cbp & (1 << (5 - k)) != 0 {
            blk.fill(0);
            coefficients(r, p, false, qs, &mut blk)?;
        } else {
            mb.put(k, field, &[0; 64]);
            continue;
        }
        idct::idct(&mut blk);
        mb.put(k, field, &blk);
        coded += 1;
    }
    Ok(coded)
}

fn push_bytes(out: &mut Vec<u128>, b: &[u8]) {
    for q in b.chunks_exact(16) {
        out.push(u128::from_le_bytes(q.try_into().unwrap()));
    }
}

// ---- the unit ------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Active {
    /// The IPU_CMD word.
    word: u32,
    /// Units completed (the FB skip belongs to the first one).
    units: u32,
    /// IDEC: current quantiser_scale_code.
    qsc: u32,
    /// Decoding finished (waiting for the output FIFO to drain).
    done: bool,
}

#[derive(Default, Clone, Debug)]
pub struct IpuStats {
    pub cmds: [u64; 16],
    pub ignored_busy: u64,
    pub macroblocks: u64,
    pub errors: u64,
    pub in_dropped: u64,
    pub starves: u64,
    pub pulled_qw: u64,
    pub out_qw: u64,
}

pub struct Ipu {
    /// IPU_CTRL without IFC / OFC / BUSY (computed).
    ctrl: u32,
    /// IPU_CMD DATA (FDEC / VDEC result).
    cmd_data: u32,
    busy: bool,
    cmd: Option<Active>,
    pub(crate) inbuf: Vec<u8>,
    /// Committed read position in bits from the start of `inbuf`.
    rd: usize,
    pub(crate) outq: VecDeque<u128>,
    iq: [[u8; 64]; 2],
    vqclut: [u16; 16],
    th: Thresholds,
    dc_pred: [i32; 3],
    /// IPU time (EE cycles) at which the last unit of work ends.
    pub(crate) clock: u64,
    /// `Event::Ipu` is pending for the end of the current command at this time.
    done_at: Option<u64>,
    pub stats: IpuStats,
    /// Diagnostics: log every command (`--ipu-trace`).
    pub trace: bool,
}

impl Default for Ipu {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of one unit.
enum Unit {
    /// Command continues with another unit.
    More,
    /// Command finished.
    Done,
}

impl Ipu {
    pub fn new() -> Self {
        Self {
            ctrl: 0,
            cmd_data: 0,
            busy: false,
            cmd: None,
            inbuf: Vec::with_capacity(256),
            rd: 0,
            outq: VecDeque::new(),
            iq: [DEFAULT_INTRA, [16; 64]],
            vqclut: [0; 16],
            th: Thresholds::default(),
            dc_pred: [128; 3],
            clock: 0,
            done_at: None,
            stats: IpuStats::default(),
            trace: false,
        }
    }

    /// Diagnostics: one-line state summary.
    pub fn describe(&self) -> String {
        let (fp, ifc) = self.fp_ifc();
        let s = &self.stats;
        format!(
            "busy {} cmd {:?} ctrl {:08x} data {:08x} bp {} fp {fp} ifc {ifc} inbuf {} qw outq {} | cmds {:?} ignored {} mbs {} errors {} starves {} in {} qw dropped {} out {} qw",
            self.busy,
            self.cmd.map(|a| (format!("{:08x}", a.word), a.units, a.done)),
            self.ctrl,
            self.cmd_data,
            self.rd % 128,
            self.inbuf.len() / 16,
            self.outq.len(),
            s.cmds,
            s.ignored_busy,
            s.macroblocks,
            s.errors,
            s.starves,
            s.pulled_qw,
            s.in_dropped,
            s.out_qw
        )
    }

    fn params(&self) -> Params {
        let c = self.ctrl;
        Params {
            idp: (c >> CTRL_IDP_SHIFT) & 3,
            alt_scan: c & CTRL_AS != 0,
            ivf: c & CTRL_IVF != 0,
            qst: c & CTRL_QST != 0,
            mpeg1: c & CTRL_MP1 != 0,
            pct: (c >> CTRL_PCT_SHIFT) & 7,
            iq: self.iq,
        }
    }

    /// Quadwords taken in and not fully consumed.
    fn in_qw(&self) -> usize {
        (self.inbuf.len() / 16).saturating_sub(self.rd / 128)
    }
    /// (FP, IFC) as the registers show them.
    fn fp_ifc(&self) -> (u32, u32) {
        let n = self.in_qw();
        let fp = n.min(2);
        (fp as u32, (n - fp).min(8) as u32)
    }

    /// Drop fully consumed quadwords from the front of the input buffer.
    fn compact(&mut self) {
        let q = self.rd / 128;
        if q > 0 {
            let n = (q * 16).min(self.inbuf.len());
            self.inbuf.drain(..n);
            self.rd -= q * 128;
        }
    }

    fn reset(&mut self) {
        let keep = (self.iq, self.vqclut, self.th, self.clock, self.trace);
        let stats = std::mem::take(&mut self.stats);
        *self = Self::new();
        (self.iq, self.vqclut, self.th, self.clock, self.trace) = keep;
        self.stats = stats;
    }

    /// Run one unit of the active command against the input buffer. On success the read
    /// pointer, decoder state and output are committed; returns the cost in EE cycles.
    /// A decoding error sets ECD and ends the command (the read pointer stays at the start
    /// of the failing unit).
    fn unit(&mut self, out: &mut Vec<u128>) -> R<(Unit, u64)> {
        match self.unit_inner(out) {
            Err(Stop::Bad) => {
                out.clear();
                self.ctrl |= CTRL_ECD;
                self.stats.errors += 1;
                if self.trace {
                    let top = Reader::new(&self.inbuf, self.rd).peek();
                    let bytes: String = self.inbuf.iter().map(|b| format!("{b:02x}")).collect();
                    eprintln!("[ipu] error: cmd {:08x?} rd {} top {top:08x} ctrl {:08x} inbuf {}", self.cmd.map(|a| a.word), self.rd, self.ctrl, bytes);
                }
                if let Some(a) = &mut self.cmd {
                    a.done = true;
                }
                Ok((Unit::Done, COST_VLC))
            }
            x => x,
        }
    }

    fn unit_inner(&mut self, out: &mut Vec<u128>) -> R<(Unit, u64)> {
        let mut a = self.cmd.expect("active command");
        let w = a.word;
        let op = w >> 28;
        let fb = w & 0x3F;
        let p = self.params();
        let mut r = Reader::new(&self.inbuf, self.rd);
        if a.units == 0 && matches!(op, 1..=6) {
            r.skip(fb)?;
        }
        let t = tables();
        let mut dc_pred = self.dc_pred;
        let mut ctrl = self.ctrl;
        let mut cmd_data = self.cmd_data;
        let mut iq = self.iq;
        let mut vq = self.vqclut;
        let mut th = self.th;
        let (res, cost) = match op {
            // BCLR is handled when the command is written.
            4 => {
                // FDEC: the next 32 bits (not consumed).
                r.need(32)?;
                cmd_data = r.peek();
                (Unit::Done, COST_VLC)
            }
            3 => {
                // VDEC: one VLC symbol; DATA = value (16 bits) | code length << 16.
                let tbl = (w >> 26) & 3;
                let vlc = match tbl {
                    0 => &t.mbai,
                    1 => &t.mbtype[(p.pct & 3) as usize],
                    2 => &t.motion,
                    _ => &t.dmv,
                };
                let (len, mut val) = vlc.lookup(r.peek());
                if len == 0 {
                    r.need(vlc.max_len())?;
                    return Err(Stop::Bad);
                }
                r.skip(len)?;
                let mut n = len;
                if tbl == 2 && val != 0 {
                    if r.get(1)? != 0 {
                        val = -val;
                    }
                    n += 1;
                }
                cmd_data = (val as u16 as u32) | n << 16;
                (Unit::Done, COST_VLC)
            }
            5 => {
                // SETIQ: 64 bytes in zigzag order -> intra (IQM = 0) or non-intra matrix.
                let mut b = [0u8; 64];
                r.bytes(&mut b)?;
                let m = &mut iq[((w >> 27) & 1) as usize];
                for (i, &v) in b.iter().enumerate() {
                    m[ZIGZAG[i] as usize] = v;
                }
                (Unit::Done, COST_SETIQ)
            }
            6 => {
                // SETVQ: 16 RGB16 colours (16 bits each, stream order).
                for e in vq.iter_mut() {
                    *e = r.get(16)? as u16;
                }
                (Unit::Done, COST_SETVQ)
            }
            9 => {
                th = Thresholds { th0: w & 0x1FF, th1: (w >> 16) & 0x1FF };
                (Unit::Done, COST_SIMPLE)
            }
            2 => {
                // BDEC: one macroblock, RAW16 output.
                let intra = w & (1 << 27) != 0;
                // DCR (bit 26): reset the DC predictors; DT (bit 25): field DCT.
                if w & (1 << 26) != 0 {
                    dc_pred = [dc_reset(&p); 3];
                }
                let field = w & (1 << 25) != 0;
                let qs = p.qscale((w >> 16) & 31);
                let cbp = if intra {
                    0x3F
                } else {
                    let (len, v) = t.cbp.lookup(r.peek());
                    if len == 0 {
                        r.need(t.cbp.max_len())?;
                        return Err(Stop::Bad);
                    }
                    r.skip(len)?;
                    v as u32
                };
                let mut mb = Mb::new();
                let coded = mb_blocks(&mut r, &p, intra, cbp, field, qs, &mut dc_pred, &mut mb)?;
                let scd = r.at_start_code()?;
                ctrl = (ctrl & !(0x3F << CTRL_CBP_SHIFT | CTRL_SCD)) | cbp << CTRL_CBP_SHIFT | if scd { CTRL_SCD } else { 0 };
                let mut b = [0u8; 768];
                for (d, s) in b.chunks_exact_mut(2).zip(mb.y.iter().chain(mb.cb.iter()).chain(mb.cr.iter())) {
                    d.copy_from_slice(&s.to_le_bytes());
                }
                push_bytes(out, &b);
                self.stats.macroblocks += 1;
                (Unit::Done, COST_MB_BASE + COST_BLOCK * coded as u64)
            }
            1 => {
                // IDEC: one macroblock of an I picture slice per unit, until a start code.
                if a.units == 0 {
                    dc_pred = [dc_reset(&p); 3];
                    a.qsc = (w >> 16) & 31;
                }
                // macroblock_address_increment (escape / stuffing codes are skipped).
                loop {
                    let (len, v) = t.mbai.lookup(r.peek());
                    if len == 0 {
                        r.need(t.mbai.max_len())?;
                        return Err(Stop::Bad);
                    }
                    r.skip(len)?;
                    if v != vlc::MBAI_ESCAPE && v != vlc::MBAI_STUFFING {
                        break;
                    }
                }
                let (len, mbt) = t.mbtype[1].lookup(r.peek());
                if len == 0 {
                    r.need(2)?;
                    return Err(Stop::Bad);
                }
                r.skip(len)?;
                let field = if w & (1 << 24) != 0 { r.get(1)? != 0 } else { false };
                if mbt & vlc::MB_QUANT != 0 {
                    a.qsc = r.get(5)?;
                }
                let qs = p.qscale(a.qsc);
                let mut mb = Mb::new();
                mb_blocks(&mut r, &p, true, 0x3F, field, qs, &mut dc_pred, &mut mb)?;
                let end = r.at_start_code()?;
                emit_rgb(out, &mb.raw8(), w & (1 << 27) != 0, w & (1 << 26) != 0, th);
                self.stats.macroblocks += 1;
                if end {
                    ctrl |= CTRL_SCD;
                }
                (if end { Unit::Done } else { Unit::More }, COST_MB_BASE + 6 * COST_BLOCK + COST_CSC_MB)
            }
            7 => {
                // CSC: RAW8 macroblock -> RGB32 / RGB16.
                let mut mb = [0u8; 384];
                r.bytes(&mut mb)?;
                emit_rgb(out, &mb, w & (1 << 27) != 0, w & (1 << 26) != 0, th);
                let left = (w & 0x7FF).saturating_sub(a.units + 1);
                (if left == 0 { Unit::Done } else { Unit::More }, COST_CSC_MB)
            }
            8 => {
                // PACK: RGB32 macroblock -> RGB16 (OFM = 1) / INDX4 (OFM = 0).
                let mut b = [0u8; 1024];
                r.bytes(&mut b)?;
                let mut px = [0u32; 256];
                for (d, s) in px.iter_mut().zip(b.chunks_exact(4)) {
                    *d = u32::from_le_bytes(s.try_into().unwrap());
                }
                let dither = w & (1 << 26) != 0;
                if w & (1 << 27) != 0 {
                    let mut o = [0u16; 256];
                    csc::pack16(&px, dither, th, &mut o);
                    let mut ob = [0u8; 512];
                    for (d, s) in ob.chunks_exact_mut(2).zip(o.iter()) {
                        d.copy_from_slice(&s.to_le_bytes());
                    }
                    push_bytes(out, &ob);
                } else {
                    let mut o = [0u8; 128];
                    csc::pack_indx4(&px, dither, th, &vq, &mut o);
                    push_bytes(out, &o);
                }
                let left = (w & 0x7FF).saturating_sub(a.units + 1);
                (if left == 0 { Unit::Done } else { Unit::More }, COST_PACK_MB)
            }
            _ => (Unit::Done, COST_SIMPLE),
        };
        // Commit.
        self.rd = r.pos;
        self.dc_pred = dc_pred;
        self.ctrl = ctrl;
        self.cmd_data = cmd_data;
        self.iq = iq;
        self.vqclut = vq;
        self.th = th;
        a.units += 1;
        if let Unit::Done = res {
            a.done = true;
        }
        self.cmd = Some(a);
        self.compact();
        Ok((res, cost))
    }
}

fn emit_rgb(out: &mut Vec<u128>, mb: &csc::Raw8, rgb16: bool, dither: bool, th: Thresholds) {
    let mut px = [0u32; 256];
    csc::to_rgb32(mb, th, &mut px);
    if rgb16 {
        let mut o = [0u16; 256];
        csc::pack16(&px, dither, th, &mut o);
        let mut b = [0u8; 512];
        for (d, s) in b.chunks_exact_mut(2).zip(o.iter()) {
            d.copy_from_slice(&s.to_le_bytes());
        }
        push_bytes(out, &b);
    } else {
        let mut b = [0u8; 1024];
        for (d, s) in b.chunks_exact_mut(4).zip(px.iter()) {
            d.copy_from_slice(&s.to_le_bytes());
        }
        push_bytes(out, &b);
    }
}

// ---- bus interface -------------------------------------------------------------------------

/// 32-bit register read (0x10002000..0x1000203F). No side effects.
pub fn read32(bus: &Bus, p: u32) -> u32 {
    let ipu = &bus.ipu;
    let (fp, ifc) = ipu.fp_ifc();
    match p & !3 {
        IPU_CMD => ipu.cmd_data,
        0x1000_2004 => (ipu.busy as u32) << 31,
        IPU_CTRL => {
            let ofc = ipu.outq.len().min(OUT_DEPTH) as u32;
            ifc | ofc << 4 | ipu.ctrl | (ipu.busy as u32) << 31
        }
        IPU_BP => (ipu.rd % 128) as u32 | ifc << 8 | fp << 16,
        IPU_TOP => Reader::new(&ipu.inbuf, ipu.rd).peek(),
        0x1000_2034 => {
            let r = Reader::new(&ipu.inbuf, ipu.rd);
            ((r.avail() < 32) as u32) << 31
        }
        _ => 0,
    }
}

/// 32-bit register write.
pub fn write32(bus: &mut Bus, p: u32, val: u32) {
    match p & !3 {
        IPU_CMD => command(bus, val),
        IPU_CTRL => {
            if val & CTRL_RST != 0 {
                bus.ipu.reset();
            }
            let ipu = &mut bus.ipu;
            ipu.ctrl = (ipu.ctrl & !CTRL_WRITABLE) | (val & CTRL_WRITABLE);
            run(bus);
        }
        _ => {}
    }
}

/// EE store to the input FIFO.
pub fn write_in_fifo(bus: &mut Bus, val: u128) {
    let ipu = &mut bus.ipu;
    if ipu.in_qw() >= IN_DEPTH {
        ipu.stats.in_dropped += 1;
        return;
    }
    ipu.inbuf.extend_from_slice(&val.to_le_bytes());
    run(bus);
}

/// EE load from the output FIFO (see the module docs on timing).
pub fn read_out_fifo(bus: &mut Bus) -> u128 {
    let v = bus.ipu.outq.pop_front().unwrap_or(0);
    run(bus);
    v
}

fn command(bus: &mut Bus, val: u32) {
    let ipu = &mut bus.ipu;
    if ipu.busy {
        ipu.stats.ignored_busy += 1;
        return;
    }
    let op = val >> 28;
    ipu.stats.cmds[op as usize] += 1;
    if ipu.trace {
        let (fp, ifc) = ipu.fp_ifc();
        println!("[ipu] t={} cmd {val:08x} bp={} fp={fp} ifc={ifc} ctrl={:08x}", bus.sched.now(), ipu.rd % 128, ipu.ctrl);
    }
    if op == 0 {
        // BCLR: empty the input FIFO; decoding resumes at bit BP of the next quadword.
        ipu.inbuf.clear();
        ipu.rd = (val & 0x7F) as usize;
        ipu.ctrl &= !(CTRL_ECD | CTRL_SCD);
        ipu.busy = true;
        ipu.cmd = Some(Active { word: val, done: true, ..Default::default() });
        let now = bus.sched.now();
        ipu.clock = ipu.clock.max(now) + COST_SIMPLE;
        run(bus);
        return;
    }
    if matches!(op, 1..=4) {
        ipu.ctrl &= !(CTRL_ECD | CTRL_SCD);
    }
    ipu.busy = true;
    // CSC / PACK with MBC = 0 have nothing to do.
    let done = matches!(op, 7 | 8) && val & 0x7FF == 0;
    ipu.cmd = Some(Active { word: val, done, ..Default::default() });
    run(bus);
}

/// Make all possible progress: take in input, run units, drain output, complete commands.
pub fn run(bus: &mut Bus) {
    let mut out = Vec::new();
    loop {
        crate::dmac::from_ipu_drain(bus);
        top_up(bus);
        let Some(a) = bus.ipu.cmd else { return };
        if a.done {
            if bus.ipu.outq.len() <= OUT_DEPTH {
                finish(bus);
            }
            return;
        }
        if !bus.ipu.outq.is_empty() {
            return;
        }
        out.clear();
        match bus.ipu.unit(&mut out) {
            Ok((_, cost)) => {
                let ipu = &mut bus.ipu;
                let now = bus.sched.now();
                ipu.clock = ipu.clock.max(now) + cost;
                ipu.stats.out_qw += out.len() as u64;
                ipu.outq.extend(out.drain(..));
            }
            Err(Stop::Starve(need)) => {
                bus.ipu.stats.starves += 1;
                let have = bus.ipu.inbuf.len() / 16;
                let want = need.div_ceil(128).saturating_sub(have);
                let got = crate::dmac::to_ipu_pull(bus, want);
                if got < want || got == 0 {
                    return;
                }
            }
            Err(Stop::Bad) => unreachable!("errors complete the command"),
        }
    }
}

/// Pull from the toIPU channel until the IPU holds `IN_DEPTH` quadwords.
fn top_up(bus: &mut Bus) {
    let n = bus.ipu.in_qw();
    if n < IN_DEPTH {
        crate::dmac::to_ipu_pull(bus, IN_DEPTH - n);
    }
}

/// The active command's work is done: BUSY clears and the interrupt is raised at the IPU
/// clock (`Event::Ipu`).
fn finish(bus: &mut Bus) {
    let ipu = &mut bus.ipu;
    ipu.cmd = None;
    if ipu.trace {
        println!("[ipu] t={} done at {} data={:08x} ctrl={:08x}", bus.sched.now(), ipu.clock, ipu.cmd_data, ipu.ctrl);
    }
    let t = ipu.clock.max(bus.sched.now());
    ipu.done_at = Some(t);
    bus.sched.schedule_at(Event::Ipu, t);
}

/// `Event::Ipu`: end of a command.
pub fn on_event(bus: &mut Bus) {
    let _p = crate::sprof::enter(crate::sprof::IPU);
    let now = bus.sched.now();
    let ipu = &mut bus.ipu;
    match ipu.done_at {
        Some(t) if t <= now && ipu.cmd.is_none() => {
            ipu.done_at = None;
            ipu.busy = false;
            bus.intc.raise(crate::intc::INT_IPU);
        }
        _ => {}
    }
    run(bus);
}

/// Time (EE cycles) at which DMA completions caused by the IPU should be signalled.
pub(crate) fn dma_time(bus: &Bus) -> u64 {
    bus.ipu.clock.max(bus.sched.now()) + 1
}

crate::savestate::snap_struct!(Ipu { ctrl, cmd_data, busy, cmd, inbuf, rd, outq, iq, vqclut, th, dc_pred, clock, done_at } skip { stats, trace });
crate::savestate::snap_struct!(Active { word, units, qsc, done });
