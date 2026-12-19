//! Differential testing of the VU1 recompiler: random micro programs (and hand-written
//! transform / lighting programs) run through the interpreter and through the JIT on two
//! identical machines; the complete VU1 state, data memory, XGKICK output (GS statistics
//! and frame-buffer contents) and cycle counts must be identical after every run.
//! Exported to JavaScript as `ps2_vu1_jit_fuzz` / `ps2_vu1_jit_selftest` (the JIT only
//! executes in wasm32 builds; natively the planner and translator still run on everything).

use super::super::{run, Vu};
use crate::bus::Bus;

/// Float mode of the machines the fuzzers (EE and VU1) and the VU1 benchmark build
/// (`System::set_float_accurate`; set with `ps2_jit_config` key 9 together with the main
/// machine).
pub static FLOAT_ACCURATE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub(crate) struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

// ---- encoding --------------------------------------------------------------------------------

const NOP_U: u32 = 0x2FF;
const NOP_L: u32 = 0x8000_033C;
const EBIT: u32 = 1 << 30;
const IBIT: u32 = 1 << 31;
const DBIT: u32 = 1 << 28;
const TBIT: u32 = 1 << 27;

fn up(op6: u32, dest: u32, ft: u32, fs: u32, fd: u32) -> u32 {
    dest << 21 | ft << 16 | fs << 11 | fd << 6 | op6
}
fn us(idx: u32, dest: u32, ft: u32, fs: u32) -> u32 {
    dest << 21 | ft << 16 | fs << 11 | (idx >> 2) << 6 | 0x3C | (idx & 3)
}
fn ls(idx: u32, dest: u32, ft: u32, fs: u32) -> u32 {
    0x8000_0000 | us(idx, dest, ft, fs)
}
fn l(opc: u32, rest: u32) -> u32 {
    opc << 25 | rest
}
fn iaddiu(it: u32, is: u32, imm: u32) -> u32 {
    l(0x08, ((imm >> 11) & 0xF) << 21 | it << 16 | is << 11 | (imm & 0x7FF))
}
fn isubiu(it: u32, is: u32, imm: u32) -> u32 {
    l(0x09, ((imm >> 11) & 0xF) << 21 | it << 16 | is << 11 | (imm & 0x7FF))
}
fn ibr(opc: u32, it: u32, is: u32, off: i32) -> u32 {
    l(opc, it << 16 | is << 11 | (off as u32 & 0x7FF))
}
fn ialu(funct: u32, id: u32, is: u32, it: u32) -> u32 {
    0x8000_0000 | it << 16 | is << 11 | id << 6 | funct
}
fn lq(dest: u32, ft: u32, is: u32, imm: i32) -> u32 {
    l(0x00, dest << 21 | ft << 16 | is << 11 | (imm as u32 & 0x7FF))
}
fn sq(dest: u32, fs: u32, it: u32, imm: i32) -> u32 {
    l(0x01, dest << 21 | it << 16 | fs << 11 | (imm as u32 & 0x7FF))
}
fn fdiv(idx: u32, fs: u32, fsf: u32, ft: u32, ftf: u32) -> u32 {
    ls(idx, ftf << 2 | fsf, ft, fs)
}

/// A float bit pattern biased towards the PS2 special cases.
pub(crate) fn special_float(r: u64) -> u32 {
    let sign = ((r & 1) as u32) << 31;
    let mant = (r >> 8) as u32 & 0x7F_FFFF;
    let e = match (r >> 1) % 12 {
        0 => 0,
        1 => 255,
        2 => 1 + (r >> 40) as u32 % 3,
        3 => 60 + (r >> 40) as u32 % 8,
        4 => 250 + (r >> 40) as u32 % 6,
        5 => 190 + (r >> 40) as u32 % 8,
        6 => return (r >> 32) as u32,
        // exponent differences around the 24-25 guard-bit limit of the adders
        7 => 100 + (r >> 40) as u32 % 32,
        _ => 120 + (r >> 40) as u32 % 16,
    };
    let mant = match (r >> 5) % 6 {
        0 => 0,
        1 => 0x7F_FFFF,
        _ => mant,
    };
    sign | e << 23 | mant
}

// ---- random programs ---------------------------------------------------------------------------

/// VF register: mostly a small set (dependencies, stalls), sometimes any.
fn rvf(r: &mut Rng) -> u32 {
    if r.below(5) == 0 {
        r.below(32) as u32
    } else {
        r.below(7) as u32 + 1
    }
}
/// VI register written by random code (vi9 / vi10 store bases, vi13 kick address, vi14
/// link, vi15 loop counter are reserved).
fn rvi_w(r: &mut Rng) -> u32 {
    [1, 2, 3, 4, 5, 6, 7, 8, 11, 12][r.below(10) as usize]
}
fn rvi(r: &mut Rng) -> u32 {
    r.below(16) as u32
}
fn rdest(r: &mut Rng) -> u32 {
    if r.below(3) == 0 {
        0xF
    } else {
        r.below(16) as u32
    }
}

fn rand_upper(r: &mut Rng) -> u32 {
    let (ft, fs, fd) = (rvf(r), rvf(r), rvf(r));
    let d = rdest(r);
    match r.below(10) {
        0 => NOP_U,
        1..=5 => {
            // main table (FMAC with fd, MAX / MINI, OPMSUB)
            let op6 = r.below(0x30) as u32;
            up(op6, d, ft, fs, fd)
        }
        6 => up(0x30 + r.below(12) as u32, d, ft, fs, fd), // undefined main opcodes
        _ => {
            // second table: ACC ops, ITOF / FTOI, ABS, CLIP, OPMULA, NOP
            let idx = r.below(0x30) as u32;
            us(idx, d, ft, fs)
        }
    }
}

/// A random lower instruction that does not branch.
fn rand_lower(r: &mut Rng) -> u32 {
    let d = rdest(r);
    let (ft, fs) = (rvf(r), rvf(r));
    let fsf = r.below(4) as u32;
    let ftf = r.below(4) as u32;
    let imm = r.below(129) as i32 - 64;
    match r.below(30) {
        0 => NOP_L,
        1 => lq(d, ft, rvi(r), imm),
        2 => sq(d, fs, [0, 9, 10][r.below(3) as usize], r.below(0x100) as i32),
        3 => l(0x04, d << 21 | rvi_w(r) << 16 | rvi(r) << 11 | (imm as u32 & 0x7FF)), // ILW
        4 => l(0x05, d << 21 | rvi(r) << 16 | [9, 10][r.below(2) as usize] << 11 | r.below(0x100) as u32), // ISW
        5 => iaddiu(rvi_w(r), rvi(r), r.below(0x8000) as u32),
        6 => isubiu(rvi_w(r), rvi(r), r.below(0x8000) as u32),
        7 => {
            let f = [0x30, 0x31, 0x34, 0x35][r.below(4) as usize];
            ialu(f, rvi_w(r), rvi(r), rvi(r))
        }
        8 => ialu(0x32, 0, rvi(r), rvi_w(r)) | (r.below(32) as u32) << 6, // IADDI
        9 => {
            // flag ops
            let opc = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C][r.below(12) as usize];
            let w = r.next() as u32;
            match opc {
                0x10..=0x13 => l(opc, w & 0xFF_FFFF),
                0x14..=0x17 => l(opc, rvi_w(r) << 16 | (w & 0x0020_07FF)),
                0x1C => l(opc, rvi_w(r) << 16),
                _ => l(opc, rvi_w(r) << 16 | rvi(r) << 11),
            }
        }
        10 => ls(0x30, d, ft, fs), // MOVE
        11 => ls(0x31, d, ft, fs), // MR32
        12 => {
            // LQI / SQI / LQD / SQD
            match r.below(4) {
                0 => ls(0x34, d, ft, rvi(r)),
                1 => ls(0x35, d, [9, 10][r.below(2) as usize], fs),
                2 => ls(0x36, d, ft, rvi(r)),
                _ => ls(0x37, d, [9, 10][r.below(2) as usize], fs),
            }
        }
        13 | 14 => fdiv(0x38 + r.below(4) as u32, fs, fsf, ft, ftf), // DIV SQRT RSQRT WAITQ
        15 => ls(0x3C, fsf << 0, rvi_w(r), fs), // MTIR (fsf in dest bits 22-21)
        16 => ls(0x3D, d, ft, rvi(r)), // MFIR
        17 => ls(0x3E, d, rvi_w(r), rvi(r)), // ILWR
        18 => ls(0x3F, d, rvi(r), [9, 10][r.below(2) as usize]), // ISWR
        19 => ls(0x40 + r.below(2) as u32, d, ft, 0), // RNEXT / RGET
        20 => ls(0x42 + r.below(2) as u32, fsf, 0, fs), // RINIT / RXOR
        21 => ls(0x64, d, ft, 0), // MFP
        22 => ls(0x68 + r.below(2) as u32, 0, rvi_w(r), 0), // XTOP / XITOP
        23 | 24 => {
            let idx = [0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x78, 0x79, 0x7A, 0x7C, 0x7D, 0x7E, 0x7B][r.below(14) as usize];
            ls(idx, fsf, 0, fs)
        }
        25 => ls(0x6C, 0, 0, 13), // XGKICK vi13
        26 => sq(0xF, fs, 0, 0x3E2), // store into the kick packet (RGBAQ data)
        27 => {
            // anything (undefined ops); random branches only rarely (they mostly lead into
            // empty micro memory and loops up to the instruction cap)
            let opc = r.below(0x80) as u32;
            let opc = if opc & 0x70 == 0x20 && r.below(8) != 0 { opc & 0x1F } else { opc };
            l(opc, r.next() as u32 & 0x1FF_FFFF)
        }
        _ => ls(0x3B + 0x40 * r.below(2) as u32, 0, 0, 0), // WAITQ / WAITP
    }
}

/// Random program: prologue (store bases, kick address), random body with forward
/// branches, counted loops, BAL subroutines and the odd computed jump, E bit, then
/// subroutines. Pair 0 is the entry. Returns the pairs as (upper, lower).
fn program(r: &mut Rng) -> Vec<(u32, u32)> {
    let mut p: Vec<(u32, u32)> = vec![
        (NOP_U, iaddiu(9, 0, 0x20 + r.below(0x60) as u32)),
        (NOP_U, iaddiu(10, 0, 0x20 + r.below(0x60) as u32)),
        (NOP_U, iaddiu(13, 0, 0x3E0)),
    ];
    let body = 24 + r.below(40) as usize;
    let nsub = 2;
    // Fixups: (pair index, target label) where labels are resolved after layout.
    enum Fix {
        Fwd(usize, u32, usize),  // branch at pair, opcode word without offset, target pair
        Sub(usize, usize),       // BAL vi14 at pair -> subroutine k
    }
    let mut fixes = Vec::new();
    while p.len() < body {
        let k = p.len();
        let u = rand_upper(r);
        let u = match r.below(40) {
            0 => u | DBIT,
            1 => u | TBIT,
            _ => u,
        };
        match r.below(24) {
            0 | 1 => {
                // forward conditional branch
                let opc = [0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F][r.below(6) as usize];
                let w = ibr(opc, rvi(r), rvi(r), 0) & !0x7FF;
                let t = (k + 2 + r.below(6) as usize).min(body);
                fixes.push(Fix::Fwd(k, w, t));
                p.push((u, w));
                p.push((rand_upper(r), rand_lower(r)));
            }
            2 => {
                // B forward
                let t = (k + 2 + r.below(4) as usize).min(body);
                fixes.push(Fix::Fwd(k, ibr(0x20, 0, 0, 0) & !0x7FF, t));
                p.push((u, ibr(0x20, 0, 0, 0)));
                p.push((rand_upper(r), rand_lower(r)));
            }
            3 => {
                // counted loop: vi15 = n; L: body; ISUBIU vi15; IBNE vi15, vi0, L; delay
                let n = 1 + r.below(4) as u32;
                p.push((u, iaddiu(15, 0, n)));
                let top = p.len();
                for _ in 0..1 + r.below(5) {
                    p.push((rand_upper(r), rand_lower(r)));
                }
                p.push((rand_upper(r), isubiu(15, 15, 1)));
                if r.below(2) == 0 {
                    p.push((rand_upper(r), rand_lower(r)));
                }
                let k = p.len();
                p.push((rand_upper(r), ibr(0x29, 0, 15, top as i32 - (k as i32 + 1))));
                p.push((rand_upper(r), rand_lower(r)));
            }
            4 => {
                // BAL vi14, subroutine
                fixes.push(Fix::Sub(k, r.below(nsub) as usize));
                p.push((u, 0));
                p.push((rand_upper(r), rand_lower(r)));
            }
            5 if r.below(4) == 0 => {
                // computed forward jump: IADDIU vi11, vi0, t; JR vi11 (or JALR vi12)
                let t = (k + 3 + r.below(4) as usize).min(body);
                fixes.push(Fix::Fwd(k, iaddiu(11, 0, 0), t));
                p.push((u, 0));
                let w = if r.below(2) == 0 { l(0x24, 11 << 11) } else { l(0x25, 12 << 16 | 11 << 11) };
                p.push((rand_upper(r), w));
                p.push((rand_upper(r), rand_lower(r)));
            }
            6 if r.below(3) == 0 => {
                // branch in a delay slot (both forward)
                let t1 = (k + 3 + r.below(3) as usize).min(body);
                let t2 = (k + 4 + r.below(4) as usize).min(body);
                fixes.push(Fix::Fwd(k, ibr(0x29, 0, rvi(r), 0) & !0x7FF, t1));
                fixes.push(Fix::Fwd(k + 1, ibr(0x20, 0, 0, 0) & !0x7FF, t2));
                p.push((u, 0));
                p.push((rand_upper(r), 0));
                p.push((rand_upper(r), rand_lower(r)));
            }
            7 => {
                // I-bit literal
                p.push((u | IBIT, special_float(r.next())));
            }
            8 if r.below(6) == 0 => {
                // E bit in the middle (on a branch / in a delay slot sometimes)
                match r.below(3) {
                    0 => p.push((u | EBIT, rand_lower(r))),
                    1 => {
                        let t = (k + 2 + r.below(4) as usize).min(body);
                        fixes.push(Fix::Fwd(k, ibr(0x2F, 0, rvi(r), 0) & !0x7FF, t));
                        p.push((u | EBIT, 0));
                        p.push((rand_upper(r), rand_lower(r)));
                    }
                    _ => {
                        let t = (k + 2 + r.below(4) as usize).min(body);
                        fixes.push(Fix::Fwd(k, ibr(0x2C, 0, rvi(r), 0) & !0x7FF, t));
                        p.push((u, 0));
                        p.push((rand_upper(r) | EBIT, rand_lower(r)));
                    }
                }
            }
            _ => p.push((u, rand_lower(r))),
        }
    }
    // End: E bit + end slot.
    let end = p.len();
    p.push((rand_upper(r) | EBIT, rand_lower(r)));
    p.push((rand_upper(r), rand_lower(r)));
    // Subroutines: random pairs, JR vi14 + delay slot.
    let mut subs = Vec::new();
    for _ in 0..nsub {
        subs.push(p.len());
        for _ in 0..1 + r.below(6) {
            p.push((rand_upper(r), rand_lower(r)));
        }
        p.push((rand_upper(r), l(0x24, 14 << 11)));
        p.push((rand_upper(r), rand_lower(r)));
    }
    for f in fixes {
        match f {
            Fix::Fwd(k, w, t) => {
                let t = if t >= body { end } else { t };
                if w >> 25 == 0x08 {
                    // IADDIU vi11, vi0, t (computed jump target)
                    p[k].1 = iaddiu(11, 0, t as u32);
                } else {
                    p[k].1 = w | ((t as i32 - (k as i32 + 1)) as u32 & 0x7FF);
                }
            }
            Fix::Sub(k, s) => {
                p[k].1 = l(0x21, 14 << 16 | ((subs[s] as i32 - (k as i32 + 1)) as u32 & 0x7FF));
            }
        }
    }
    let _ = end;
    p
}

fn load(vu: &mut Vu, at: usize, prog: &[(u32, u32)]) {
    for (k, &(u, lo)) in prog.iter().enumerate() {
        let a = ((at + k) * 8) & 0x3FFF;
        vu.code[a..a + 4].copy_from_slice(&lo.to_le_bytes());
        vu.code[a + 4..a + 8].copy_from_slice(&u.to_le_bytes());
    }
    vu.note_code_write();
}

fn set_qw(vu: &mut Vu, qaddr: usize, v: [u32; 4]) {
    let a = (qaddr * 16) & 0x3FFF;
    for i in 0..4 {
        vu.data[a + i * 4..a + i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
}

fn qw64(lo: u64, hi: u64) -> [u32; 4] {
    [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
}

/// GS set-up through PATH2 (frame buffer at 0, no Z, scissor 64x64).
fn gs_setup(bus: &mut Bus) {
    let regs: [(u64, u64); 5] = [(0x4C, 1 << 16), (0x4E, 1 << 32), (0x18, 0), (0x40, 63 << 16 | 63 << 48), (0x47, 0)];
    let mut buf = Vec::new();
    let tag = regs.len() as u64 | 1 << 15 | 1 << 60;
    for x in qw64(tag, 0xE) {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    for (r, v) in regs {
        for x in qw64(v, r) {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    bus.gs.gif_transfer_path(2, &buf);
}

/// Kick packet at qaddr 0x3E0: A+D PRIM point, RGBAQ (data at 0x3E2, written by programs),
/// XYZ2.
fn kick_packet(vu: &mut Vu, x: u64, y: u64) {
    set_qw(vu, 0x3E0, qw64(3 | 1 << 15 | 1 << 60, 0xE));
    set_qw(vu, 0x3E1, qw64(0, 0x00));
    set_qw(vu, 0x3E2, qw64(0x8040_2010, 0x01));
    set_qw(vu, 0x3E3, qw64((x << 4) | (y << 4) << 16, 0x05));
}

fn setup(prog: &[(u32, u32)], round: u64, jit: bool) -> Box<Bus> {
    let mut bus = Box::new(Bus::new());
    bus.vu1.float_accurate = FLOAT_ACCURATE.load(core::sync::atomic::Ordering::Relaxed);
    bus.vu1.jit.enabled = jit;
    bus.vu1.jit.threshold = 1 + (round % 2) as u32;
    let vu = &mut bus.vu1;
    load(vu, 0, prog);
    let mut fl = Rng(round.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for r in 1..32 {
        for l in 0..4 {
            vu.vf[r][l] = special_float(fl.next());
        }
    }
    for l in 0..4 {
        vu.acc[l] = special_float(fl.next());
    }
    for r in 1..16 {
        vu.vi[r] = (fl.next() % 0x400) as u16;
    }
    vu.q = special_float(fl.next());
    vu.i = special_float(fl.next());
    vu.r = 0x3F80_0000 | (fl.next() as u32 & 0x7F_FFFF);
    vu.top = (fl.next() % 0x400) as u16;
    vu.itop = (fl.next() % 0x400) as u16;
    for q in 0..0x3E0 {
        let v = [special_float(fl.next()), special_float(fl.next()), special_float(fl.next()), special_float(fl.next())];
        set_qw(vu, q, v);
    }
    kick_packet(vu, 5 + (round % 40), 7 + (round % 30));
    gs_setup(&mut bus);
    // D / T bits enabled in some rounds.
    bus.vu0.fbrst = match round % 5 {
        0 => 4 << 8,
        1 => 8 << 8,
        _ => 0,
    };
    bus
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// Hash of everything a VU1 run can change.
pub(crate) fn state_hash(bus: &Bus) -> u64 {
    let v = &bus.vu1;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for r in &v.vf {
        for x in r {
            fnv(&mut h, &x.to_le_bytes());
        }
    }
    for x in v.vi.iter() {
        fnv(&mut h, &x.to_le_bytes());
    }
    for x in v.acc.iter().chain([v.q, v.p, v.i, v.r, v.mac, v.status, v.clip, v.pc, v.next_pc, v.tpc, v.xgkick_addr].iter()) {
        fnv(&mut h, &x.to_le_bytes());
    }
    fnv(&mut h, &v.cycles.to_le_bytes());
    fnv(&mut h, &[v.running as u8, v.stopped_d as u8, v.stopped_t as u8]);
    for r in &v.vf_ready {
        for x in r {
            fnv(&mut h, &x.to_le_bytes());
        }
    }
    fnv(&mut h, &v.data);
    for s in &bus.gs.stats {
        fnv(&mut h, &s.to_le_bytes());
    }
    // Frame buffer area the test packets draw into (64x64 at FBP 0).
    for y in 0..64 {
        for x in 0..64 {
            let p = crate::gs::vram::read_pixel(&bus.gs.vram, crate::gs::vram::PSMCT32, 0, 1, x, y);
            fnv(&mut h, &p.to_le_bytes());
        }
    }
    fnv(&mut h, &bus.intc.stat.to_le_bytes());
    h
}

fn diff(a: &Bus, b: &Bus) -> Option<String> {
    let (u, v) = (&a.vu1, &b.vu1);
    if let Some(r) = (0..32).find(|&r| u.vf[r] != v.vf[r]) {
        return Some(format!("vf{r} {:08x?} vs {:08x?}", u.vf[r], v.vf[r]));
    }
    if u.vi != v.vi {
        return Some(format!("vi {:x?} vs {:x?}", u.vi, v.vi));
    }
    if (u.acc, u.q, u.p, u.i, u.r) != (v.acc, v.q, v.p, v.i, v.r) {
        return Some(format!("acc/q/p/i/r {:x?} vs {:x?}", (u.acc, u.q, u.p, u.i, u.r), (v.acc, v.q, v.p, v.i, v.r)));
    }
    if (u.mac, u.status, u.clip) != (v.mac, v.status, v.clip) {
        return Some(format!("mac/status/clip {:x?} vs {:x?}", (u.mac, u.status, u.clip), (v.mac, v.status, v.clip)));
    }
    if (u.pc, u.next_pc, u.tpc, u.cycles, u.stopped_d, u.stopped_t) != (v.pc, v.next_pc, v.tpc, v.cycles, v.stopped_d, v.stopped_t) {
        return Some(format!(
            "pc/next/tpc/cycles/d/t {:x?} vs {:x?}",
            (u.pc, u.next_pc, u.tpc, u.cycles, u.stopped_d, u.stopped_t),
            (v.pc, v.next_pc, v.tpc, v.cycles, v.stopped_d, v.stopped_t)
        ));
    }
    if u.vf_ready != v.vf_ready {
        let r = (0..32).find(|&r| u.vf_ready[r] != v.vf_ready[r]).unwrap();
        return Some(format!("vf_ready[{r}] {:?} vs {:?}", u.vf_ready[r], v.vf_ready[r]));
    }
    if u.data != v.data {
        let k = (0..u.data.len()).find(|&k| u.data[k] != v.data[k]).unwrap();
        return Some(format!("data memory at {k:#x}"));
    }
    if (u.xgkick_addr, a.gs.stats) != (v.xgkick_addr, b.gs.stats) {
        return Some(format!("xgkick {:x} / GS stats {:?} vs {:x} / {:?}", u.xgkick_addr, a.gs.stats, v.xgkick_addr, b.gs.stats));
    }
    if state_hash(a) != state_hash(b) {
        return Some("frame buffer / interrupts".into());
    }
    None
}

/// Result of a fuzz run.
#[derive(Default, Debug)]
pub struct Report {
    pub rounds: u32,
    pub failures: u32,
    pub first: String,
    pub runs: u64,
    pub calls: u64,
    pub pairs_jit: u64,
    pub pairs_interp: u64,
    pub compiles: u64,
    pub revalidated: u64,
    pub xgkicks: u64,
    pub caps: u64,
}

/// Disassembly-ish listing of a program (for failure reports).
fn listing(prog: &[(u32, u32)]) -> String {
    let mut s = String::new();
    for (k, (u, lo)) in prog.iter().enumerate() {
        s += &format!("\n{k:3}: {u:08x} {lo:08x}");
    }
    s
}

/// Run `rounds` random programs from `seed`, `runs` VU1 runs each.
pub fn run_opts(seed: u64, rounds: u32, runs: u32, detail: bool) -> Report {
    let mut rep = Report::default();
    let mut rnd = Rng(seed | 1);
    for round in 0..rounds as u64 {
        let mut prog = program(&mut rnd);
        // Rarely: a program that never ends (instruction cap).
        let endless = rnd.below(150) == 0;
        if endless {
            let n = prog.len();
            prog.push((rand_upper(&mut rnd), ibr(0x20, 0, 0, -1)));
            prog.push((rand_upper(&mut rnd), rand_lower(&mut rnd)));
            prog[3] = (NOP_U, ibr(0x20, 0, 0, n as i32 - 4));
        }
        let mut a = setup(&prog, round, false);
        let mut b = setup(&prog, round, true);
        let mut fail = None;
        let mut mrnd = Rng(rnd.next() | 1);
        for k in 0..runs {
            // Between runs: re-upload the same program, or change one pair, sometimes.
            match mrnd.below(6) {
                0 => {
                    load(&mut a.vu1, 0, &prog);
                    load(&mut b.vu1, 0, &prog);
                }
                1 if k > 0 => {
                    let at = 3 + mrnd.below(prog.len() as u64 - 3) as usize;
                    let w = (rand_upper(&mut mrnd), rand_lower(&mut mrnd));
                    if (prog[at].1 >> 25) & 0x70 != 0x20 {
                        prog[at].0 = w.0 & !(EBIT | IBIT) | (prog[at].0 & EBIT);
                        load(&mut a.vu1, at, &prog[at..at + 1]);
                        load(&mut b.vu1, at, &prog[at..at + 1]);
                    }
                }
                _ => {}
            }
            let start = if mrnd.below(4) == 0 && k > 0 { None } else { Some(0) };
            if start.is_none() {
                // MSCNT continues where the last run stopped: only from a pair boundary we
                // know to be inside the program.
                a.vu1.pc = 0;
                b.vu1.pc = 0;
            }
            run(&mut a, 1, start);
            run(&mut b, 1, start);
            if let Some(d) = diff(&a, &b) {
                fail = Some(format!("run {k}: {d}"));
                break;
            }
        }
        let st = b.vu1.jit.stats;
        rep.runs += st.runs;
        rep.calls += st.calls;
        rep.pairs_jit += st.pairs_jit;
        rep.pairs_interp += st.pairs_interp;
        rep.compiles += st.compiles;
        rep.revalidated += st.revalidated;
        rep.caps += st.cap_exits;
        rep.xgkicks += b.gs.stats[crate::gs::STAT_XGKICKS];
        rep.rounds += 1;
        if let Some(f) = fail {
            if rep.failures == 0 {
                rep.first = format!("seed {seed:x} round {round}: {f}");
                if detail {
                    rep.first += &listing(&prog);
                }
            }
            rep.failures += 1;
        }
    }
    rep
}

// ---- hand-written programs -------------------------------------------------------------------

/// A typical VU1 transform loop: matrix x vertex (MULAx / MADDAy / MADDAz / MADDw), CLIP,
/// perspective divide (DIV + WAITQ, MULq), viewport scale / offset, FTOI4, colour from the
/// clip judgement (FCAND + branch), output into a GIF packet (SQI) with the ADC bit for
/// culled vertices, then XGKICK of the packet. `n` vertices from qaddr 16, packet at
/// `out`. `kick` = false leaves out the XGKICK (benchmarks).
pub(crate) fn transform_program(n: u32, out: u32, kick: bool) -> Vec<(u32, u32)> {
    let (x, y, z, w) = (8, 4, 2, 1);
    let mut p = vec![
        (NOP_U, lq(0xF, 1, 0, 0)),          // 0 matrix rows
        (NOP_U, lq(0xF, 2, 0, 1)),          // 1
        (NOP_U, lq(0xF, 3, 0, 2)),          // 2
        (NOP_U, lq(0xF, 4, 0, 3)),          // 3
        (NOP_U, lq(0xF, 5, 0, 4)),          // 4 viewport scale
        (NOP_U, lq(0xF, 6, 0, 5)),          // 5 viewport offset
        (NOP_U, lq(0xF, 11, 0, 6)),         // 6 colour (RGBAQ data, integers)
        (NOP_U, iaddiu(4, 0, 16)),          // 7 vi4 = input
        (NOP_U, iaddiu(2, 0, out + 1)),     // 8 vi2 = output (after the tag)
        (NOP_U, iaddiu(3, 0, n)),           // 9 vi3 = count
        (NOP_U, iaddiu(7, 0, 0x7FFF)),      // 10 vi7 = 0x7FFF
        (NOP_U, iaddiu(7, 7, 1)),           // 11 vi7 = 0x8000 (ADC)
    ];
    let top = p.len() as i32;
    p.extend_from_slice(&[
        (NOP_U, ls(0x34, 0xF, 7, 4)),                           // LQI vf7, (vi4++)
        (us(0x18, 0xF, 7, 1), NOP_L),                           // MULAx ACC, vf1, vf7x
        (us(0x09, 0xF, 7, 2), NOP_L),                           // MADDAy ACC, vf2, vf7y
        (us(0x0A, 0xF, 7, 3), NOP_L),                           // MADDAz ACC, vf3, vf7z
        (up(0x0B, 0xF, 7, 4, 8), NOP_L),                        // MADDw vf8, vf4, vf7w
        (us(0x1F, x | y | z, 8, 8), fdiv(0x38, 0, 3, 8, 3)),    // CLIPw.xyz vf8, vf8w | DIV Q, vf0w, vf8w
        (NOP_U, ls(0x3B, 0, 0, 0)),                             // WAITQ
        (up(0x1C, x | y | z, 0, 8, 9), NOP_L),                  // MULq.xyz vf9, vf8, Q
        (up(0x2A, x | y | z, 5, 9, 9), NOP_L),                  // MUL.xyz vf9, vf9, vf5
        (up(0x28, x | y | z, 6, 9, 9), NOP_L),                  // ADD.xyz vf9, vf9, vf6
        (us(0x15, 0xF, 10, 9), l(0x12, 0x3F)),                  // FTOI4 vf10, vf9 | FCAND vi1, 0x3F
        (NOP_U, ibr(0x28, 0, 1, 2)),                            // IBEQ vi1, vi0, +2
        (NOP_U, ls(0x35, 0xF, 2, 11)),                          // SQI vf11, (vi2++) (delay)
        (NOP_U, ls(0x3F, w, 7, 2)),                             // ISWR.w vi7, (vi2): ADC
        (NOP_U, sq(x | y | z, 10, 2, 0)),                       // SQ.xyz vf10, 0(vi2)
        (NOP_U, iaddiu(2, 2, 1)),                               // vi2++
        (NOP_U, isubiu(3, 3, 1)),                               // vi3--
        (NOP_U, NOP_L),
    ]);
    let k = p.len() as i32;
    p.push((NOP_U, ibr(0x29, 0, 3, top - (k + 1)))); // IBNE vi3, vi0, top
    p.push((NOP_U, NOP_L));
    if kick {
        p.push((NOP_U, iaddiu(5, 0, out)));
        p.push((NOP_U, ls(0x6C, 0, 0, 5))); // XGKICK vi5
    }
    p.push((EBIT | NOP_U, NOP_L));
    p.push((NOP_U, NOP_L));
    p
}

/// Data for `transform_program`: matrix, viewport, colour, `n` vertices, packet tag.
pub(crate) fn transform_data(vu: &mut Vu, n: u32, out: u32, seed: u64) {
    let f = |v: f32| v.to_bits();
    let rows = [[1.2f32, 0.1, 0.0, 0.0], [0.0, 1.5, 0.2, 0.0], [0.1, 0.0, 1.0, 1.0], [0.0, 0.0, -0.5, 1.0]];
    for (k, r) in rows.iter().enumerate() {
        set_qw(vu, k, r.map(f));
    }
    set_qw(vu, 4, [f(16.0), f(-16.0), f(1000.0), 0]);
    set_qw(vu, 5, [f(32.0), f(32.0), f(2000.0), 0]);
    set_qw(vu, 6, [0x40, 0x80, 0xC0, 0x80]);
    let mut r = Rng(seed | 1);
    for k in 0..n as usize {
        let c = |r: &mut Rng| ((r.next() % 2000) as f32 - 1000.0) / 400.0;
        set_qw(vu, 16 + k, [f(c(&mut r)), f(c(&mut r)), f(c(&mut r) + 3.0), f(1.0)]);
    }
    // PACKED: nloop n, EOP, PRIM point, 2 regs (RGBAQ, XYZF2).
    let tag = n as u64 | 1 << 15 | 1 << 46 | 2u64 << 60;
    set_qw(vu, out as usize, qw64(tag, 0x41));
}

/// A lighting-style program: normalise (ELENG / ERSQRT / MFP), cross product (OPMULA /
/// OPMSUB), dot product with ESUM, clamp with MAX / MINIi (I-bit constants), ITOF / FTOI,
/// a BAL / JR subroutine, RNEXT noise, MR32 and integer bookkeeping.
pub(crate) fn lighting_program(n: u32) -> Vec<(u32, u32)> {
    let (x, y, z, w) = (8, 4, 2, 1);
    let mut p = vec![
        (NOP_U, lq(0xF, 1, 0, 0)),                     // 0 light direction
        (NOP_U, iaddiu(4, 0, 16)),                     // 1 input
        (NOP_U, iaddiu(3, 0, n)),                      // 2 count
        (NOP_U, ls(0x42, 0, 0, 1)),                    // 3 RINIT R, vf1x
    ];
    let top = p.len() as i32;
    let sub_fix = p.len() + 1;
    p.extend_from_slice(&[
        (NOP_U, ls(0x34, 0xF, 2, 4)),                  // LQI vf2, (vi4++)   normal
        (NOP_U, 0),                                    // BAL vi14, normalise (fixed below)
        (NOP_U, ls(0x31, 0xF, 6, 2)),                  // MR32 vf6, vf2 (delay)
        (us(0x2E, x | y | z, 1, 3), NOP_L),            // OPMULA ACC, vf3, vf1
        (up(0x2E, x | y | z, 3, 1, 4), NOP_L),         // OPMSUB vf4, vf1, vf3
        (up(0x2A, 0xF, 1, 3, 5), NOP_L),               // MUL vf5, vf3, vf1
        (NOP_U, ls(0x76, 0, 0, 5)),                    // ESUM P, vf5
        (NOP_U, ls(0x7B, 0, 0, 0)),                    // WAITP
        (NOP_U, ls(0x64, 0xF, 7, 0)),                  // MFP vf7, P
        (IBIT | up(0x1D, 0xF, 0, 7, 7), 0.0f32.to_bits()), // MAXi vf7, vf7, I(0)
        (IBIT | up(0x1F, 0xF, 0, 7, 7), 1.0f32.to_bits()), // MINIi vf7, vf7, I(1)
        (IBIT | up(0x1E, 0xF, 0, 7, 7), 255.0f32.to_bits()), // MULi vf7, vf7, I(255)
        (us(0x14, 0xF, 8, 7), ls(0x40, x, 9, 0)),      // FTOI0 vf8, vf7 | RNEXT.x vf9
        (us(0x10, w, 9, 8), NOP_L),                    // ITOF0.w vf9, vf8
        (up(0x28, 0xF, 4, 9, 10), l(0x1A, 5 << 16 | 3 << 11)), // ADD vf10, vf9, vf4 | FMAND vi5, vi3
        (NOP_U, sq(0xF, 10, 4, 0x1FF)),                // SQ vf10, 0x1FF(vi4)
        (NOP_U, sq(0xF, 8, 4, 0x2FF)),                 // SQ vf8, 0x2FF(vi4)
        (NOP_U, isubiu(3, 3, 1)),
        (NOP_U, NOP_L),
    ]);
    let k = p.len() as i32;
    p.push((NOP_U, ibr(0x29, 0, 3, top - (k + 1)))); // IBNE vi3, vi0, top
    p.push((NOP_U, ialu(0x30, 6, 6, 5)));             // IADD vi6, vi6, vi5 (delay)
    p.push((EBIT | NOP_U, l(0x16, 7 << 16 | 0xFFF))); // FSAND vi7, 0xFFF
    p.push((NOP_U, NOP_L));
    // normalise: vf3 = vf2 * rsqrt(|vf2|^2), returns with JR vi14.
    let sub = p.len() as i32;
    p.extend_from_slice(&[
        (NOP_U, ls(0x73, 0, 0, 2)),                    // ERLENG P, vf2
        (NOP_U, ls(0x7B, 0, 0, 0)),                    // WAITP
        (NOP_U, ls(0x64, x, 11, 0)),                   // MFP.x vf11, P
        (up(0x18, x | y | z, 11, 2, 3), NOP_L),        // MULx.xyz vf3, vf2, vf11x
        (NOP_U, l(0x24, 14 << 11)),                    // JR vi14
        (us(0x1D, w, 3, 3), NOP_L),                    // ABS.w vf3 (delay)
    ]);
    p[sub_fix].1 = l(0x21, 14 << 16 | ((sub - (sub_fix as i32 + 1)) as u32 & 0x7FF));
    p
}

fn lighting_data(vu: &mut Vu, n: u32, seed: u64) {
    let f = |v: f32| v.to_bits();
    set_qw(vu, 0, [f(0.3), f(-0.8), f(0.5), 0]);
    let mut r = Rng(seed | 1);
    for k in 0..n as usize {
        let c = |r: &mut Rng| ((r.next() % 2000) as f32 - 1000.0) / 500.0;
        set_qw(vu, 16 + k, [f(c(&mut r)), f(c(&mut r)), f(c(&mut r)), f(1.0)]);
    }
}

/// Run the hand-written programs (`runs` times each, re-uploading the code every time)
/// through the interpreter and the JIT. Returns (state hash interpreter, state hash JIT,
/// failures) over all of them.
pub fn selftest(runs: u32) -> (u64, u64, u32, String) {
    let mut ha = 0xCBF2_9CE4_8422_2325u64;
    let mut hb = ha;
    let mut fails = 0;
    let mut msg = String::new();
    for prog_k in 0..2 {
        let mk = |jit: bool| {
            let mut bus = Box::new(Bus::new());
            bus.vu1.float_accurate = FLOAT_ACCURATE.load(core::sync::atomic::Ordering::Relaxed);
            bus.vu1.jit.enabled = jit;
            bus.vu1.jit.threshold = 1;
            gs_setup(&mut bus);
            bus
        };
        let mut a = mk(false);
        let mut b = mk(true);
        for k in 0..runs {
            for bus in [&mut a, &mut b] {
                let vu = &mut bus.vu1;
                if prog_k == 0 {
                    let n = 40 + 7 * k;
                    load(vu, 0, &transform_program(n, 0x300, true));
                    transform_data(vu, n, 0x300, k as u64 + 1);
                } else {
                    load(vu, 0, &lighting_program(30 + k));
                    lighting_data(vu, 30 + k, k as u64 + 7);
                }
                run(bus, 1, Some(0));
            }
            let (x, y) = (state_hash(&a), state_hash(&b));
            fnv(&mut ha, &x.to_le_bytes());
            fnv(&mut hb, &y.to_le_bytes());
            if let Some(d) = diff(&a, &b) {
                fails += 1;
                if msg.is_empty() {
                    msg = format!("program {prog_k} run {k}: {d}");
                }
            }
        }
        msg += &format!(" [program {prog_k}: jit pairs {} interp pairs {} compiles {} revalidated {} xgkicks {}]", b.vu1.jit.stats.pairs_jit, b.vu1.jit.stats.pairs_interp, b.vu1.jit.stats.compiles, b.vu1.jit.stats.revalidated, b.gs.stats[crate::gs::STAT_XGKICKS]);
    }
    (ha, hb, fails, msg)
}

/// Benchmark workload: `runs` VU1 runs of the transform loop over `verts` vertices each
/// (no XGKICK). Returns the number of instruction pairs executed and the state hash.
pub fn bench(verts: u32, runs: u32, jit: bool) -> (u64, u64) {
    let prog = transform_program(verts, 0x300, false);
    let mk = || {
        let mut bus = Box::new(Bus::new());
        bus.vu1.float_accurate = FLOAT_ACCURATE.load(core::sync::atomic::Ordering::Relaxed);
        load(&mut bus.vu1, 0, &prog);
        transform_data(&mut bus.vu1, verts, 0x300, 99);
        bus
    };
    // Pairs per run, counted by stepping the interpreter once (the input does not change
    // between runs, so neither does the path through the program).
    let per_run = {
        let mut bus = mk();
        bus.vu1.start(Some(0));
        let mut end_after = false;
        let mut n = 0u64;
        loop {
            n += 1;
            let (vu, other) = (&mut bus.vu1, &mut bus.vu0);
            let mut c = super::super::Ctx { other, gs: &mut bus.gs, macro_mode: false, kicked: false };
            if vu.step(&mut c, false, false, &mut end_after).is_some() || n >= super::super::MAX_INSTRUCTIONS {
                break;
            }
        }
        n
    };
    let mut bus = mk();
    bus.vu1.jit.enabled = jit;
    for _ in 0..runs {
        run(&mut bus, 1, Some(0));
    }
    (per_run * runs as u64, state_hash(&bus))
}

#[cfg(test)]
mod tests {
    #[test]
    fn fuzz_runs_translator_natively() {
        // Natively nothing is executed by compiled code, but every hot entry is planned and
        // translated and the dispatcher steps the interpreter.
        let r = super::run_opts(0x5EED, 120, 4, true);
        assert_eq!(r.failures, 0, "{}", r.first);
        assert!(r.runs > 0);
    }

    #[test]
    fn selftest_programs_run() {
        let (a, b, f, m) = super::selftest(3);
        assert_eq!(f, 0, "{m}");
        assert_eq!(a, b);
    }
}
