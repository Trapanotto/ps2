//! Differential fuzzer: random guest programs run through the block interpreter and through
//! the JIT (same `Ee::run` calls with random stop limits and budgets); every `run` result
//! and the final machine state must be identical. Exported to JavaScript as `ps2_jit_fuzz`
//! (the JIT only exists in wasm32 builds; natively the comparison is trivial but the
//! region planner and translator still run on every program).

use crate::bus::Bus;
use crate::ee::cop0::STATUS;
use crate::ee::Ee;

const BASE: u32 = 0x8000_1000;
const DATA: u32 = 0x8002_0000;
/// Table of instruction words that self-modifying stores copy into the program.
const SAFE: u32 = DATA + 0x400;
/// 32 quadwords of MMI edge patterns (`edge128`).
const EDGE: u32 = DATA + 0x600;
const N: u32 = 96;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn i(opc: u32, rs: u32, rt: u32, imm: i32) -> u32 {
    (opc << 26) | (rs << 21) | (rt << 16) | (imm as u32 & 0xFFFF)
}
fn j(t: u32) -> u32 {
    (2 << 26) | ((t >> 2) & 0x03FF_FFFF)
}
fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
    i(0x09, rs, rt, imm)
}

const SAFE_WORDS: [u32; 8] = [
    0x0000_0000,              // nop
    0x2508_0001,              // addiu t0, t0, 1
    0x0128_4826,              // xor t1, t1, t0
    0x0008_50C0,              // sll t2, t0, 3
    0x3C0B_1234,              // lui t3, 0x1234
    0x8C2C_0010,              // lw t4, 16(at)
    0x016A_5821,              // addu t3, t3, t2
    0x0000_0000,
];

/// Random program of `N` instructions plus `j BASE; nop`.
fn program(rnd: &mut Rng) -> Vec<u32> {
    let mut prog = Vec::new();
    // One program in four is MMI-heavy (about 60 % of the picks), so that each of the
    // ~190 MMI / SA encodings is exercised often enough with chained edge values.
    let heavy = rnd.next() % 4 == 0;
    while prog.len() < N as usize {
        let k = prog.len() as u32;
        let r = rnd.next();
        let rd = 3 + (r >> 8) as u32 % 29; // never r0/r1/r2
        let rs = (r >> 16) as u32 % 32;
        let rt = (r >> 24) as u32 % 32;
        let imm = (r >> 32) as i32 as i16 as i32;
        match if heavy && (r >> 61) < 5 { 15 } else { r % 17 } {
            0 | 1 => {
                const F: [u32; 37] = [
                    0x00, 0x02, 0x03, 0x04, 0x06, 0x07, 0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14, 0x16, 0x17, 0x18,
                    0x19, 0x1A, 0x1B, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E,
                    0x2F, 0x38, 0x3A, 0x3B, 0x3C,
                ];
                let f = F[(r >> 40) as usize % F.len()];
                prog.push((rs << 21) | (rt << 16) | (rd << 11) | (((r >> 48) as u32 & 31) << 6) | f);
            }
            2 | 3 => {
                const O: [u32; 11] = [0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x18, 0x19, 0x0F];
                prog.push(i(O[(r >> 40) as usize % O.len()], rs, rd, imm));
            }
            4 => {
                // loads relative to r1 (data), some unaligned / faulting
                const O: [u32; 14] = [0x20, 0x21, 0x23, 0x24, 0x25, 0x27, 0x37, 0x1E, 0x31, 0x1A, 0x1B, 0x22, 0x26, 0x23];
                prog.push(i(O[(r >> 40) as usize % O.len()], 1, rd, imm & 0xFF));
            }
            5 => {
                const O: [u32; 10] = [0x28, 0x29, 0x2B, 0x3F, 0x1F, 0x39, 0x2A, 0x2E, 0x2C, 0x2D];
                prog.push(i(O[(r >> 40) as usize % O.len()], 1, rt, imm & 0xFF));
            }
            6 => {
                // branch within the program (target = any instruction)
                let t = (r >> 40) as u32 % N;
                let off = t as i32 - (k as i32 + 1);
                prog.push(match (r >> 52) % 13 {
                    0 => i(0x04, rs, rt, off),
                    1 => i(0x05, rs, rt, off),
                    2 => i(0x06, rs, 0, off),
                    3 => i(0x07, rs, 0, off),
                    4 => i(0x14, rs, rt, off),
                    5 => i(0x15, rs, rt, off),
                    6 => i(0x16, rs, 0, off),
                    7 => i(0x17, rs, 0, off),
                    8 => i(1, rs, [0, 1, 2, 3][(r >> 60) as usize % 4], off),
                    9 => i(1, rs, [0x10, 0x11, 0x12, 0x13][(r >> 60) as usize % 4], off),
                    10 => j(BASE + 4 * t),
                    11 => (0x11 << 26) | (8 << 21) | (((r >> 60) as u32 % 4) << 16) | (off as u32 & 0xFFFF), // bc1x
                    _ => (3 << 26) | (((BASE + 4 * t) >> 2) & 0x03FF_FFFF),
                });
            }
            7 => {
                let (f1, f2, f3) = (rs, rt, (r >> 44) as u32 % 32);
                prog.push(match (r >> 52) % 23 {
                    // mtc0 / mfc0 of registers moved inline (EPC, ErrorEPC, ...) or not
                    21 => (0x10 << 26) | (4 << 21) | (rt << 16) | ([14, 30, 7, 31, 24, 14][(f3 % 6) as usize] << 11),
                    22 => (0x10 << 26) | (rd << 16) | ([12, 14, 15, 30, 13, 9, 1, 7][(f3 % 8) as usize] << 11),
                    16 => (0x10 << 26) | (4 << 21) | (rt << 16) | (14 << 11), // mtc0 EPC
                    17 => (0x12 << 26) | (6 << 21) | (rt << 16) | ((1 + f3 % 15) << 11), // ctc2 vi
                    18 => (0x12 << 26) | (2 << 21) | (rd << 16) | ((f3 % 16) << 11), // cfc2
                    19 => (0x11 << 26) | (0x10 << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6) | 0x32, // c.eq.s
                    20 => (0x11 << 26) | (6 << 21) | (rt << 16) | (31 << 11), // ctc1 fcr31
                    0 => (0x10 << 26) | (rd << 16) | (9 << 11),  // mfc0 Count
                    1 => (0x10 << 26) | (rd << 16) | (13 << 11), // mfc0 Cause
                    2 => (0x11 << 26) | (4 << 21) | (rt << 16) | (f1 << 11), // mtc1
                    3 => (0x11 << 26) | (rd << 16) | (f1 << 11),             // mfc1
                    4 => (0x11 << 26) | (0x10 << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6), // add.s
                    5 => (0x11 << 26) | (0x10 << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6) | 2, // mul.s
                    6 => (0x11 << 26) | (0x14 << 21) | (f1 << 11) | (f3 << 6) | 0x20, // cvt.s.w
                    7 => (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (0x12 << 6) | 0x09, // pand
                    8 => (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | 0x08, // paddw
                    9 => (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | 0x18, // mult1
                    10 => (0x1C << 26) | (rd << 11) | 0x10,                          // mfhi1
                    11 => (0x12 << 26) | (5 << 21) | (rt << 16) | (f1 << 11),        // qmtc2
                    12 => (0x12 << 26) | (1 << 21) | (rd << 16) | (f1 << 11),        // qmfc2
                    13 => (0x12 << 26) | (1 << 25) | (0xF << 21) | (f2 << 16) | (f1 << 11) | (f3 << 6) | 0x28, // vadd
                    14 => i(0x36, 1, f1, imm & 0xF0),                                // lqc2
                    _ => i(0x3E, 1, f1, imm & 0xF0),                                 // sqc2
                });
            }
            8 => {
                // self-modifying code: copy a safe instruction word over a program word
                let s = (r >> 40) as u32 % SAFE_WORDS.len() as u32;
                let t = (r >> 44) as u32 % (N + 8);
                prog.push(i(0x23, 1, rd, (SAFE - DATA + 4 * s) as i32));
                prog.push(i(0x2B, 2, rd, 4 * t as i32));
            }
            9 => {
                // scratchpad / device registers (slow paths, timer reads, iop_sync, soft exits)
                let w = match (r >> 40) % 6 {
                    0 => i(0x23, rd, rd, ((r >> 48) as i32 & 0xFC) as i32), // lw spr
                    1 => i(0x2B, rd, rt, ((r >> 48) as i32 & 0xF8) as i32), // sw spr
                    2 => i(0x3F, rd, rt, ((r >> 48) as i32 & 0xF8) as i32), // sd spr
                    3 => i(0x37, rd, rd, ((r >> 48) as i32 & 0xF8) as i32), // ld spr
                    4 => i(0x1E, rd, rd, 0x10),                             // lq spr
                    _ => i(0x1F, rd, rt, 0x20),                             // sq spr
                };
                prog.push(i(0x0F, 0, rd, 0x7000));
                prog.push(w);
            }
            10 => {
                let (hi, w) = match (r >> 40) % 4 {
                    0 => (0x1000, i(0x23, rd, rd, 0)),       // T0_COUNT
                    1 => (0x1000, i(0x23, rd, rd, 0x800)),   // T1_COUNT
                    2 => (0x1001, i(0x23, rd, rd, -0x0E00)), // SIF (0x1000F200)
                    _ => (0x1001, i(0x2B, rd, 0, -0x1000)),  // INTC_STAT (0x1000F000) <- 0
                };
                prog.push(i(0x0F, 0, rd, hi));
                prog.push(w);
            }
            11 if (r >> 40) % 3 == 0 => {
                // Multi-block polling loop (exercises the probe / parking with the JIT):
                // L: jal F; nop; beq rd, zero, L; nop; j out; nop; F: lw rd, x(r1); jr ra; nop
                let rd = if rd == 31 { 30 } else { rd };
                prog.extend_from_slice(&[
                    (3 << 26) | (((BASE + 4 * (k + 6)) >> 2) & 0x03FF_FFFF),
                    0,
                    i(0x04, rd, 0, -3),
                    0,
                    j(BASE + 4 * (k + 9)),
                    0,
                    i(0x23, 1, rd, ((r >> 48) as i32 & 0x3C) as i32),
                    (31 << 21) | 0x08,
                    0,
                ]);
            }
            11 => {
                // TLB-mapped pages (see `setup`): 0x0060_0000 even read/write, odd read-only
                // (TLB modified), 0x0062_0000 invalid, 0x0064_0000 unmapped (refill).
                const O: [u32; 14] = [0x23, 0x2B, 0x37, 0x3F, 0x20, 0x28, 0x1E, 0x1F, 0x22, 0x2E, 0x36, 0x3E, 0x24, 0x29];
                let page = [0x0060, 0x0060, 0x0060, 0x0062, 0x0064][(r >> 42) as usize % 5];
                let off = (r >> 48) as i32 & if (r >> 45) % 4 == 0 { 0x1FFF } else { 0x1FF8 };
                prog.push(i(0x0F, 0, rd, page));
                prog.push(i(O[(r >> 52) as usize % O.len()], rd, 3 + rt % 29, off));
            }
            12 | 13 => prog.push(cop2_op(r, rnd.next())),
            14 => prog.push(fpu_op(r)),
            15 | 16 => {
                // MMI / SA moves on adversarial operands: sometimes load a 128-bit edge
                // pattern first; a small register set lets results feed each other.
                if (r >> 46) % 2 == 0 {
                    let x = 3 + (r >> 40) as u32 % 6;
                    prog.push(i(0x1E, 1, x, (EDGE - DATA) as i32 + 16 * ((r >> 48) as i32 % 32)));
                }
                prog.push(mmi_pick(rnd));
                if (r >> 52) % 3 == 0 {
                    prog.push(mmi_pick(rnd));
                }
            }
            _ => prog.push(0),
        }
    }
    prog.truncate(N as usize);
    prog.push(j(BASE));
    prog.push(0);
    prog
}

/// A random VU0 macro instruction or COP2 move (never VCALLMS / CTC2 FBRST, CMSAR1).
fn cop2_op(r: u64, r2: u64) -> u32 {
    let reg = |x: u64| if x % 4 == 0 { (x >> 2) as u32 % 32 } else { (x >> 2) as u32 % 6 };
    let (ft, fs, fd) = (reg(r >> 8), reg(r >> 16), reg(r >> 24));
    let dest = if (r >> 32) % 3 == 0 { 0xF } else { (r >> 34) as u32 & 0xF };
    let gpr = 3 + (r >> 40) as u32 % 29;
    let macro_ = |f: u32, fd: u32| (0x12 << 26) | (1 << 25) | (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | f;
    match r2 % 16 {
        // the BIOS's favourites: MULAx / MADDAy / MADDAz / MADDw, MULq, ADDy, FTOI4, DIV, WAITQ
        0 => macro_(0x3C | (r2 >> 8) as u32 % 4, 0x06),
        1 => macro_(0x3C | (r2 >> 8) as u32 % 4, 0x02),
        2 => macro_(0x08 + (r2 >> 8) as u32 % 4, fd),
        3 => macro_(0x1C, fd),
        4 => macro_((r2 >> 8) as u32 % 4, fd),
        5 => macro_(0x3C | (r2 >> 8) as u32 % 4, 0x05),
        6 => macro_(0x3C | (r2 >> 8) as u32 % 4, 0x0E), // DIV / SQRT / RSQRT / WAITQ
        7 => macro_(0x3C | (r2 >> 8) as u32 % 4, 0x0C), // MOVE / MR32
        8 => macro_(0x28 + (r2 >> 8) as u32 % 8, fd),
        9 => (0x12 << 26) | (2 << 21) | (gpr << 16) | (((r2 >> 8) as u32 % 32) << 11), // cfc2
        10 => {
            let rd = [0, 1, 5, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27][(r2 >> 8) as usize % 13];
            (0x12 << 26) | (6 << 21) | (gpr << 16) | (rd << 11) // ctc2
        }
        11 => (0x12 << 26) | (1 << 21) | (gpr << 16) | (fs << 11), // qmfc2
        12 => (0x12 << 26) | (5 << 21) | (gpr << 16) | (fs << 11), // qmtc2
        13 => i(if r2 & 0x100 != 0 { 0x36 } else { 0x3E }, 1, fs, ((r2 >> 16) as i32 & 0x1F0) - 0x80), // lqc2 / sqc2
        _ => {
            // anything else (not VCALLMS)
            let f = (r2 >> 8) as u32 % 0x40;
            let f = if matches!(f, 0x38 | 0x39) { 0x3F } else { f };
            macro_(f, (r2 >> 16) as u32 % 32)
        }
    }
}

/// A random MMI instruction (every table, reserved encodings included) or SA move. Registers
/// are mostly from r3..r8 (where the edge patterns are loaded), sometimes r0 or anything.
fn mmi_op(r: u64) -> u32 {
    let reg = |x: u64| match x % 8 {
        0 => 0,
        1 => (x >> 3) as u32 % 32,
        _ => 3 + (x >> 3) as u32 % 6,
    };
    let (rs, rt) = (reg(r >> 8), reg(r >> 16));
    let rd = match (r >> 24) % 8 {
        0 => 0,
        1 => 3 + (r >> 27) as u32 % 29,
        _ => 3 + (r >> 27) as u32 % 6,
    };
    let sub = (r >> 32) as u32 % 32;
    let w = |f: u32, sa: u32| (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | f;
    match (r >> 40) % 16 {
        0..=7 => w([0x08, 0x28, 0x09, 0x29][(r >> 44) as usize % 4], sub),
        8..=10 => {
            const F: [u32; 21] = [
                0x00, 0x01, 0x20, 0x21, 0x04, 0x10, 0x11, 0x12, 0x13, 0x18, 0x19, 0x1A, 0x1B, 0x30, 0x31, 0x34, 0x36, 0x37, 0x3C,
                0x3E, 0x3F,
            ];
            let f = F[(r >> 44) as usize % F.len()];
            w(f, if f == 0x30 { sub % 6 } else { sub })
        }
        11 => w((r >> 44) as u32 % 64, sub),
        12 => (1 << 26) | (rs << 21) | (0x18 << 16) | ((r >> 48) as u32 & 0xFFFF), // mtsab
        13 => (1 << 26) | (rs << 21) | (0x19 << 16) | ((r >> 48) as u32 & 0xFFFF), // mtsah
        14 if (r >> 50) & 1 == 0 => (rs << 21) | 0x29,                             // mtsa
        14 => (rd << 11) | 0x28,                                                   // mfsa
        _ => w(0x28, 0x1B),                                                        // qfsrv
    }
}

/// An MMI / SA instruction. While a deliberately broken MMI translation is selected
/// (`emit::BREAK_MMI`, fuzzer self-check), half of the picks are instructions it affects.
fn mmi_pick(rnd: &mut Rng) -> u32 {
    let k = crate::ee::jit::emit::BREAK_MMI.load(core::sync::atomic::Ordering::Relaxed);
    let w = mmi_op(rnd.next());
    if k == 0 || rnd.next() % 2 == 0 {
        return w;
    }
    (0..4000).map(|_| mmi_op(rnd.next())).find(|&w| affected(k, w)).unwrap_or(w)
}

/// Whether broken MMI variant `k` changes instruction `w`.
fn affected(k: u32, w: u32) -> bool {
    let (f, sub) = (w & 0x3F, (w >> 6) & 31);
    let mmi = w >> 26 == 0x1C;
    match k {
        1 => mmi && f == 0x28 && sub == 0x18,                           // PADDUB
        2 => mmi && f == 0x08 && matches!(sub, 0x10 | 0x11),            // PADDSW / PSUBSW
        3 => mmi && f == 0x28 && sub == 0x1B,                           // QFSRV
        4 => mmi && f == 0x00,                                          // MADD
        5 => mmi && (matches!(f, 0x1A | 0x1B) || (matches!(f, 0x09 | 0x29) && sub == 0x0D) || (f == 0x09 && sub == 0x1D)),
        6 => mmi && f == 0x30 && sub == 2,                              // PMFHL.SLW
        7 => mmi && f == 0x09 && sub == 0x15,                           // PHMSBH
        8 => w >> 26 == 1 && matches!((w >> 16) & 31, 0x18 | 0x19),     // MTSAB / MTSAH
        _ => false,
    }
}

/// A word biased towards MMI edge cases: zero, all-ones, sign / saturation boundaries of
/// words, halfwords and bytes, small values (division), or random.
fn edge_word(r: u64) -> u32 {
    const E: [u32; 24] = [
        0, 0xFFFF_FFFF, 0x7FFF_FFFF, 0x8000_0000, 1, 0xFFFF_FFFE, 0x8000_0001, 0x7FFF_FFFE, 0x7FFF_8000, 0x8000_7FFF, 0xFFFF_0000,
        0x0000_FFFF, 0x7F80_FF01, 0x807F_00FF, 0x7F7F_7F7F, 0x8080_8080, 0xFF00_FF00, 0x0001_0001, 0x8000_8000, 0x7FFF_7FFF,
        0xFFFF_8000, 0x0000_8000, 0x0000_7FFF, 0x0000_0002,
    ];
    match r % 4 {
        0 => (r >> 8) as u32,
        _ => E[(r >> 2) as usize % E.len()],
    }
}

fn edge128(g: &mut Rng) -> u128 {
    (0..4).fold(0, |v, k| v | (edge_word(g.next()) as u128) << (32 * k))
}

/// A random COP1 instruction (single / word formats).
fn fpu_op(r: u64) -> u32 {
    const F: [u32; 25] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x16, 0x18, 0x19, 0x1A, 0x1C, 0x1D, 0x1E, 0x1F, 0x24, 0x28, 0x29,
        0x30, 0x32, 0x34, 0x36, 0x34, 0x03,
    ];
    let reg = |x: u64| (x as u32) % 8;
    let (ft, fs, fd) = (reg(r >> 8), reg(r >> 16), reg(r >> 24));
    if (r >> 40) % 8 == 0 {
        return (0x11 << 26) | (0x14 << 21) | (fs << 11) | (fd << 6) | 0x20; // cvt.s.w
    }
    (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | F[(r >> 44) as usize % F.len()]
}

/// A float bit pattern biased towards the PS2 special cases (denormals, exponent 255,
/// results that round to the smallest normal, overflow).
fn special_float(r: u64) -> u32 {
    let sign = ((r & 1) as u32) << 31;
    let mant = (r >> 8) as u32 & 0x7F_FFFF;
    let e = match (r >> 1) % 10 {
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

fn setup(prog: &[u32], round: u64) -> (Box<Ee>, Box<Bus>) {
    let mut ee = Box::new(Ee::new());
    let mut bus = Box::new(Bus::new());
    let fa = crate::vu::jit::fuzz::FLOAT_ACCURATE.load(core::sync::atomic::Ordering::Relaxed);
    ee.float_accurate = fa;
    bus.vu0.float_accurate = fa;
    bus.vu1.float_accurate = fa;
    let handler = [
        (0x10 << 26) | (26 << 16) | (14 << 11),             // mfc0 k0, EPC
        addiu(26, 26, 4),                                   // skip the faulting instruction
        (0x10 << 26) | (4 << 21) | (26 << 16) | (14 << 11), // mtc0 k0, EPC
        (0x10 << 26) | (0x10 << 21) | 0x18,                 // eret
    ];
    for (k, w) in prog.iter().enumerate() {
        bus.write32(BASE + 4 * k as u32, *w);
    }
    // Address space: the kernel's default mapping (kuseg I/O and scratchpad as before) plus
    // test pages: 0x0060_0000 even -> DATA's page (read / write), odd -> the next page (read
    // only: TLB modified), 0x0062_0000 invalid (TLB invalid), 0x0064_0000 unmapped (refill).
    bus.mmu.install_flat();
    let pfn = |p: u32| (p & 0x1FFF_FFFF) >> 12 << 6;
    bus.mmu.write(40, 0, 0x0060_0000, pfn(DATA) | 0x1F, pfn(DATA + 0x1000) | 0x1B);
    bus.mmu.write(41, 0, 0x0062_0000, pfn(DATA) | 0x1D, pfn(DATA) | 0x1D);
    // The same skip-the-instruction handler at the refill and the common vector.
    for (k, w) in handler.iter().enumerate() {
        bus.write32(0x8000_0000 + 4 * k as u32, *w);
        bus.write32(0x8000_0180 + 4 * k as u32, *w);
    }
    for k in 0..256 {
        bus.write32(DATA + 4 * k, (k.wrapping_mul(0x9E37_79B9)) ^ 0xA5A5_0000);
    }
    for (k, w) in SAFE_WORDS.iter().enumerate() {
        bus.write32(SAFE + 4 * k as u32, *w);
    }
    let mut s = 0x0F0F_1234_5678u64 ^ round;
    for r in 3..32 {
        s = s.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        ee.gpr[r] = (s as u128) << 64 | (s >> (r % 40)) as u128;
    }
    let mut fl = Rng(round.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for r in 1..32 {
        for l in 0..4 {
            bus.vu0.vf[r][l] = special_float(fl.next());
        }
    }
    for l in 0..4 {
        bus.vu0.acc[l] = special_float(fl.next());
    }
    bus.vu0.q = special_float(fl.next());
    bus.vu0.i = special_float(fl.next());
    for r in 0..32 {
        ee.fpr[r] = special_float(fl.next());
    }
    for k in 16..48 {
        // float data for LQC2 / LWC1 (offsets 0x40..0xC0 from r1)
        bus.write32(DATA + 4 * k, special_float(fl.next()));
    }
    // MMI edge patterns: in memory (`EDGE`), in some registers, in HI / LO and SA.
    let mut eg = Rng(round.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
    for k in 0..32 {
        let v = edge128(&mut eg);
        for w in 0..4 {
            bus.write32(EDGE + 16 * k + 4 * w, (v >> (32 * w)) as u32);
        }
    }
    for r in 3..9 {
        if eg.next() % 2 == 0 {
            ee.gpr[r] = edge128(&mut eg);
        }
    }
    ee.gpr[1] = DATA as u128;
    ee.gpr[2] = BASE as u128;
    ee.hi = edge128(&mut eg);
    ee.lo = edge128(&mut eg);
    ee.sa = (eg.next() % 128) as u32;
    ee.cop0[STATUS] = 0;
    ee.set_pc(BASE);
    (ee, bus)
}

/// Result of a fuzz run.
#[derive(Default, Debug)]
pub struct Report {
    pub rounds: u32,
    pub failures: u32,
    pub first: String,
    /// JIT activity summed over rounds: region calls, resumes, compiled regions.
    pub calls: u64,
    pub resumes: u64,
    pub regions: u64,
    pub exits: [u64; 6],
    /// `run` calls that started with a polling-loop probe running, and probe skips.
    pub probing: u64,
    pub loop_skips: u64,
    /// TLB exceptions (refill, invalid, modified) taken by the JIT side.
    pub tlb_faults: u64,
    /// MMI / SA-move instructions in the programs, and the distinct MMI encodings among them
    /// (funct x sub-opcode for the four sub-tables, funct otherwise; reserved ones included).
    pub mmi_ops: u64,
    pub mmi_kinds: u32,
    mmi_seen: std::collections::HashSet<u32>,
}

fn compare(a: &(Box<Ee>, Box<Bus>), b: &(Box<Ee>, Box<Bus>)) -> Option<String> {
    let (ae, ab) = (&a.0, &a.1);
    let (be, bb) = (&b.0, &b.1);
    if ab.sched.now() != bb.sched.now() {
        return Some(format!("cycles {} vs {}", ab.sched.now(), bb.sched.now()));
    }
    if (ae.pc, ae.next_pc, ae.branch_pending) != (be.pc, be.next_pc, be.branch_pending) {
        return Some(format!("pc {:08x}/{:08x}/{} vs {:08x}/{:08x}/{}", ae.pc, ae.next_pc, ae.branch_pending, be.pc, be.next_pc, be.branch_pending));
    }
    for r in 0..32 {
        if ae.gpr[r] != be.gpr[r] {
            return Some(format!("gpr {r}: {:032x} vs {:032x}", ae.gpr[r], be.gpr[r]));
        }
    }
    if (ae.hi, ae.lo) != (be.hi, be.lo) {
        return Some(format!("hi/lo {:032x}/{:032x} vs {:032x}/{:032x}", ae.hi, ae.lo, be.hi, be.lo));
    }
    if ae.sa != be.sa {
        return Some(format!("sa {:x} vs {:x}", ae.sa, be.sa));
    }
    if (ae.fpr, ae.fcr31, ae.facc) != (be.fpr, be.fcr31, be.facc) {
        return Some("fpu".into());
    }
    if ae.cop0 != be.cop0 {
        let r = (0..32).find(|&r| ae.cop0[r] != be.cop0[r]).unwrap();
        return Some(format!("cop0[{r}] {:08x} vs {:08x}", ae.cop0[r], be.cop0[r]));
    }
    let (u, v) = (&ab.vu0, &bb.vu0);
    if let Some(r) = (0..32).find(|&r| u.vf[r] != v.vf[r]) {
        return Some(format!("vu0 vf{r} {:08x?} vs {:08x?}", u.vf[r], v.vf[r]));
    }
    if (u.vi, u.acc, u.q, u.p, u.i, u.r) != (v.vi, v.acc, v.q, v.p, v.i, v.r) {
        return Some(format!("vu0 vi/acc/q/p/i/r {:x?} vs {:x?}", (u.vi, u.acc, u.q, u.p, u.i, u.r), (v.vi, v.acc, v.q, v.p, v.i, v.r)));
    }
    if (u.mac, u.status, u.clip, u.cmsar) != (v.mac, v.status, v.clip, v.cmsar) {
        return Some(format!("vu0 mac/status/clip {:x?} vs {:x?}", (u.mac, u.status, u.clip), (v.mac, v.status, v.clip)));
    }
    if ab.ram[0x1000..0x2_2000] != bb.ram[0x1000..0x2_2000] {
        return Some("ram".into());
    }
    if ab.scratchpad != bb.scratchpad {
        return Some("scratchpad".into());
    }
    let (s, t) = (ab.mmu.stats, bb.mmu.stats);
    if (s.refills, s.invalid, s.modified, s.addr_errors) != (t.refills, t.invalid, t.modified, t.addr_errors) {
        return Some(format!("TLB exceptions {s:?} vs {t:?}"));
    }
    None
}

/// Run `rounds` random programs from `seed`. `cycles` per program.
#[cfg_attr(not(test), allow(dead_code))]
pub fn run(seed: u64, rounds: u32, cycles: u64) -> Report {
    run_opts(seed, rounds, cycles, false)
}

/// `detail`: compare after every `run` call and list the program of the first failure.
pub fn run_opts(seed: u64, rounds: u32, cycles: u64, detail: bool) -> Report {
    let mut rep = Report::default();
    let mut rnd = Rng(seed | 1);
    for round in 0..rounds as u64 {
        let prog = program(&mut rnd);
        for &w in &prog {
            if w >> 26 == 0x1C || crate::ee::jit::emit::is_sa_op(w) {
                rep.mmi_ops += 1;
                let f = w & 0x3F;
                let key = if w >> 26 != 0x1C {
                    0x1000 | if w >> 26 == 0 { f } else { 0x40 | (w >> 16) & 31 }
                } else if matches!(f, 0x08 | 0x09 | 0x28 | 0x29) { f << 5 | (w >> 6) & 31 } else { 0x800 | f };
                rep.mmi_seen.insert(key);
            }
        }
        rep.mmi_kinds = rep.mmi_seen.len() as u32;
        let mut a = setup(&prog, round);
        let mut b = setup(&prog, round);
        b.0.jit.enabled = true;
        b.0.jit.threshold = 1 + (round % 3) as u16;
        b.0.jit.batch = 1;
        let lseed = rnd.next() | 1;
        let mut la = Rng(lseed);
        let mut lb = Rng(lseed);
        let mut fail = None;
        let mut calls = 0;
        // Interpreter and JIT side by side with identical run() arguments.
        let mut prev = String::new();
        while a.1.sched.now() < cycles && fail.is_none() {
            let ent = |m: &(Box<Ee>, Box<Bus>)| {
                let pc = m.0.pc;
                match m.0.blocks.map.get(super::map_index(pc)) {
                    Some(e) if e.pc == pc => format!("[len {} plen {} pure {} fails {} pfails {}]", e.len, e.plen, e.pure_, e.fails, e.pfails),
                    _ => "[-]".into(),
                }
            };
            let calls0 = b.0.jit.stats.calls;
            let pr = Rng(la.0).next();
            let par = format!("lim +{} budget {} idle {}", 1 + pr % 600, if pr & 0x10000 != 0 { u64::MAX } else { 1 + (pr >> 20) % 300 }, pr & 0x20000 != 0);
            let jd = format!("{} bm {} words {:x?}", b.0.jit.describe(b.0.pc), b.0.block_max, (0..8).map(|k| crate::ee::mem::rd32(&mut b.1, b.0.pc + 4 * k)).collect::<Vec<_>>());
            let before = format!("{par} [{jd}] pc {:08x} now {} bp {} probing {}/{} A{} B{}", a.0.pc, a.1.sched.now(), a.0.branch_pending, a.0.probing, b.0.probing, ent(&a), ent(&b));
            let step = |m: &mut (Box<Ee>, Box<Bus>), l: &mut Rng| {
                let now = m.1.sched.now();
                let r = l.next();
                let lim = now + 1 + r % 600;
                let budget = if r & 0x10000 != 0 { u64::MAX } else { 1 + (r >> 20) % 300 };
                let idle = if r & 0x20000 != 0 { budget } else { 0 };
                let c = m.0.run(&mut m.1, lim, budget, idle);
                m.1.sched.advance(c as u64);
                // Like `System::run_slice` (most of the time).
                if r & 0x40000 != 0 {
                    m.0.iop_sync = false;
                }
                c
            };
            rep.probing += b.0.probing as u64;
            b.0.jit.diag = detail;
            b.0.jit.log.clear();
            let ca = step(&mut a, &mut la);
            let cb = step(&mut b, &mut lb);
            calls += 1;
            if ca != cb {
                fail = Some(format!("run #{calls} [{before}; prev {prev}]: {ca} vs {cb} cycles (pc {:08x} vs {:08x}) jit kind {} calls {} res {:08x}/{} idle skips {}/{} fails A{} B{} log{}", a.0.pc, b.0.pc, b.0.jio.kind, b.0.jit.stats.calls - calls0, b.0.jio.res_pc, b.0.jio.res_k, a.0.stats.idle_skips, b.0.stats.idle_skips, ent(&a), ent(&b), b.0.jit.log));
            } else if detail || calls % 64 == 0 {
                fail = compare(&a, &b).map(|s| format!("after run #{calls} [{before}; prev {prev}] (jit kind {}): {s}", b.0.jio.kind));
            }
            prev = before;
        }
        if fail.is_none() {
            fail = compare(&a, &b);
        }
        let st = &b.0.jit.stats;
        rep.calls += st.calls;
        rep.resumes += st.resumes;
        rep.regions += st.regions;
        rep.loop_skips += b.0.stats.loop_skips;
        let ts = b.1.mmu.stats;
        rep.tlb_faults += ts.refills + ts.invalid + ts.modified;
        for k in 0..6 {
            rep.exits[k] += st.exits[k];
        }
        rep.rounds += 1;
        if let Some(f) = fail {
            if rep.failures == 0 {
                rep.first = format!("seed {seed:x} round {round}: {f}");
                if detail {
                    let mut d = String::new();
                    for (k, w) in prog.iter().enumerate() {
                        let pc = BASE + 4 * k as u32;
                        d += &format!("\n{pc:08x}: {:08x}  {}", w, crate::ee::disasm::disassemble(*w, pc));
                    }
                    rep.first += &d;
                }
            }
            rep.failures += 1;
        }
    }
    rep
}

#[cfg(test)]
mod tests {
    #[test]
    fn fuzz_runs_translator_natively() {
        // Natively nothing is executed by the JIT, but every hot region is planned and
        // translated (the module encoder runs, host compilation then fails).
        let r = super::run(0x5EED, 40, 20_000);
        assert_eq!(r.failures, 0, "{}", r.first);
        assert!(r.tlb_faults > 0, "the mapped test pages raise TLB exceptions");
    }
}

#[cfg(test)]
mod debug {
    use super::*;
    #[test]
    #[ignore]
    fn debug_round() {
        let seed: u64 = std::env::var("FZ_SEED").ok().and_then(|s| u64::from_str_radix(&s, 16).ok()).unwrap_or(1);
        let round: u64 = std::env::var("FZ_ROUND").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut rnd = Rng(seed | 1);
        let mut prog = Vec::new();
        let mut lseed = 0;
        for _ in 0..=round {
            prog = program(&mut rnd);
            lseed = rnd.next() | 1;
        }
        let mut a = setup(&prog, round);
        let mut la = Rng(lseed);
        for call in 1..=20 {
            let now = a.1.sched.now();
            let r = la.next();
            let lim = now + 1 + r % 600;
            let budget = if r & 0x10000 != 0 { u64::MAX } else { 1 + (r >> 20) % 300 };
            let idle = if r & 0x20000 != 0 { budget } else { 0 };
            let pc = a.0.pc;
            let ex0 = a.0.stats.exits;
            let c = a.0.run(&mut a.1, lim, budget, idle);
            a.1.sched.advance(c as u64);
            println!("#{call} pc {pc:08x} now {now} lim {lim} budget {budget} -> {c} pc {:08x} exits {:?} -> {:?} idle_skips {}", a.0.pc, ex0, a.0.stats.exits, a.0.stats.idle_skips);
        }
    }
}
