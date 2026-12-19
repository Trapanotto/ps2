//! IPU tests: bit reader, VLC tables and decoding, IDCT accuracy (IEEE 1180), colour
//! conversion, and whole commands through the register / FIFO / DMA interface.

use super::*;
use crate::bus::Bus;

// ---- helpers ---------------------------------------------------------------------------------

/// MSB-first bit writer.
#[derive(Default)]
struct Bw {
    bytes: Vec<u8>,
    n: usize,
}

impl Bw {
    fn bit(&mut self, b: u32) {
        if self.n % 8 == 0 {
            self.bytes.push(0);
        }
        if b != 0 {
            *self.bytes.last_mut().unwrap() |= 0x80 >> (self.n % 8);
        }
        self.n += 1;
    }
    fn put(&mut self, v: u32, len: u32) {
        for k in (0..len).rev() {
            self.bit((v >> k) & 1);
        }
    }
    fn code(&mut self, s: &str) {
        for c in s.bytes() {
            self.bit((c == b'1') as u32);
        }
    }
    /// Byte-align with zeros, then pad to whole quadwords.
    fn finish(mut self) -> Vec<u8> {
        while self.n % 8 != 0 {
            self.bit(0);
        }
        while self.bytes.len() % 16 != 0 {
            self.bytes.push(0);
        }
        self.bytes
    }
    fn start_code(&mut self, code: u8) {
        while self.n % 8 != 0 {
            self.bit(0);
        }
        self.put(0x0000_01, 24);
        self.put(code as u32, 8);
    }
}

fn code_of(t: &'static [(&'static str, i32)], v: i32) -> &'static str {
    t.iter().find(|e| e.1 == v).expect("value in table").0
}

/// Write one coefficient (run, level) with table B.14 (`one` = false) or B.15, escape if the
/// pair has no code. `first_nonintra`: "1s" for (0, +-1).
fn put_coef(w: &mut Bw, one: bool, run: u32, level: i32, first_nonintra: bool, mpeg1: bool) {
    if first_nonintra && run == 0 && level.abs() == 1 {
        w.bit(1);
        w.bit((level < 0) as u32);
        return;
    }
    let codes = vlc::dct_codes(one);
    if let Some(e) = codes.iter().find(|e| e.1 == K_COEF && e.2 == run && e.3 == level.unsigned_abs()) {
        w.code(&e.0);
        w.bit((level < 0) as u32);
    } else {
        w.code("000001");
        w.put(run, 6);
        if mpeg1 {
            if (-127..=127).contains(&level) {
                w.put(level as u8 as u32, 8);
            } else if level > 0 {
                w.put(0, 8);
                w.put(level as u32, 8);
            } else {
                w.put(0x80, 8);
                w.put((level + 256) as u32, 8);
            }
        } else {
            w.put(level as u32 & 0xFFF, 12);
        }
    }
}

fn put_eob(w: &mut Bw, one: bool) {
    w.code(if one { "0110" } else { "10" });
}

/// Encode an intra block: DC differential `dcd` and AC (run, level) pairs.
fn put_intra_block(w: &mut Bw, chroma: bool, dcd: i32, ac: &[(u32, i32)], one: bool) {
    let size = if dcd == 0 { 0 } else { 32 - dcd.unsigned_abs().leading_zeros() };
    w.code(code_of(if chroma { vlc::B13_DC_CHROMA } else { vlc::B12_DC_LUMA }, size as i32));
    if size > 0 {
        let v = if dcd > 0 { dcd as u32 } else { (dcd + (1 << size) - 1) as u32 };
        w.put(v, size);
    }
    for &(r, l) in ac {
        put_coef(w, one, r, l, false, false);
    }
    put_eob(w, one);
}

/// Dequantised intra coefficients in raster order (MPEG-2 rules), independent of the decoder.
fn expect_intra(dc: i32, idp: u32, ac: &[(u32, i32)], w: &[u8; 64], qs: i32, scan: &[u8; 64]) -> [i32; 64] {
    let mut f = [0i32; 64];
    f[0] = dc * (8 >> idp);
    let mut i = 0usize;
    for &(r, l) in ac {
        i += r as usize + 1;
        let p = scan[i] as usize;
        f[p] = ((2 * l * w[p] as i32 * qs) / 32).clamp(-2048, 2047);
    }
    if f.iter().sum::<i32>() & 1 == 0 {
        f[63] ^= 1;
    }
    f
}

fn bus() -> Bus {
    let mut b = Bus::new();
    b.mmu.install_flat();
    b.write32(0x1000_E000, 1); // D_CTRL.DMAE
    b
}

fn run_events(b: &mut Bus, cycles: u64) {
    let end = b.sched.now() + cycles;
    loop {
        let next = b.sched.next_timestamp();
        if next > end {
            break;
        }
        b.sched.set_now(next.max(b.sched.now()));
        while let Some((_, ev)) = b.sched.pop_due() {
            match ev {
                Event::Dmac(ch) => crate::dmac::on_event(b, ch),
                Event::Ipu => on_event(b),
                _ => {}
            }
        }
    }
    b.sched.set_now(end);
}

const D3: u32 = 0x1000_B000;
const D4: u32 = 0x1000_B400;

fn put_ram(b: &mut Bus, addr: u32, data: &[u8]) {
    b.ram[addr as usize..addr as usize + data.len()].copy_from_slice(data);
}

fn start_to_ipu(b: &mut Bus, addr: u32, qwc: u32) {
    b.write32(D4 + 0x10, addr);
    b.write32(D4 + 0x20, qwc);
    b.write32(D4, 0x101); // STR, normal, from memory
}

fn start_from_ipu(b: &mut Bus, addr: u32, qwc: u32) {
    b.write32(D3 + 0x10, addr);
    b.write32(D3 + 0x20, qwc);
    b.write32(D3, 0x100);
}

fn busy(b: &mut Bus) -> bool {
    b.read32(IPU_CTRL) >> 31 != 0
}

fn wait_idle(b: &mut Bus) {
    for _ in 0..1000 {
        if !busy(b) {
            return;
        }
        run_events(b, 1000);
    }
    panic!("IPU stays busy");
}

// ---- bit reader ------------------------------------------------------------------------------

#[test]
fn reader_bits_and_starve() {
    let data = [0b1010_1100u8, 0xFF, 0x00, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC];
    let mut r = Reader::new(&data, 0);
    assert_eq!(r.get(1), Ok(1));
    assert_eq!(r.get(3), Ok(0b010));
    assert_eq!(r.peek(), 0xCFF0_0123);
    assert_eq!(r.get(12), Ok(0xCFF));
    assert_eq!(r.get(32), Ok(0x0012_3456));
    assert_eq!(r.avail(), 24);
    assert_eq!(r.get(20), Ok(0x789AB));
    assert_eq!(r.peek(), 0xC000_0000, "zero padded");
    assert_eq!(r.get(5), Err(Stop::Starve(73)));
    assert_eq!(r.pos, 68, "a failed read does not move");
    assert_eq!(r.get(4), Ok(0xC));
    let mut r = Reader::new(&data, 3);
    let mut out = [0u8; 2];
    r.bytes(&mut out).unwrap();
    assert_eq!(out, [0b0110_0111, 0b1111_1000]);
}

// ---- VLC tables --------------------------------------------------------------------------------

fn kraft(codes: impl Iterator<Item = usize>) -> f64 {
    codes.map(|n| 0.5f64.powi(n as i32)).sum()
}

#[test]
fn vlc_tables_are_consistent() {
    let t = tables(); // building asserts prefix-freeness of the DCT tables
    let _ = t;
    // Complete codes: DC size tables.
    assert_eq!(kraft(vlc::B12_DC_LUMA.iter().map(|e| e.0.len())), 1.0);
    assert_eq!(kraft(vlc::B13_DC_CHROMA.iter().map(|e| e.0.len())), 1.0);
    // B.9: all 64 patterns once; only "000000000" unused.
    let mut seen = [false; 64];
    for e in vlc::B9_CBP {
        assert!(!seen[e.1 as usize], "cbp {} twice", e.1);
        seen[e.1 as usize] = true;
    }
    assert!(seen.iter().all(|&s| s));
    assert_eq!(kraft(vlc::B9_CBP.iter().map(|e| e.0.len())), 1.0 - 0.5f64.powi(9));
    // B.10 (each signed code stands for two): "0000000" and "00000010" are unused.
    assert_eq!(kraft(vlc::B10_MOTION.iter().map(|e| e.0.len())), 1.0 - 0.5f64.powi(7) - 0.5f64.powi(8));
    // B.14: complete except the 12-zero prefix (sign bits do not change the sum).
    let b14 = vlc::dct_codes(false);
    assert_eq!(b14.len(), 113, "111 run/level pairs + EOB + escape");
    assert_eq!(kraft(b14.iter().map(|e| e.0.len())), 1.0 - 0.5f64.powi(12));
    let b15 = vlc::dct_codes(true);
    assert_eq!(b15.len(), 113);
    // Both tables code the same run/level pairs.
    let mut p14: Vec<(u32, u32)> = b14.iter().filter(|e| e.1 == K_COEF).map(|e| (e.2, e.3)).collect();
    let mut p15: Vec<(u32, u32)> = b15.iter().filter(|e| e.1 == K_COEF).map(|e| (e.2, e.3)).collect();
    p14.sort();
    p15.sort();
    assert_eq!(p14, p15);
    // Every B.14 / B.15 code decodes to itself through the lookup tables.
    for (one, codes) in [(false, &b14), (true, &b15)] {
        let tab = if one { &tables().b15 } else { &tables().b14 };
        for (c, kind, run, level) in codes.iter() {
            let (v, n) = (u32::from_str_radix(c, 2).unwrap(), c.len() as u32);
            let peek = v << (32 - n) | (0x5555_5555 >> n);
            let (k, r, l, len) = tab.lookup(peek);
            assert_eq!((k, len), (*kind, n), "{c}");
            if k == K_COEF {
                assert_eq!((r, l as u32), (*run, *level), "{c}");
            }
        }
    }
    // Scans are permutations.
    for s in [&ZIGZAG, &ALTERNATE] {
        let mut v: Vec<u8> = s.to_vec();
        v.sort();
        assert!(v.iter().enumerate().all(|(i, &x)| i == x as usize));
    }
}

#[test]
fn vlc_decode_hand_built_streams() {
    // Two intra blocks (luma, chroma) with mixed short codes, long codes and escapes,
    // table B.14 then B.15, decoded with the decoder's block functions.
    let p = Params { idp: 1, alt_scan: false, ivf: false, qst: false, mpeg1: false, pct: 1, iq: [DEFAULT_INTRA, [16; 64]] };
    let ac: &[(u32, i32)] = &[(0, 3), (2, -1), (0, 40), (1, -18), (5, 3), (0, -200), (31, 1)];
    for one in [false, true] {
        let mut w = Bw::default();
        put_intra_block(&mut w, false, -37, ac, one);
        put_intra_block(&mut w, true, 5, &ac[..3], one);
        let data = w.finish();
        let mut pp = p.clone();
        pp.ivf = one;
        let mut r = Reader::new(&data, 0);
        let mut dc = [256; 3];
        let mut blk = [0i32; 64];
        intra_block(&mut r, &pp, 0, 10, &mut dc, &mut blk).unwrap();
        assert_eq!(dc[0], 256 - 37);
        assert_eq!(blk, expect_intra(256 - 37, 1, ac, &DEFAULT_INTRA, 10, &ZIGZAG), "luma, B.15 {one}");
        intra_block(&mut r, &pp, 1, 10, &mut dc, &mut blk).unwrap();
        assert_eq!(dc[1], 261);
        assert_eq!(blk, expect_intra(261, 1, &ac[..3], &DEFAULT_INTRA, 10, &ZIGZAG), "chroma");
    }
    // Non-intra block: "1s" first coefficient, alternate scan, non-intra matrix.
    let mut w = Bw::default();
    let nac: &[(u32, i32)] = &[(0, -1), (3, 2), (0, 1), (10, -1)];
    for (k, &(r, l)) in nac.iter().enumerate() {
        put_coef(&mut w, false, r, l, k == 0, false);
    }
    put_eob(&mut w, false);
    let data = w.finish();
    let mut p2 = p.clone();
    p2.alt_scan = true;
    let mut r = Reader::new(&data, 0);
    let mut blk = [0i32; 64];
    coefficients(&mut r, &p2, false, 8, &mut blk).unwrap();
    let mut f = [0i32; 64];
    let mut i: i32 = -1;
    for &(run, l) in nac {
        i += run as i32 + 1;
        f[ALTERNATE[i as usize] as usize] = ((2 * l + l.signum()) * 16 * 8) / 32;
    }
    if f.iter().sum::<i32>() & 1 == 0 {
        f[63] ^= 1;
    }
    assert_eq!(blk, f);
    // Short VLCs: MBAI 33 + escape, motion code -7, cbp 3.
    let t = tables();
    let mut w = Bw::default();
    w.code("00000011000");
    w.code("00000001000");
    w.code("0000011");
    w.bit(1);
    w.code("001101");
    let data = w.finish();
    let mut r = Reader::new(&data, 0);
    let dec = |r: &mut Reader, v: &vlc::Vlc| {
        let (n, x) = v.lookup(r.peek());
        r.skip(n).unwrap();
        x
    };
    assert_eq!(dec(&mut r, &t.mbai), 33);
    assert_eq!(dec(&mut r, &t.mbai), vlc::MBAI_ESCAPE);
    assert_eq!(dec(&mut r, &t.motion), 7);
    assert_eq!(r.get(1), Ok(1));
    assert_eq!(dec(&mut r, &t.cbp), 3);
}

#[test]
fn starved_block_reports_missing_bits() {
    let p = Params { idp: 0, alt_scan: false, ivf: false, qst: false, mpeg1: false, pct: 1, iq: [DEFAULT_INTRA, [16; 64]] };
    let mut w = Bw::default();
    put_intra_block(&mut w, false, 12, &[(0, 5), (4, -2), (0, 300)], false);
    let n = w.n;
    let data = w.finish();
    for cut in 1..n / 8 {
        let mut r = Reader::new(&data[..cut], 0);
        let mut dc = [128; 3];
        let mut blk = [0; 64];
        match intra_block(&mut r, &p, 0, 2, &mut dc, &mut blk) {
            Err(Stop::Starve(need)) => assert!(need > cut * 8, "cut {cut}: need {need}"),
            x => panic!("cut {cut}: {x:?}"),
        }
    }
}

// ---- IDCT --------------------------------------------------------------------------------------

fn ref_idct(f: &[i32; 64]) -> [i32; 64] {
    let c = |u: usize| if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
    let cs = |x: usize, u: usize| ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
    let mut tmp = [[0f64; 8]; 8];
    for v in 0..8 {
        for x in 0..8 {
            tmp[v][x] = (0..8).map(|u| c(u) / 2.0 * f[v * 8 + u] as f64 * cs(x, u)).sum();
        }
    }
    let mut out = [0i32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let s: f64 = (0..8).map(|v| c(v) / 2.0 * tmp[v][x] * cs(y, v)).sum();
            out[y * 8 + x] = ((s + 0.5).floor() as i32).clamp(-256, 255);
        }
    }
    out
}

fn ref_fdct(p: &[i32; 64]) -> [i32; 64] {
    let c = |u: usize| if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
    let cs = |x: usize, u: usize| ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
    let mut tmp = [[0f64; 8]; 8];
    for y in 0..8 {
        for u in 0..8 {
            tmp[y][u] = (0..8).map(|x| c(u) / 2.0 * p[y * 8 + x] as f64 * cs(x, u)).sum();
        }
    }
    let mut out = [0i32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let s: f64 = (0..8).map(|y| c(v) / 2.0 * tmp[y][u] * cs(y, v)).sum();
            out[v * 8 + u] = (s.round() as i32).clamp(-2048, 2047);
        }
    }
    out
}

/// IEEE 1180-1990 accuracy test (10000 blocks per range and sign; random generator of our
/// own instead of the standard's).
#[test]
fn idct_ieee1180() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (lo, hi) in [(256, 255), (5, 5), (300, 300)] {
        for sign in [1, -1] {
            let n = 10_000;
            let mut err_sum = [0i64; 64];
            let mut sq_sum = [0i64; 64];
            let mut peak = 0;
            for _ in 0..n {
                let mut p = [0i32; 64];
                for v in p.iter_mut() {
                    *v = sign * ((rnd() % (lo + hi + 1)) as i32 - lo as i32);
                }
                let f = ref_fdct(&p);
                let want = ref_idct(&f);
                let mut got = f;
                idct::idct(&mut got);
                for k in 0..64 {
                    let e = (got[k] - want[k]) as i64;
                    peak = peak.max(e.abs());
                    err_sum[k] += e;
                    sq_sum[k] += e * e;
                }
            }
            let nf = n as f64;
            assert!(peak <= 1, "({lo},{hi},{sign}): peak error {peak}");
            let pmse = sq_sum.iter().map(|&s| s as f64 / nf).fold(0.0, f64::max);
            let omse = sq_sum.iter().sum::<i64>() as f64 / nf / 64.0;
            let pme = err_sum.iter().map(|&s| (s as f64 / nf).abs()).fold(0.0, f64::max);
            let ome = (err_sum.iter().sum::<i64>() as f64 / nf / 64.0).abs();
            assert!(pmse <= 0.06, "({lo},{hi},{sign}): pixel mse {pmse}");
            assert!(omse <= 0.02, "({lo},{hi},{sign}): overall mse {omse}");
            assert!(pme <= 0.015, "({lo},{hi},{sign}): pixel mean error {pme}");
            assert!(ome <= 0.0015, "({lo},{hi},{sign}): overall mean error {ome}");
        }
    }
    let mut z = [0i32; 64];
    idct::idct(&mut z);
    assert!(z.iter().all(|&v| v == 0));
}

// ---- colour conversion -----------------------------------------------------------------------

#[test]
fn csc_values() {
    let th = Thresholds::default();
    let mut mb = [0u8; 384];
    // Row 0: black, white, red, blue (studio swing) - each as a 2x2 chroma cell.
    let cells = [(16u8, 128u8, 128u8), (235, 128, 128), (81, 90, 240), (41, 240, 110)];
    for (i, &(y, cb, cr)) in cells.iter().enumerate() {
        for d in [0, 1, 16, 17] {
            mb[2 * i + d] = y;
        }
        mb[256 + i] = cb;
        mb[320 + i] = cr;
    }
    let mut px = [0u32; 256];
    csc::to_rgb32(&mb, th, &mut px);
    let rgb = |p: u32| (p & 0xFF, (p >> 8) & 0xFF, (p >> 16) & 0xFF, p >> 24);
    assert_eq!(rgb(px[0]), (0, 0, 0, 0x80));
    assert_eq!(rgb(px[17]), (0, 0, 0, 0x80));
    assert_eq!(rgb(px[2]), (255, 255, 255, 0x80));
    let (r, g, b, _) = rgb(px[4]);
    assert!(r >= 250 && g <= 3 && b <= 3, "red {r} {g} {b}");
    let (r, g, b, _) = rgb(px[6]);
    assert!(r <= 3 && g <= 3 && b >= 250, "blue {r} {g} {b}");
    // Threshold alpha.
    let th = Thresholds { th0: 1, th1: 0x80 };
    csc::to_rgb32(&mb, th, &mut px);
    assert_eq!(px[0] >> 24, 0, "black below TH0");
    assert_eq!(px[4] >> 24, 0x80, "red not below TH1");
    let th = Thresholds { th0: 0, th1: 0x100 };
    csc::to_rgb32(&mb, th, &mut px);
    assert_eq!(px[2] >> 24, 0x40, "white below TH1 = 256");
    // RGB16: exact without dithering; dither adds the matrix before truncation.
    assert_eq!(csc::rgb16(0x00FF_8008, 0, 0, false, Thresholds::default()), 1 | 16 << 5 | 31 << 10 | 1 << 15);
    assert_eq!(csc::rgb16(0x0000_0004, 0, 0, true, Thresholds::default()) & 31, 0, "4 - 4 = 0");
    assert_eq!(csc::rgb16(0x0000_0006, 2, 0, true, Thresholds::default()) & 31, 0, "6 - 3 = 3 -> 0");
    assert_eq!(csc::rgb16(0x0000_0006, 2, 1, true, Thresholds::default()) & 31, 1, "6 + 3 = 9 -> 1");
    assert_eq!(csc::rgb16(0, 0, 0, false, Thresholds { th0: 1, th1: 0 }) >> 15, 0);
}

// ---- whole commands through the interface ---------------------------------------------------

#[test]
fn fdec_vdec_bclr_through_fifo() {
    let mut b = bus();
    let mut w = Bw::default();
    w.put(0xAB, 8);
    w.put(0x1234_5678, 32);
    w.code("0000011"); // motion code 7
    w.bit(1); // negative
    w.code("01"); // MB type intra+quant (I)
    w.put(0xFFFF_FFFF, 32);
    let data = w.finish();
    for q in data.chunks(16) {
        b.write128(IPU_IN_FIFO, u128::from_le_bytes(q.try_into().unwrap()));
    }
    assert_eq!(b.read32(IPU_BP), 1 << 16, "one quadword, held as FP");
    assert_eq!(b.read32(IPU_TOP), 0xAB12_3456);
    b.write32(IPU_CMD, 0x4000_0008); // FDEC, skip 8
    assert!(busy(&mut b));
    wait_idle(&mut b);
    assert_eq!(b.read32(IPU_CMD), 0x1234_5678);
    assert!(b.intc.stat & 1 << crate::intc::INT_IPU != 0, "IPU interrupt");
    b.write32(IPU_CMD, 0x3800_0020); // VDEC motion code, skip the 32 bits
    wait_idle(&mut b);
    assert_eq!(b.read32(IPU_CMD), 0xFFF9 | 8 << 16, "-7, 8 bits");
    b.write32(IPU_CTRL, 1 << 24); // PCT = I
    b.write32(IPU_CMD, 0x3400_0000); // VDEC macroblock type
    wait_idle(&mut b);
    assert_eq!(b.read32(IPU_CMD), 0x11 | 2 << 16);
    assert_eq!(b.read32(IPU_TOP), 0xFFFF_FFFF);
    assert_eq!(b.read32(IPU_BP) & 0x7F, (8 + 32 + 8 + 2) % 128);
    b.write32(IPU_CMD, 0x0000_0005); // BCLR, BP 5
    wait_idle(&mut b);
    assert_eq!(b.read32(IPU_BP), 5);
    assert_eq!(b.read64(IPU_TOP) >> 63, 1, "TOP busy: no data");
    let mut q = [0u8; 16];
    q[0] = 0xFF;
    b.write128(IPU_IN_FIFO, u128::from_le_bytes(q));
    assert_eq!(b.read32(IPU_TOP), 0xE000_0000);
}

/// Build a two-macroblock I slice and the expected decoded macroblocks.
fn build_slice(mbs: usize, field_mb1: bool) -> (Vec<u8>, Vec<Mb>) {
    let p = Params { idp: 0, alt_scan: false, ivf: true, qst: false, mpeg1: false, pct: 1, iq: [DEFAULT_INTRA, [16; 64]] };
    let mut w = Bw::default();
    let mut dc = [128i32; 3];
    let mut out = Vec::new();
    let mut qsc = 6u32;
    for m in 0..mbs {
        w.code("1"); // macroblock_address_increment 1
        let quant = m == 1;
        w.code(if quant { "01" } else { "1" });
        let field = m == 1 && field_mb1;
        w.bit(field as u32); // dct_type (DTD set)
        if quant {
            qsc = 3;
            w.put(qsc, 5);
        }
        let mut mb = Mb::new();
        for k in 0..6 {
            let cc = if k < 4 { 0 } else { k - 3 };
            let dcd = [(m as i32 * 7 + k as i32 * 5) % 23 - 11, 9, -4][cc.min(2)];
            let ac: Vec<(u32, i32)> = vec![(k as u32, 2 + m as i32), (0, -1), (3, 9 - k as i32 * 3), (1, 1)];
            let ac: Vec<(u32, i32)> = ac.into_iter().filter(|e| e.1 != 0).collect();
            put_intra_block(&mut w, cc != 0, dcd, &ac, p.ivf);
            dc[cc] += dcd;
            let mut f = expect_intra(dc[cc], 0, &ac, &DEFAULT_INTRA, 2 * qsc as i32, &ZIGZAG);
            idct::idct(&mut f);
            mb.put(k, field, &f);
        }
        out.push(mb);
    }
    w.start_code(0x02);
    (w.finish(), out)
}

#[test]
fn bdec_intra_macroblock_via_dma() {
    let (data, mbs) = build_slice(1, false);
    // Re-encode the same macroblock for BDEC: strip MBAI / type / dct_type (3 bits).
    let mut b = bus();
    put_ram(&mut b, 0x10000, &data);
    b.write32(IPU_CTRL, 1 << 21 | 1 << 24); // IVF, PCT = I, IDP = 0
    b.write32(IPU_CMD, 0); // BCLR
    wait_idle(&mut b);
    start_to_ipu(&mut b, 0x10000, data.len() as u32 / 16);
    start_from_ipu(&mut b, 0x20000, 48);
    // BDEC: FB = 3, QSC = 6, DCR, MBI.
    b.write32(IPU_CMD, 0x2000_0000 | 1 << 27 | 1 << 26 | 6 << 16 | 3);
    wait_idle(&mut b);
    run_events(&mut b, 100);
    assert_eq!(b.read32(D3) & 0x100, 0, "fromIPU done");
    assert_eq!(b.read32(D3 + 0x20), 0);
    let got: Vec<i16> = (0..384).map(|i| i16::from_le_bytes([b.ram[0x20000 + 2 * i], b.ram[0x20001 + 2 * i]])).collect();
    let want: Vec<i16> = mbs[0].y.iter().chain(mbs[0].cb.iter()).chain(mbs[0].cr.iter()).copied().collect();
    assert_eq!(got, want);
    assert_eq!(b.read32(IPU_CTRL) & CTRL_SCD, CTRL_SCD, "start code follows");
    assert_eq!(b.read32(IPU_CTRL) & CTRL_ECD, 0);
    assert_eq!(b.read32(IPU_TOP) >> 9, 0, "stopped before the start code");
}

#[test]
fn idec_slice_rgb32_with_starved_input() {
    let (data, mbs) = build_slice(3, true);
    let mut b = bus();
    put_ram(&mut b, 0x10000, &data);
    b.write32(IPU_CTRL, 1 << 21 | 1 << 24);
    b.write32(IPU_CMD, 0);
    wait_idle(&mut b);
    start_from_ipu(&mut b, 0x40000, 3 * 64);
    // IDEC: QSC 6, DTD, RGB32 output.
    b.write32(IPU_CMD, 0x1000_0000 | 1 << 24 | 6 << 16);
    // Feed the stream in two DMA transfers; the command waits for the second one.
    let half = (data.len() / 16) as u32 / 2;
    start_to_ipu(&mut b, 0x10000, half);
    run_events(&mut b, 200_000);
    assert!(busy(&mut b), "waiting for input");
    assert_eq!(b.read32(D4) & 0x100, 0, "first toIPU transfer complete");
    start_to_ipu(&mut b, 0x10000 + half * 16, data.len() as u32 / 16 - half);
    wait_idle(&mut b);
    run_events(&mut b, 100);
    assert_eq!(b.read32(D3 + 0x20), 0, "all output written");
    for (m, mb) in mbs.iter().enumerate() {
        let mut want = [0u32; 256];
        csc::to_rgb32(&mb.raw8(), Thresholds::default(), &mut want);
        for i in 0..256 {
            let a = 0x40000 + m * 1024 + 4 * i;
            let got = u32::from_le_bytes(b.ram[a..a + 4].try_into().unwrap());
            assert_eq!(got, want[i], "macroblock {m} pixel {i}");
        }
    }
    assert_eq!(b.read32(IPU_CTRL) & (CTRL_SCD | CTRL_ECD), CTRL_SCD);
    assert_eq!(b.ipu.stats.macroblocks, 3);
}

#[test]
fn csc_and_pack_commands() {
    let mut b = bus();
    let mut raw = [0u8; 384];
    for (i, v) in raw.iter_mut().enumerate() {
        *v = (i * 7 % 220 + 16) as u8;
    }
    put_ram(&mut b, 0x10000, &raw);
    put_ram(&mut b, 0x10000 + 384, &raw);
    b.write32(IPU_CMD, 0);
    wait_idle(&mut b);
    start_to_ipu(&mut b, 0x10000, 48);
    start_from_ipu(&mut b, 0x30000, 2 * 32);
    b.write32(IPU_CMD, 0x7000_0000 | 1 << 27 | 1 << 26 | 2); // CSC RGB16 dithered, 2 MBs
    wait_idle(&mut b);
    let mut px = [0u32; 256];
    csc::to_rgb32(&raw, Thresholds::default(), &mut px);
    let mut want = [0u16; 256];
    csc::pack16(&px, true, Thresholds::default(), &mut want);
    for m in 0..2 {
        for i in 0..256 {
            let a = 0x30000 + m * 512 + 2 * i;
            assert_eq!(u16::from_le_bytes([b.ram[a], b.ram[a + 1]]), want[i]);
        }
    }
    // PACK the RGB32 pixels to RGB16 without dithering.
    let mut rgb = Vec::new();
    for p in px {
        rgb.extend_from_slice(&p.to_le_bytes());
    }
    put_ram(&mut b, 0x50000, &rgb);
    run_events(&mut b, 100);
    start_to_ipu(&mut b, 0x50000, 64);
    start_from_ipu(&mut b, 0x60000, 32);
    b.write32(IPU_CMD, 0x8000_0000 | 1 << 27 | 1);
    wait_idle(&mut b);
    csc::pack16(&px, false, Thresholds::default(), &mut want);
    for i in 0..256 {
        let a = 0x60000 + 2 * i;
        assert_eq!(u16::from_le_bytes([b.ram[a], b.ram[a + 1]]), want[i]);
    }
}

#[test]
fn bp_rewind_matches_hardware_accounting() {
    // After a command, D4_MADR - 16 * (IFC + FP) and BP give the exact stream position.
    let mut w = Bw::default();
    for i in 0..400u32 {
        w.put(i, 9);
    }
    let data = w.finish();
    let mut b = bus();
    put_ram(&mut b, 0x10000, &data);
    b.write32(IPU_CMD, 0);
    wait_idle(&mut b);
    start_to_ipu(&mut b, 0x10000, data.len() as u32 / 16);
    let mut pos = 0u32;
    for skip in [7u32, 33, 63, 1, 50, 60, 63, 63, 20] {
        b.write32(IPU_CMD, 0x4000_0000 | skip);
        wait_idle(&mut b);
        pos += skip;
        let bp = b.read32(IPU_BP);
        let n = (bp >> 8 & 0xF) + (bp >> 16 & 3);
        let madr = b.read32(D4 + 0x10);
        assert_eq!((madr - 0x10000 - 16 * n) * 8 + (bp & 0x7F), pos, "skip {skip}");
        let r = Reader::new(&data, pos as usize);
        assert_eq!(b.read32(IPU_CMD), r.peek());
    }
}


/// A toIPU chain resumed with QWC > 0 follows the tag ID held in CHCR[31:16]: refe ends the
/// transfer when QWC reaches 0, ref goes on to the tag at TADR (libmpeg's ring buffer relies
/// on this to keep the IPU out of blocks that are not filled yet).
#[test]
fn to_ipu_chain_resume_uses_chcr_tag() {
    for (id, expect_qw) in [(0u32, 2u32), (3, 4)] {
        let mut b = bus();
        put_ram(&mut b, 0x10000, &[0x11; 32]);
        // ref tag: 2 qwords at 0x30000
        let tag: u64 = 0x3000_0002 | (0x30000u64 << 32);
        put_ram(&mut b, 0x20000, &tag.to_le_bytes());
        put_ram(&mut b, 0x30000, &[0x22; 32]);
        b.write32(D4 + 0x10, 0x10000);
        b.write32(D4 + 0x20, 2);
        b.write32(D4 + 0x30, 0x20000);
        b.write32(D4, id << 28 | 0x105); // STR, chain, from memory, tag ID in CHCR
        run_events(&mut b, 100_000);
        let bp = b.read32(IPU_BP);
        let held = (bp >> 8 & 0xF) + (bp >> 16 & 3);
        assert_eq!(held, expect_qw, "tag id {id}");
        assert_eq!(b.read32(D4) & 0x100, 0, "channel ended (id {id})");
    }
}
