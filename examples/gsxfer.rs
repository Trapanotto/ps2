//! Synthetic host->local image transfer benchmark (no game data needed):
//! `cargo run --release --example gsxfer [-- --gpu] [--reps N]`.
//! Uploads rectangles through GIF path 3 (A+D set-up packet, IMAGE tag, data) in every pixel
//! format and prints ns per transferred pixel plus a hash of the final VRAM, which must not
//! change between implementations.

use ps2_core::gs::Gs;
use std::time::Instant;

fn qw(v: &mut Vec<u8>, lo: u64, hi: u64) {
    v.extend_from_slice(&lo.to_le_bytes());
    v.extend_from_slice(&hi.to_le_bytes());
}

/// One transfer: set-up packet + IMAGE data of `w`x`h` pixels at `bpp` bits.
fn transfer(psm: u64, bpp: u64, bp: u64, bw: u64, sx: u64, sy: u64, w: u64, h: u64, seed: &mut u64) -> Vec<u8> {
    let mut v = Vec::new();
    qw(&mut v, 4 | 1 << 15 | 1 << 60, 0xE);
    qw(&mut v, bp << 32 | bw << 48 | psm << 56, 0x50);
    qw(&mut v, sx << 32 | sy << 48, 0x51);
    qw(&mut v, w | h << 32, 0x52);
    qw(&mut v, 0, 0x53);
    let qws = (w * h * bpp + 127) / 128;
    qw(&mut v, qws | 1 << 15 | 2 << 58, 0);
    for _ in 0..qws {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let a = *seed;
        qw(&mut v, a, a.rotate_left(29) ^ 0x9E37_79B9_7F4A_7C15);
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gpu = args.iter().any(|a| a == "--gpu");
    let reps: usize = args.iter().position(|a| a == "--reps").and_then(|i| args[i + 1].parse().ok()).unwrap_or(5);
    let formats: [(&str, u64, u64); 13] = [
        ("PSMCT32", 0x00, 32),
        ("PSMCT24", 0x01, 24),
        ("PSMCT16", 0x02, 16),
        ("PSMCT16S", 0x0A, 16),
        ("PSMT8", 0x13, 8),
        ("PSMT4", 0x14, 4),
        ("PSMT8H", 0x1B, 8),
        ("PSMT4HL", 0x24, 4),
        ("PSMT4HH", 0x2C, 4),
        ("PSMZ32", 0x30, 32),
        ("PSMZ24", 0x31, 24),
        ("PSMZ16", 0x32, 16),
        ("PSMZ16S", 0x3A, 16),
    ];
    // (label, width, height, sx, sy, count)
    let shapes: [(&str, u64, u64, u64, u64, u64); 3] = [
        ("16x16 tiles", 16, 16, 0, 0, 2000),
        ("256x224 rect", 256, 224, 0, 0, 20),
        ("odd 37x23 @(5,3)", 37, 23, 5, 3, 600),
    ];
    println!("{:<10} {:<18} {:>9} {:>9}", "format", "shape", "ns/px", "Mpx/s");
    let mut all = 0xcbf29ce484222325u64;
    for &(name, psm, bpp) in &formats {
        for &(label, w, h, sx, sy, count) in &shapes {
            let mut seed = 0x1234_5678_9ABC_DEF1u64;
            // Packets cycle over a few buffer positions so that pages differ.
            let pk: Vec<Vec<u8>> = (0..8)
                .map(|i| transfer(psm, bpp, 0x100 + 0x40 * i, 8, sx + (i % 4) * 16, sy + (i / 4) * 16, w, h, &mut seed))
                .collect();
            let mut best = f64::MAX;
            let mut gs = Gs::new();
            for _ in 0..reps {
                gs = Gs::new();
                if gpu {
                    gs.set_gpu(true);
                }
                let t = Instant::now();
                for k in 0..count {
                    gs.gif_transfer(&pk[(k % 8) as usize]);
                    if gpu && k % 64 == 63 {
                        let g = gs.gpu.as_mut().unwrap();
                        g.package();
                        g.consumed();
                    }
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            let px = (w * h * count) as f64;
            println!("{:<10} {:<18} {:>9.3} {:>9.0}", name, label, best * 1e9 / px, px / best / 1e6);
            for x in gs.vram_words() {
                all = (all ^ *x as u64).wrapping_mul(0x100000001b3);
            }
        }
    }
    println!("vram hash {all:016x}");
}
