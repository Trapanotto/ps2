//! Micro benchmark of single GS primitive types: `cargo run --release --example gsbench`.
//! Prints ns per pixel for a few full-screen sprite / triangle configurations (fast pipeline
//! and, with `--generic`, the generic per-pixel pipeline).

use ps2_core::gs::Gs;
use std::time::Instant;

fn ad(regs: &[(u8, u64)]) -> Vec<u8> {
    let mut v = Vec::new();
    let tag: u64 = regs.len() as u64 | (1 << 15) | (1 << 60);
    v.extend_from_slice(&tag.to_le_bytes());
    v.extend_from_slice(&0xEu64.to_le_bytes());
    for &(r, d) in regs {
        v.extend_from_slice(&d.to_le_bytes());
        v.extend_from_slice(&(r as u64).to_le_bytes());
    }
    v
}

fn xyz(x: f32, y: f32, z: u32) -> u64 {
    ((x * 16.0) as u64) | (((y * 16.0) as u64) << 16) | ((z as u64) << 32)
}
fn uv(u: f32, v: f32) -> u64 {
    ((u * 16.0) as u64) | (((v * 16.0) as u64) << 16)
}

fn main() {
    let generic = std::env::args().any(|a| a == "--generic");
    let reps = 60;
    let base: Vec<(u8, u64)> = vec![
        (0x4C, 10 << 16),                                      // FRAME_1 fbp 0 CT32
        (0x4E, 0xa0),                                          // ZBUF_1 Z32, zmsk=0
        (0x18, 0),                                             // XYOFFSET
        (0x40, 639 << 16 | (447u64 << 48)),                    // SCISSOR
        (0x47, 0x30000),                                       // TEST: ZTE, ALWAYS
        (0x42, 0x44),                                          // ALPHA
        (0x14, 0x61),                                          // TEX1: linear
        (0x08, 5),                                             // CLAMP clamp
        // CT24 1024x512 at block 0x2600 (disjoint from frame 0.. and Z 0x1400..)
        (0x06, 0x2600 | (10 << 14) | (1 << 20) | (10 << 26) | (9 << 30) | (1 << 34)),
    ];
    let cases: Vec<(&str, u64, (f32, f32), (f32, f32))> = vec![
        ("flat sprite zwr", 6, (0.0, 0.0), (0.0, 0.0)),
        ("flat sprite blend zwr", 6 | 0x40, (0.0, 0.0), (0.0, 0.0)),
        ("tex bilin sprite 1:1 zwr", 6 | 0x10 | 0x100, (0.5, 0.5), (640.5, 448.5)),
        ("tex bilin sprite 2:1 zwr", 6 | 0x10 | 0x100, (0.5, 0.5), (320.5, 224.5)),
        ("tex bilin sprite blend 1:1 zwr", 6 | 0x10 | 0x40 | 0x100, (0.5, 0.5), (640.5, 448.5)),
        ("tex bilin sprite 0.7 zwr", 6 | 0x10 | 0x100, (0.3, 0.3), (448.3, 313.9)),
    ];
    for (name, prim, a, b) in cases {
        let mut gs = Gs::new();
        gs.generic_only = generic;
        gs.gif_transfer(&ad(&base));
        let pk = ad(&[
            (0x00, prim),
            (0x01, 0x8080_8080 | (0x3F80_0000u64 << 32)),
            (0x03, uv(a.0, a.1)),
            (0x05, xyz(0.0, 0.0, 0)),
            (0x03, uv(b.0, b.1)),
            (0x05, xyz(640.0, 448.0, 0)),
        ]);
        let mut best = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            gs.gif_transfer(&pk);
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name:<34} {:>7.2} ns/px", best * 1e9 / (640.0 * 448.0));
    }
    // Perspective triangle pair, textured bilinear, blended, z-tested.
    let mut gs = Gs::new();
    gs.generic_only = generic;
    gs.gif_transfer(&ad(&base));
    gs.gif_transfer(&ad(&[(0x47, 0x50000 | (1 << 16))]));
    let st = |s: f32, t: f32| s.to_bits() as u64 | (t.to_bits() as u64) << 32;
    let q = |q: f32| 0x8080_8080u64 | ((q.to_bits() as u64) << 32);
    let pk = ad(&[
        (0x00, 4 | 0x08 | 0x10 | 0x40),
        (0x02, st(0.0, 0.0)),
        (0x01, q(1.0)),
        (0x05, xyz(0.0, 0.0, 100)),
        (0x02, st(1.0, 0.0)),
        (0x01, q(1.0)),
        (0x05, xyz(640.0, 0.0, 100)),
        (0x02, st(0.0, 0.5)),
        (0x01, q(0.5)),
        (0x05, xyz(0.0, 448.0, 200)),
        (0x02, st(0.5, 0.5)),
        (0x01, q(0.5)),
        (0x05, xyz(640.0, 448.0, 200)),
    ]);
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        gs.gif_transfer(&pk);
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:<34} {:>7.2} ns/px", "tex bilin persp tri blend ztest", best * 1e9 / (640.0 * 448.0));

    // BIOS intro-like: strips of 2D quads (~55x29 px) with STQ (constant Q), a 64x64 CT16
    // texture (decoded-texture cache), Gouraud with constant colour, additive FIX blend, Z test
    // GEQUAL without Z write.
    let mut gs = Gs::new();
    gs.generic_only = generic;
    gs.gif_transfer(&ad(&base));
    gs.gif_transfer(&ad(&[
        (0x4E, 0xa0 | (1 << 32)),
        (0x47, 0x50000),
        (0x42, 0x68 | (0x14 << 32)),
        (0x08, 0),
        (0x06, 0x3000 | (1 << 14) | (2 << 20) | (6 << 26) | (6 << 30) | (1 << 34)),
    ]));
    let mut regs = vec![(0x00, 4 | 0x08 | 0x10 | 0x40)];
    let q = 0.0089f32;
    for row in 0..14 {
        for col in 0..12 {
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let x = (col as f32 + dx) * 54.6;
                let y = (row as f32 + dy) * 28.7;
                regs.push((0x02, st((col as f32 + dx) * 0.0044, (row as f32 + dy) * 0.0044)));
                regs.push((0x01, 0x8000_0000 | ((q.to_bits() as u64) << 32)));
                regs.push((if dx == 0.0 && dy == 0.0 { 0x05 } else { 0x05 }, xyz(x, y, 100)));
            }
            // restart the strip for the next quad
            regs.push((0x00, 4 | 0x08 | 0x10 | 0x40));
        }
    }
    let pk = ad(&regs);
    let px = 640.0 * 448.0 * (12.0 * 54.6 / 640.0f64).min(1.0) * (14.0 * 28.7 / 448.0f64).min(1.0);
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        gs.gif_transfer(&pk);
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:<34} {:>7.2} ns/px", "intro-like tri strips", best * 1e9 / px);
}
