//! 8x8 inverse DCT (ISO/IEC 13818-2 Annex A), separable, in f32.
//!
//! f(x,y) = 1/4 sum_u sum_v C(u) C(v) F(u,v) cos((2x+1)u pi/16) cos((2y+1)v pi/16),
//! C(0) = 1/sqrt 2, C(k) = 1 otherwise. The 1-D basis is scaled by sqrt 8 so that the DC
//! basis is exactly 1 and the 2-D result is divided by 8 (exact), which makes a DC-only block
//! give exactly F(0,0) / 8. Results are rounded to nearest (halves up, `floor(x + 0.5)`)
//! and saturated to -256..255. Only IEEE single-precision adds and multiplies in a fixed
//! order are used, so native and WebAssembly builds give identical results. Accuracy meets
//! IEEE 1180-1990 (see the tests).

use std::sync::OnceLock;

/// k[x][u] = sqrt(8) * C(u)/2 * cos((2x+1) u pi / 16), split in even (u = 0,2,4,6) and odd
/// (u = 1,3,5,7) halves for x = 0..3 (x = 4..7 follow by symmetry).
struct Basis {
    even: [[f32; 4]; 4],
    odd: [[f32; 4]; 4],
}

fn basis() -> &'static Basis {
    static B: OnceLock<Basis> = OnceLock::new();
    B.get_or_init(|| {
        let mut b = Basis { even: [[0.0; 4]; 4], odd: [[0.0; 4]; 4] };
        for x in 0..4 {
            for k in 0..4 {
                let k_of = |u: usize| -> f32 {
                    let c = if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                    let v = 8f64.sqrt() * c / 2.0 * (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos();
                    v as f32
                };
                b.even[x][k] = k_of(2 * k);
                b.odd[x][k] = k_of(2 * k + 1);
            }
        }
        b.even.iter_mut().for_each(|r| r[0] = 1.0);
        b
    })
}

#[inline(always)]
fn idct_1d(b: &Basis, i: [f32; 8], o: &mut [f32; 8]) {
    for x in 0..4 {
        let e = b.even[x];
        let d = b.odd[x];
        let ev = i[0] * e[0] + i[2] * e[1] + i[4] * e[2] + i[6] * e[3];
        let od = i[1] * d[0] + i[3] * d[1] + i[5] * d[2] + i[7] * d[3];
        o[x] = ev + od;
        o[7 - x] = ev - od;
    }
}

/// Inverse transform of `blk` (raster order, coefficients in -2048..2047) in place.
pub fn idct(blk: &mut [i32; 64]) {
    // DC-only blocks are common: same result as the full transform.
    if blk[1..].iter().all(|&c| c == 0) {
        let v = ((blk[0] + 4) >> 3).clamp(-256, 255);
        blk.fill(v);
        return;
    }
    let b = basis();
    let mut tmp = [[0f32; 8]; 8];
    // Rows (index v = horizontal frequency within a row of F(u = row, v)).
    for r in 0..8 {
        let row = &blk[r * 8..r * 8 + 8];
        if row.iter().all(|&c| c == 0) {
            continue;
        }
        let mut inp = [0f32; 8];
        for k in 0..8 {
            inp[k] = row[k] as f32;
        }
        idct_1d(b, inp, &mut tmp[r]);
    }
    // Columns.
    for c in 0..8 {
        let mut inp = [0f32; 8];
        for r in 0..8 {
            inp[r] = tmp[r][c];
        }
        let mut out = [0f32; 8];
        idct_1d(b, inp, &mut out);
        for r in 0..8 {
            let v = (out[r] * 0.125 + 0.5).floor() as i32;
            blk[r * 8 + c] = v.clamp(-256, 255);
        }
    }
}
