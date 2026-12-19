//! 4-tap Gaussian interpolation (256 phases).
//!
//! The SPU interpolates between ADPCM samples with a fixed bell-shaped 4-tap kernel. The
//! table here is computed (not copied): a Gaussian `exp(-C d^2)` sampled at
//! `d = (511.5 - j) / 256` for `j` in 0..512, scaled so that the four taps of a phase sum to
//! about 0x7F80 (unity gain in 1.15). `C` is chosen so that at phase 0 the centre tap is
//! ~0.70 and its neighbours ~0.15, the shape of the hardware kernel. Taps for phase `i`
//! (oldest sample first): `g[0xFF - i]`, `g[0x1FF - i]`, `g[0x100 + i]`, `g[i]`.
//!
//! `exp` is evaluated with basic IEEE operations only, so the table (and thus the audio) is
//! bit-identical on every target.

use std::sync::OnceLock;

const C: f64 = 1.547;

/// exp(x) for x <= 0 from +, *, / only (deterministic across platforms).
fn exp_det(x: f64) -> f64 {
    // e^x = (e^(x/64))^64; Taylor series on the small argument.
    let y = x / 64.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..16 {
        term = term * y / k as f64;
        sum += term;
    }
    for _ in 0..6 {
        sum *= sum;
    }
    sum
}

fn build() -> [i32; 512] {
    let mut raw = [0f64; 512];
    for (j, r) in raw.iter_mut().enumerate() {
        let d = (511.5 - j as f64) / 256.0;
        *r = exp_det(-C * d * d);
    }
    // Mean of the per-phase tap sums -> scale to 0x7F80.
    let mut mean = 0.0;
    for i in 0..256 {
        mean += raw[0xFF - i] + raw[0x1FF - i] + raw[0x100 + i] + raw[i];
    }
    mean /= 256.0;
    let k = 32640.0 / mean;
    let mut t = [0i32; 512];
    for j in 0..512 {
        // Round half up (values are positive).
        t[j] = (raw[j] * k + 0.5) as i32;
    }
    t
}

pub fn table() -> &'static [i32; 512] {
    static T: OnceLock<[i32; 512]> = OnceLock::new();
    T.get_or_init(build)
}

/// Interpolate at `phase` (0..=255) between `s[1]` and `s[2]` (s[0] oldest, s[3] newest).
#[inline]
pub fn interpolate(g: &[i32; 512], s: &[i32; 4], phase: usize) -> i32 {
    let i = phase & 0xFF;
    let acc = g[0xFF - i] * s[0] + g[0x1FF - i] * s[1] + g[0x100 + i] * s[2] + g[i] * s[3];
    (acc >> 15).clamp(-0x8000, 0x7FFF)
}
