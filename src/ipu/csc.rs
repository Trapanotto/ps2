//! Colour space conversion (YCbCr 4:2:0 macroblock -> RGB32 / RGB16), threshold alpha,
//! dithering and the PACK conversions (RGB32 -> RGB16 / 4-bit indexed).
//!
//! Conversion: ITU-R BT.601 with studio-swing input (Y 16..235, Cb/Cr 16..240), fixed point
//! with 10 fractional bits; chroma is replicated over each 2x2 luma block (no
//! interpolation). The exact hardware coefficients and rounding are not documented
//! publicly; these are the standard ones (a guess at the bit level).

/// Raw macroblock: Y 16x16, Cb 8x8, Cr 8x8 (8 bits each, RAW8 layout).
pub type Raw8 = [u8; 384];

/// 4x4 dither matrix added before truncation to 5 bits (RGB16). Assumed identical to the GS
/// default dither matrix (guess).
const DITHER: [[i32; 4]; 4] = [[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]];

#[derive(Clone, Copy, Default)]
pub struct Thresholds {
    pub th0: u32,
    pub th1: u32,
}

#[inline]
fn ycc_to_rgb(y: i32, cb: i32, cr: i32) -> (i32, i32, i32) {
    let y = (y - 16) * 1192; // 1.164 * 1024
    let cb = cb - 128;
    let cr = cr - 128;
    let r = (y + 1634 * cr + 512) >> 10; // 1.596
    let g = (y - 401 * cb - 832 * cr + 512) >> 10; // 0.392, 0.813
    let b = (y + 2066 * cb + 512) >> 10; // 2.017
    (r.clamp(0, 255), g.clamp(0, 255), b.clamp(0, 255))
}

/// Alpha of an RGB32 pixel: 0 if all components are below TH0, 0x40 if all are below TH1,
/// else 0x80.
#[inline]
fn alpha32(r: i32, g: i32, b: i32, th: Thresholds) -> u32 {
    let below = |t: u32| (r as u32) < t && (g as u32) < t && (b as u32) < t;
    if below(th.th0) {
        0
    } else if below(th.th1) {
        0x40
    } else {
        0x80
    }
}

/// Convert a RAW8 macroblock to 256 RGB32 pixels (R | G << 8 | B << 16 | A << 24).
pub fn to_rgb32(mb: &Raw8, th: Thresholds, out: &mut [u32; 256]) {
    for y in 0..16 {
        for x in 0..16 {
            let c = (y / 2) * 8 + x / 2;
            let (r, g, b) = ycc_to_rgb(mb[y * 16 + x] as i32, mb[256 + c] as i32, mb[320 + c] as i32);
            out[y * 16 + x] = r as u32 | (g as u32) << 8 | (b as u32) << 16 | alpha32(r, g, b, th) << 24;
        }
    }
}

/// RGB32 pixel -> RGB16 (R 0-4, G 5-9, B 10-14, A 15); alpha bit 0 if all components are
/// below TH0. `dither`: add the dither matrix entry for (x, y) first.
#[inline]
pub fn rgb16(p: u32, x: usize, y: usize, dither: bool, th: Thresholds) -> u16 {
    let (r, g, b) = ((p & 0xFF) as i32, ((p >> 8) & 0xFF) as i32, ((p >> 16) & 0xFF) as i32);
    let d = if dither { DITHER[y & 3][x & 3] } else { 0 };
    let q = |c: i32| ((c + d).clamp(0, 255) >> 3) as u16;
    let a = !((r as u32) < th.th0 && (g as u32) < th.th0 && (b as u32) < th.th0) as u16;
    q(r) | q(g) << 5 | q(b) << 10 | a << 15
}

/// 256 RGB32 pixels -> 256 RGB16 pixels.
pub fn pack16(px: &[u32; 256], dither: bool, th: Thresholds, out: &mut [u16; 256]) {
    for y in 0..16 {
        for x in 0..16 {
            out[y * 16 + x] = rgb16(px[y * 16 + x], x, y, dither, th);
        }
    }
}

/// 256 RGB32 pixels -> 4-bit indices into the VQ colour table (nearest entry by squared
/// distance of the 5-bit components; ties to the lower index). Two pixels per byte, the
/// first in the low nibble. (Distance measure and nibble order are guesses.)
pub fn pack_indx4(px: &[u32; 256], dither: bool, th: Thresholds, clut: &[u16; 16], out: &mut [u8; 128]) {
    let comp = |c: u16| [(c & 31) as i32, ((c >> 5) & 31) as i32, ((c >> 10) & 31) as i32];
    let pal: Vec<[i32; 3]> = clut.iter().map(|&c| comp(c)).collect();
    for i in 0..256 {
        let c = comp(rgb16(px[i], i & 15, i >> 4, dither, th));
        let mut best = (i32::MAX, 0u8);
        for (k, p) in pal.iter().enumerate() {
            let d = (0..3).map(|j| (c[j] - p[j]) * (c[j] - p[j])).sum::<i32>();
            if d < best.0 {
                best = (d, k as u8);
            }
        }
        if i & 1 == 0 {
            out[i / 2] = best.1;
        } else {
            out[i / 2] |= best.1 << 4;
        }
    }
}
