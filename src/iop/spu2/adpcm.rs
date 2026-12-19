//! SPU ADPCM ("VAG") blocks: 16 bytes = header (shift / filter), flags, 28 four-bit samples.
//!
//! Byte 0: bits 0-3 shift, bits 4-6 prediction filter. Byte 1: bit 0 loop end, bit 1 loop
//! repeat (with end: jump to the loop address; without: stop), bit 2 loop start (sets the
//! voice's loop address to this block). Bytes 2..15: samples, low nibble first.

/// Prediction filter coefficients (/64) for the two previous output samples.
pub const FILTERS: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];

pub const FLAG_END: u8 = 1;
pub const FLAG_REPEAT: u8 = 2;
pub const FLAG_START: u8 = 4;

/// Bytes per block and samples per block.
pub const BLOCK_BYTES: usize = 16;
pub const BLOCK_SAMPLES: usize = 28;

/// Decode one block. `hist` holds the last two decoded samples ([newest, older]) and is
/// carried across blocks. Returns the flag byte.
pub fn decode(block: &[u8], hist: &mut [i32; 2], out: &mut [i16; BLOCK_SAMPLES]) -> u8 {
    let shift = (block[0] & 0x0F) as u32;
    // Shift values 13..15 behave like 9 on the hardware.
    let shift = if shift > 12 { 9 } else { shift };
    let (f0, f1) = FILTERS[((block[0] >> 4) & 7).min(4) as usize];
    for (i, o) in out.iter_mut().enumerate() {
        let byte = block[2 + i / 2];
        let nib = if i & 1 == 0 { byte & 0x0F } else { byte >> 4 };
        let s = ((((nib as u16) << 12) as i16) >> shift) as i32;
        let v = (s + ((hist[0] * f0 + hist[1] * f1 + 32) >> 6)).clamp(-0x8000, 0x7FFF);
        hist[1] = hist[0];
        hist[0] = v;
        *o = v as i16;
    }
    block[1]
}

/// Encode 28 samples into one block with a fixed filter / shift (test content generator; a
/// simple greedy encoder that tracks the decoder's own history so it never drifts).
pub fn encode(samples: &[i16; BLOCK_SAMPLES], filter: usize, shift: u32, flags: u8, hist: &mut [i32; 2]) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0] = (shift as u8 & 0x0F) | ((filter as u8 & 7) << 4);
    b[1] = flags;
    let (f0, f1) = FILTERS[filter.min(4)];
    for (i, &x) in samples.iter().enumerate() {
        let pred = (hist[0] * f0 + hist[1] * f1 + 32) >> 6;
        // Best nibble for the residual, then decode exactly like `decode`.
        let mut best = (i32::MAX, 0u8, 0i32);
        for n in 0..16u8 {
            let s = ((((n as u16) << 12) as i16) >> shift) as i32;
            let v = (s + pred).clamp(-0x8000, 0x7FFF);
            let e = (v - x as i32).abs();
            if e < best.0 {
                best = (e, n, v);
            }
        }
        b[2 + i / 2] |= if i & 1 == 0 { best.1 } else { best.1 << 4 };
        hist[1] = hist[0];
        hist[0] = best.2;
    }
    b
}
