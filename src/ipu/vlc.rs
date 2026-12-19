//! MPEG-1/2 variable-length code tables (ISO/IEC 13818-2 Annex B) as used by the IPU, and
//! lookup tables built from them.
//!
//! The tables are written as bit strings exactly as printed in the standard; lookup tables
//! are generated once at first use. Sign bits ('s') are not part of the strings: decoders
//! read them separately.

use std::sync::OnceLock;

/// Table B.1, macroblock_address_increment. Escape and stuffing get the out-of-range values
/// `MBAI_ESCAPE` / `MBAI_STUFFING`: VDEC reports stuffing as 34 and escape (+33) as 35.
pub const MBAI_ESCAPE: i32 = 35;
pub const MBAI_STUFFING: i32 = 34;
pub const B1_MBAI: &[(&str, i32)] = &[
    ("1", 1),
    ("011", 2),
    ("010", 3),
    ("0011", 4),
    ("0010", 5),
    ("00011", 6),
    ("00010", 7),
    ("0000111", 8),
    ("0000110", 9),
    ("00001011", 10),
    ("00001010", 11),
    ("00001001", 12),
    ("00001000", 13),
    ("00000111", 14),
    ("00000110", 15),
    ("0000010111", 16),
    ("0000010110", 17),
    ("0000010101", 18),
    ("0000010100", 19),
    ("0000010011", 20),
    ("0000010010", 21),
    ("00000100011", 22),
    ("00000100010", 23),
    ("00000100001", 24),
    ("00000100000", 25),
    ("00000011111", 26),
    ("00000011110", 27),
    ("00000011101", 28),
    ("00000011100", 29),
    ("00000011011", 30),
    ("00000011010", 31),
    ("00000011001", 32),
    ("00000011000", 33),
    ("00000001000", MBAI_ESCAPE),
    ("00000001111", MBAI_STUFFING),
];

/// macroblock_type flag bits (the value the IPU reports): quant, motion_forward,
/// motion_backward, pattern, intra.
pub const MB_QUANT: i32 = 0x10;
pub const MB_FWD: i32 = 0x08;
pub const MB_BWD: i32 = 0x04;
pub const MB_PATTERN: i32 = 0x02;
pub const MB_INTRA: i32 = 0x01;

/// Table B.2, macroblock_type in I pictures.
pub const B2_MBTYPE_I: &[(&str, i32)] = &[("1", MB_INTRA), ("01", MB_QUANT | MB_INTRA)];
/// Table B.3, macroblock_type in P pictures.
pub const B3_MBTYPE_P: &[(&str, i32)] = &[
    ("1", MB_FWD | MB_PATTERN),
    ("01", MB_PATTERN),
    ("001", MB_FWD),
    ("00011", MB_INTRA),
    ("00010", MB_QUANT | MB_FWD | MB_PATTERN),
    ("00001", MB_QUANT | MB_PATTERN),
    ("000001", MB_QUANT | MB_INTRA),
];
/// Table B.4, macroblock_type in B pictures.
pub const B4_MBTYPE_B: &[(&str, i32)] = &[
    ("10", MB_FWD | MB_BWD),
    ("11", MB_FWD | MB_BWD | MB_PATTERN),
    ("010", MB_BWD),
    ("011", MB_BWD | MB_PATTERN),
    ("0010", MB_FWD),
    ("0011", MB_FWD | MB_PATTERN),
    ("00011", MB_INTRA),
    ("00010", MB_QUANT | MB_FWD | MB_BWD | MB_PATTERN),
    ("000011", MB_QUANT | MB_FWD | MB_PATTERN),
    ("000010", MB_QUANT | MB_BWD | MB_PATTERN),
    ("000001", MB_QUANT | MB_INTRA),
];
/// MPEG-1 D pictures (DC intra-coded only).
pub const MBTYPE_D: &[(&str, i32)] = &[("1", MB_INTRA)];

/// Table B.9, coded_block_pattern (4:2:0; "000000001" = 0 is MPEG-2 only).
pub const B9_CBP: &[(&str, i32)] = &[
    ("111", 60),
    ("1101", 4),
    ("1100", 8),
    ("1011", 16),
    ("1010", 32),
    ("10011", 12),
    ("10010", 48),
    ("10001", 20),
    ("10000", 40),
    ("01111", 28),
    ("01110", 44),
    ("01101", 52),
    ("01100", 56),
    ("01011", 1),
    ("01010", 61),
    ("01001", 2),
    ("01000", 62),
    ("001111", 24),
    ("001110", 36),
    ("001101", 3),
    ("001100", 63),
    ("0010111", 5),
    ("0010110", 9),
    ("0010101", 17),
    ("0010100", 33),
    ("0010011", 6),
    ("0010010", 10),
    ("0010001", 18),
    ("0010000", 34),
    ("00011111", 7),
    ("00011110", 11),
    ("00011101", 19),
    ("00011100", 35),
    ("00011011", 13),
    ("00011010", 49),
    ("00011001", 21),
    ("00011000", 41),
    ("00010111", 14),
    ("00010110", 50),
    ("00010101", 22),
    ("00010100", 42),
    ("00010011", 15),
    ("00010010", 51),
    ("00010001", 23),
    ("00010000", 43),
    ("00001111", 25),
    ("00001110", 37),
    ("00001101", 26),
    ("00001100", 38),
    ("00001011", 29),
    ("00001010", 45),
    ("00001001", 53),
    ("00001000", 57),
    ("00000111", 30),
    ("00000110", 46),
    ("00000101", 54),
    ("00000100", 58),
    ("000000111", 31),
    ("000000110", 47),
    ("000000101", 55),
    ("000000100", 59),
    ("000000011", 27),
    ("000000010", 39),
    ("000000001", 0),
];

/// Table B.10, motion_code magnitude (a sign bit follows every non-zero code).
pub const B10_MOTION: &[(&str, i32)] = &[
    ("1", 0),
    ("01", 1),
    ("001", 2),
    ("0001", 3),
    ("000011", 4),
    ("0000101", 5),
    ("0000100", 6),
    ("0000011", 7),
    ("000001011", 8),
    ("000001010", 9),
    ("000001001", 10),
    ("0000010001", 11),
    ("0000010000", 12),
    ("0000001111", 13),
    ("0000001110", 14),
    ("0000001101", 15),
    ("0000001100", 16),
];

/// Table B.11, dmvector.
pub const B11_DMV: &[(&str, i32)] = &[("0", 0), ("10", 1), ("11", -1)];

/// Table B.12, dct_dc_size_luminance.
pub const B12_DC_LUMA: &[(&str, i32)] = &[
    ("100", 0),
    ("00", 1),
    ("01", 2),
    ("101", 3),
    ("110", 4),
    ("1110", 5),
    ("11110", 6),
    ("111110", 7),
    ("1111110", 8),
    ("11111110", 9),
    ("111111110", 10),
    ("111111111", 11),
];

/// Table B.13, dct_dc_size_chrominance.
pub const B13_DC_CHROMA: &[(&str, i32)] = &[
    ("00", 0),
    ("01", 1),
    ("10", 2),
    ("110", 3),
    ("1110", 4),
    ("11110", 5),
    ("111110", 6),
    ("1111110", 7),
    ("11111110", 8),
    ("111111110", 9),
    ("1111111110", 10),
    ("1111111111", 11),
];

/// Run/level codes shared by tables B.14 and B.15 (codes of 13 bits and more, plus the
/// 12-bit codes for runs 3..21 that both tables have).
const DCT_COMMON_LONG: &[(&str, u8, u8)] = &[
    ("000000011100", 3, 3),
    ("000000010010", 4, 3),
    ("000000011110", 6, 2),
    ("000000010101", 7, 2),
    ("000000010001", 8, 2),
    ("000000011111", 17, 1),
    ("000000011010", 18, 1),
    ("000000011001", 19, 1),
    ("000000010111", 20, 1),
    ("000000010110", 21, 1),
    ("0000000010110", 1, 6),
    ("0000000010101", 1, 7),
    ("0000000010100", 2, 5),
    ("0000000010011", 3, 4),
    ("0000000010010", 5, 3),
    ("0000000010001", 9, 2),
    ("0000000010000", 10, 2),
    ("0000000011111", 22, 1),
    ("0000000011110", 23, 1),
    ("0000000011101", 24, 1),
    ("0000000011100", 25, 1),
    ("0000000011011", 26, 1),
    ("00000000011111", 0, 16),
    ("00000000011110", 0, 17),
    ("00000000011101", 0, 18),
    ("00000000011100", 0, 19),
    ("00000000011011", 0, 20),
    ("00000000011010", 0, 21),
    ("00000000011001", 0, 22),
    ("00000000011000", 0, 23),
    ("00000000010111", 0, 24),
    ("00000000010110", 0, 25),
    ("00000000010101", 0, 26),
    ("00000000010100", 0, 27),
    ("00000000010011", 0, 28),
    ("00000000010010", 0, 29),
    ("00000000010001", 0, 30),
    ("00000000010000", 0, 31),
    ("000000000011000", 0, 32),
    ("000000000010111", 0, 33),
    ("000000000010110", 0, 34),
    ("000000000010101", 0, 35),
    ("000000000010100", 0, 36),
    ("000000000010011", 0, 37),
    ("000000000010010", 0, 38),
    ("000000000010001", 0, 39),
    ("000000000010000", 0, 40),
    ("000000000011111", 1, 8),
    ("000000000011110", 1, 9),
    ("000000000011101", 1, 10),
    ("000000000011100", 1, 11),
    ("000000000011011", 1, 12),
    ("000000000011010", 1, 13),
    ("000000000011001", 1, 14),
    ("0000000000010011", 1, 15),
    ("0000000000010010", 1, 16),
    ("0000000000010001", 1, 17),
    ("0000000000010000", 1, 18),
    ("0000000000010100", 6, 3),
    ("0000000000011010", 11, 2),
    ("0000000000011001", 12, 2),
    ("0000000000011000", 13, 2),
    ("0000000000010111", 14, 2),
    ("0000000000010110", 15, 2),
    ("0000000000010101", 16, 2),
    ("0000000000011111", 27, 1),
    ("0000000000011110", 28, 1),
    ("0000000000011101", 29, 1),
    ("0000000000011100", 30, 1),
    ("0000000000011011", 31, 1),
];

/// Table B.14 (DCT coefficients table zero), codes that differ from or are not in B.15.
/// "11" is (0,1) for any coefficient but the first of a non-intra block (there "1s").
const B14_SHORT: &[(&str, u8, u8)] = &[
    ("11", 0, 1),
    ("011", 1, 1),
    ("0100", 0, 2),
    ("0101", 2, 1),
    ("00101", 0, 3),
    ("00111", 3, 1),
    ("00110", 4, 1),
    ("000110", 1, 2),
    ("000111", 5, 1),
    ("000101", 6, 1),
    ("000100", 7, 1),
    ("0000110", 0, 4),
    ("0000100", 2, 2),
    ("0000111", 8, 1),
    ("0000101", 9, 1),
    ("00100110", 0, 5),
    ("00100001", 0, 6),
    ("00100101", 1, 3),
    ("00100100", 3, 2),
    ("00100111", 10, 1),
    ("00100011", 11, 1),
    ("00100010", 12, 1),
    ("00100000", 13, 1),
    ("0000001010", 0, 7),
    ("0000001100", 1, 4),
    ("0000001011", 2, 3),
    ("0000001111", 4, 2),
    ("0000001001", 5, 2),
    ("0000001110", 14, 1),
    ("0000001101", 15, 1),
    ("0000001000", 16, 1),
    ("000000011101", 0, 8),
    ("000000011000", 0, 9),
    ("000000010011", 0, 10),
    ("000000010000", 0, 11),
    ("000000011011", 1, 5),
    ("000000010100", 2, 4),
    ("0000000011010", 0, 12),
    ("0000000011001", 0, 13),
    ("0000000011000", 0, 14),
    ("0000000010111", 0, 15),
];
const B14_EOB: &str = "10";

/// Table B.15 (DCT coefficients table one, intra blocks with intra_vlc_format = 1).
const B15_SHORT: &[(&str, u8, u8)] = &[
    ("10", 0, 1),
    ("010", 1, 1),
    ("110", 0, 2),
    ("00101", 2, 1),
    ("0111", 0, 3),
    ("00111", 3, 1),
    ("000110", 4, 1),
    ("00110", 1, 2),
    ("000111", 5, 1),
    ("0000110", 6, 1),
    ("0000100", 7, 1),
    ("11100", 0, 4),
    ("0000111", 2, 2),
    ("0000101", 8, 1),
    ("1111000", 9, 1),
    ("11101", 0, 5),
    ("000101", 0, 6),
    ("1111001", 1, 3),
    ("00100110", 3, 2),
    ("1111010", 10, 1),
    ("00100001", 11, 1),
    ("00100101", 12, 1),
    ("00100100", 13, 1),
    ("000100", 0, 7),
    ("00100111", 1, 4),
    ("11111100", 2, 3),
    ("11111101", 4, 2),
    ("000000100", 5, 2),
    ("000000101", 14, 1),
    ("000000111", 15, 1),
    ("0000001101", 16, 1),
    ("1111011", 0, 8),
    ("1111100", 0, 9),
    ("00100011", 0, 10),
    ("00100010", 0, 11),
    ("00100000", 1, 5),
    ("0000001100", 2, 4),
    ("11111010", 0, 12),
    ("11111011", 0, 13),
    ("11111110", 0, 14),
    ("11111111", 0, 15),
];
const B15_EOB: &str = "0110";
const DCT_ESCAPE: &str = "000001";

/// Lookup table for a short VLC (at most `bits` bits): indexed by the next `bits` bits of the
/// stream; entry = length << 16 | value as u16 (length 0: invalid code).
pub struct Vlc {
    bits: u32,
    table: Vec<u32>,
}

fn parse(code: &str) -> (u32, u32) {
    let mut v = 0;
    for c in code.bytes() {
        v = v << 1 | (c == b'1') as u32;
    }
    (v, code.len() as u32)
}

impl Vlc {
    pub fn build(codes: &[(&str, i32)]) -> Vlc {
        let bits = codes.iter().map(|c| c.0.len() as u32).max().unwrap_or(1);
        let mut table = vec![0u32; 1 << bits];
        for &(code, val) in codes {
            let (v, n) = parse(code);
            let base = (v << (bits - n)) as usize;
            for e in &mut table[base..base + (1usize << (bits - n))] {
                debug_assert_eq!(*e, 0, "VLC table is not prefix-free at {code}");
                *e = n << 16 | (val as u16 as u32);
            }
        }
        Vlc { bits, table }
    }
    /// Longest code in the table.
    pub fn max_len(&self) -> u32 {
        self.bits
    }
    /// Decode the code at the top of `peek` (next 32 stream bits, MSB first):
    /// (length, value); length 0 for an invalid code.
    #[inline]
    pub fn lookup(&self, peek: u32) -> (u32, i32) {
        let e = self.table[(peek >> (32 - self.bits)) as usize];
        (e >> 16, e as u16 as i16 as i32)
    }
}

/// DCT coefficient symbol kinds.
pub const K_COEF: u32 = 0;
pub const K_EOB: u32 = 1;
pub const K_ESC: u32 = 2;
pub const K_BAD: u32 = 3;

/// Two-level lookup for the DCT coefficient tables (codes up to 16 bits without the sign):
/// codes with a 1 among their first six bits are at most 8 bits long and are looked up by the
/// first 8 bits; codes that start with six zeros by the 10 bits after them.
/// Entry: kind << 24 | level << 16 | run << 8 | length.
pub struct DctVlc {
    l1: Vec<u32>,
    l2: Vec<u32>,
}

impl DctVlc {
    fn build(short: &[(&str, u8, u8)], eob: &str) -> DctVlc {
        let mut t = DctVlc { l1: vec![K_BAD << 24; 256], l2: vec![K_BAD << 24; 1024] };
        let mut put = |code: &str, e: u32| {
            let (v, n) = parse(code);
            let e = e | n;
            if code.starts_with("000000") {
                let (v, m) = (v & 0x3FF, n - 6);
                let base = (v << (10 - m)) as usize;
                for x in &mut t.l2[base..base + (1usize << (10 - m))] {
                    assert_eq!(*x >> 24, K_BAD, "DCT table not prefix-free at {code}");
                    *x = e;
                }
            } else {
                assert!(n <= 8, "{code}");
                let base = (v << (8 - n)) as usize;
                for x in &mut t.l1[base..base + (1usize << (8 - n))] {
                    assert_eq!(*x >> 24, K_BAD, "DCT table not prefix-free at {code}");
                    *x = e;
                }
            }
        };
        for &(c, run, level) in short.iter().chain(DCT_COMMON_LONG) {
            put(c, K_COEF << 24 | (level as u32) << 16 | (run as u32) << 8);
        }
        put(eob, K_EOB << 24);
        put(DCT_ESCAPE, K_ESC << 24);
        t
    }
    /// (kind, run, level, length) of the code at the top of `peek`.
    #[inline]
    pub fn lookup(&self, peek: u32) -> (u32, u32, i32, u32) {
        let e = if peek >> 26 != 0 { self.l1[(peek >> 24) as usize] } else { self.l2[((peek >> 16) & 0x3FF) as usize] };
        (e >> 24, (e >> 8) & 0xFF, ((e >> 16) & 0xFF) as i32, e & 0xFF)
    }
}

pub struct Tables {
    pub mbai: Vlc,
    pub mbtype: [Vlc; 4],
    pub cbp: Vlc,
    pub motion: Vlc,
    pub dmv: Vlc,
    pub dc_luma: Vlc,
    pub dc_chroma: Vlc,
    pub b14: DctVlc,
    pub b15: DctVlc,
}

/// The decoder tables (built on first use).
pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        mbai: Vlc::build(B1_MBAI),
        // Indexed by picture_coding_type & 3: D (MPEG-1, 4 -> 0), I, P, B.
        mbtype: [Vlc::build(MBTYPE_D), Vlc::build(B2_MBTYPE_I), Vlc::build(B3_MBTYPE_P), Vlc::build(B4_MBTYPE_B)],
        cbp: Vlc::build(B9_CBP),
        motion: Vlc::build(B10_MOTION),
        dmv: Vlc::build(B11_DMV),
        dc_luma: Vlc::build(B12_DC_LUMA),
        dc_chroma: Vlc::build(B13_DC_CHROMA),
        b14: DctVlc::build(B14_SHORT, B14_EOB),
        b15: DctVlc::build(B15_SHORT, B15_EOB),
    })
}

#[cfg(test)]
pub(crate) fn dct_codes(one: bool) -> Vec<(String, u32, u32, u32)> {
    // (code, kind, run, level) for every entry of B.14 / B.15.
    let (short, eob) = if one { (B15_SHORT, B15_EOB) } else { (B14_SHORT, B14_EOB) };
    let mut v: Vec<(String, u32, u32, u32)> =
        short.iter().chain(DCT_COMMON_LONG).map(|&(c, r, l)| (c.to_string(), K_COEF, r as u32, l as u32)).collect();
    v.push((eob.to_string(), K_EOB, 0, 0));
    v.push((DCT_ESCAPE.to_string(), K_ESC, 0, 0));
    v
}
