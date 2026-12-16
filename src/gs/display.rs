//! PCRTC: read circuits 1/2 (DISPFB/DISPLAY) and merge them per PMODE into an RGBA8 image.
//!
//! Simplification: the picture is output at native framebuffer resolution (no MAGH/MAGV
//! scaling), DX/DY are ignored and circuit 1's DISPLAY rectangle defines the size.

use super::vram::*;
use super::Gs;

/// Read one displayed pixel of a circuit as 0xAABBGGRR (alpha in GS 0x80 = 1.0 scale).
#[inline(always)]
fn circuit_pixel(vram: &[u32], dispfb: u64, x: u32, y: u32) -> u32 {
    let fbp = ((dispfb & 0x1FF) as u32) << 5;
    let fbw = ((dispfb >> 9) & 0x3F) as u32;
    let psm = ((dispfb >> 15) & 0x1F) as u32;
    let dbx = ((dispfb >> 32) & 0x7FF) as u32;
    let dby = ((dispfb >> 43) & 0x7FF) as u32;
    match psm {
        PSMCT16 | PSMCT16S => {
            let c = read_pixel(vram, psm, fbp, fbw, dbx + x, dby + y);
            let e = |v: u32| (v << 3) | (v >> 2);
            e(c & 0x1F)
                | (e((c >> 5) & 0x1F) << 8)
                | (e((c >> 10) & 0x1F) << 16)
                | (if c & 0x8000 != 0 { 0x80 << 24 } else { 0 })
        }
        PSMCT24 => read_pixel(vram, PSMCT24, fbp, fbw, dbx + x, dby + y) | (0x80 << 24),
        _ => read_pixel(vram, PSMCT32, fbp, fbw, dbx + x, dby + y),
    }
}

/// `circuit_pixel` for x = 0..row.len() of line `y`.
fn circuit_row(vram: &[u32], dispfb: u64, y: u32, row: &mut [u32]) {
    let fbp = ((dispfb & 0x1FF) as u32) << 5;
    let fbw = ((dispfb >> 9) & 0x3F) as u32;
    let psm = ((dispfb >> 15) & 0x1F) as u32;
    let dbx = ((dispfb >> 32) & 0x7FF) as u32;
    let dby = ((dispfb >> 43) & 0x7FF) as u32;
    if psm == PSMCT32 || psm == PSMCT24 {
        if let Some(sep) = swizzle(PSMCT32).sep() {
            let base = sep.y_part(fbp, fbw, dby + y);
            let m = sep.mask();
            let or = if psm == PSMCT24 { 0x80 << 24 } else { 0 };
            let and = if psm == PSMCT24 { 0xFF_FFFF } else { !0 };
            for (x, p) in row.iter_mut().enumerate() {
                *p = (vram[(base.wrapping_add(sep.x_part(dbx + x as u32)) & m) as usize] & and) | or;
            }
            return;
        }
    }
    for (x, p) in row.iter_mut().enumerate() {
        *p = circuit_pixel(vram, dispfb, x as u32, y);
    }
}

impl Gs {
    pub(super) fn compose_display(&mut self, out: &mut Vec<u8>) -> (u32, u32) {
        let pmode = self.preg[0];
        let en1 = pmode & 1 != 0;
        let en2 = pmode & 2 != 0;
        if !en1 && !en2 {
            out.clear();
            out.resize(640 * 448 * 4, 0);
            for px in out.chunks_exact_mut(4) {
                px[3] = 255;
            }
            return (640, 448);
        }
        let disp = if en1 { self.preg[8] } else { self.preg[10] };
        let dw = ((disp >> 32) & 0xFFF) as u32;
        let dh = ((disp >> 44) & 0x7FF) as u32;
        let magh = ((disp >> 23) & 0xF) as u32;
        let magv = ((disp >> 27) & 3) as u32;
        let smode2 = self.preg[2];
        let mut w = (dw + 1) / (magh + 1);
        let mut h = (dh + 1) / (magv + 1);
        w = w.clamp(1, 640);
        h = h.clamp(1, 512);
        // Interlaced frame mode: the framebuffer holds half as many lines as the output, and
        // each line is shown on two consecutive output rows (line doubling). Other modes read
        // the framebuffer one line per output row.
        let frame_mode = smode2 & 3 == 3;
        let src_line = move |y: u32| if frame_mode { y / 2 } else { y };

        let mmod = (pmode >> 5) & 1 != 0;
        let slbg = (pmode >> 7) & 1 != 0;
        let alp = ((pmode >> 8) & 0xFF) as u32;
        let bg = self.preg[14] as u32 & 0xFF_FFFF;
        let dispfb1 = self.preg[7];
        let dispfb2 = self.preg[9];
        let vram = &self.vram[..];

        // Every byte is written below.
        if out.len() != (w * h * 4) as usize {
            out.clear();
            out.resize((w * h * 4) as usize, 0);
        }
        let mut row1 = vec![0u32; w as usize];
        let mut row2 = vec![bg; w as usize];
        let use2 = en2 && !slbg;
        let row_bytes = (w * 4) as usize;
        for y in 0..h {
            let sy = src_line(y);
            let at = (y as usize) * row_bytes;
            // Line doubling: the same source line as the previous output row.
            if y > 0 && src_line(y - 1) == sy {
                out.copy_within(at - row_bytes..at, at);
                continue;
            }
            if use2 {
                circuit_row(vram, dispfb2, sy, &mut row2);
            }
            let o = &mut out[at..at + row_bytes];
            if en1 {
                circuit_row(vram, dispfb1, sy, &mut row1);
                for ((px, &c1), &back) in o.chunks_exact_mut(4).zip(&row1).zip(&row2) {
                    let a = if mmod { alp } else { ((c1 >> 24) * 2).min(255) };
                    let c = if a == 255 {
                        c1
                    } else {
                        let mut o = 0u32;
                        for sh in [0u32, 8, 16] {
                            let s = (c1 >> sh) & 0xFF;
                            let d = (back >> sh) & 0xFF;
                            o |= ((s * a + d * (255 - a)) / 255) << sh;
                        }
                        o
                    };
                    px.copy_from_slice(&(c | 0xFF00_0000).to_le_bytes());
                }
            } else {
                for (px, &back) in o.chunks_exact_mut(4).zip(&row2) {
                    px.copy_from_slice(&(back | 0xFF00_0000).to_le_bytes());
                }
            }
        }
        (w, h)
    }
}

impl Gs {
    /// Diagnostics: read a `w`x`h` rectangle of VRAM described by a DISPFB-format value as RGBA8.
    pub fn dump_rect(&self, dispfb: u64, w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let c = circuit_pixel(&self.vram, dispfb, x, y);
                out.extend_from_slice(&[c as u8, (c >> 8) as u8, (c >> 16) as u8, 255]);
            }
        }
        out
    }
}
