//! PCRTC: read circuits 1/2 (DISPFB/DISPLAY) and merge them per PMODE into an RGBA8 image.
//!
//! The picture is output at native framebuffer resolution (no MAGH/MAGV scaling, DX is
//! ignored); circuit 1's DISPLAY rectangle defines the size, a DY difference between the two
//! circuits shifts them against each other.
//!
//! Interlace: in FRAME-read mode (SMODE2 INT=1 FFMD=1) every field reads a half-height
//! framebuffer, and games render each field with a half-line offset. The output weaves the
//! field just scanned out (parity from CSR.FIELD) with the previous one into a full-height
//! picture: sharp and steady for menus, combing only on motion (bob would make still pictures
//! jump by a line every field). FIELD-read mode (FFMD=0) reads alternate lines of a
//! full-height framebuffer per field; weaving both fields of the same buffer gives the
//! buffer itself, which is what is shown.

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

/// Output geometry of the merge circuit for the current PMODE / SMODE2 / DISPLAYn.
pub(super) struct DispGeom {
    /// Output size.
    pub w: u32,
    pub h: u32,
    /// Interlaced FRAME-read mode (SMODE2 INT=1, FFMD=1): each field reads h / 2 framebuffer
    /// lines; the two fields are woven into the output.
    pub weave: bool,
    /// Framebuffer lines read per output picture (h / 2 rounded up when weaving, else h).
    pub src_h: u32,
    /// Line offset of read circuit 1 / 2 relative to the topmost enabled circuit (DISPLAYn.DY
    /// difference, in framebuffer lines).
    pub off: [u32; 2],
}

impl Gs {
    /// Geometry of the displayed picture; `None` when both read circuits are off.
    pub(super) fn disp_geom(&self) -> Option<DispGeom> {
        let pmode = self.preg[0];
        let en = [pmode & 1 != 0, pmode & 2 != 0];
        if !en[0] && !en[1] {
            return None;
        }
        let disp = if en[0] { self.preg[8] } else { self.preg[10] };
        let dw = ((disp >> 32) & 0xFFF) as u32;
        let dh = ((disp >> 44) & 0x7FF) as u32;
        let magh = ((disp >> 23) & 0xF) as u32;
        let magv = ((disp >> 27) & 3) as u32;
        let w = ((dw + 1) / (magh + 1)).clamp(1, 640);
        let h = ((dh + 1) / (magv + 1)).clamp(1, 512);
        let smode2 = self.preg[2];
        let weave = smode2 & 3 == 3;
        let src_h = if weave { h.div_ceil(2) } else { h };
        // DISPLAYn.DY is in output lines (frame lines when interlaced); with FRAME read one
        // framebuffer line covers two of them.
        let dy = |d: u64| {
            let lines = ((d >> 12) & 0x7FF) as u32 / ((((d >> 27) & 3) as u32) + 1);
            if weave { lines / 2 } else { lines }
        };
        let dys = [dy(self.preg[8]), dy(self.preg[10])];
        let top = match en {
            [true, true] => dys[0].min(dys[1]),
            [true, false] => dys[0],
            _ => dys[1],
        };
        let off = [dys[0].saturating_sub(top), dys[1].saturating_sub(top)];
        Some(DispGeom { w, h, weave, src_h, off })
    }

    /// Field bookkeeping for weaving: returns (parity of the field just scanned out, whether
    /// the previous picture holds the other field of the same geometry).
    pub(super) fn weave_step(&mut self, g: &DispGeom) -> (u32, bool) {
        // FIELD toggles at the start of vertical blank, right before the picture is composed:
        // the field just displayed is the previous value.
        let p = (!self.field) as u32;
        let key = (g.w, g.src_h, g.weave);
        let valid = g.weave && self.weave_key == Some((key, p ^ 1));
        self.weave_key = Some((key, p));
        (p, valid)
    }
}

impl Gs {
    pub(super) fn compose_display(&mut self, out: &mut Vec<u8>) -> (u32, u32) {
        let Some(g) = self.disp_geom() else {
            self.weave_key = None;
            out.clear();
            out.resize(640 * 448 * 4, 0);
            for px in out.chunks_exact_mut(4) {
                px[3] = 255;
            }
            return (640, 448);
        };
        let (w, h) = (g.w, g.h);
        let (p, valid) = self.weave_step(&g);
        let pmode = self.preg[0];
        let en1 = pmode & 1 != 0;
        let en2 = pmode & 2 != 0;
        let mmod = (pmode >> 5) & 1 != 0;
        let slbg = (pmode >> 7) & 1 != 0;
        let alp = ((pmode >> 8) & 0xFF) as u32;
        let bg = self.preg[14] as u32 & 0xFF_FFFF;
        let dispfb1 = self.preg[7];
        let dispfb2 = self.preg[9];
        let use2 = en2 && !slbg;
        let row_bytes = (w * 4) as usize;

        // Every byte is written below.
        if out.len() != (w * h * 4) as usize {
            out.clear();
            out.resize((w * h * 4) as usize, 0);
        }
        // Weaving: this field's lines go to `weave_buf[p]` (kept for the next field), the other
        // field's lines come from `weave_buf[p ^ 1]`.
        let mut field = std::mem::take(&mut self.weave_buf[p as usize]);
        if g.weave {
            field.resize(row_bytes * g.src_h as usize, 0);
        }
        let vram = &self.vram[..];
        let mut row1 = vec![0u32; w as usize];
        let mut row2 = vec![bg; w as usize];
        for sy in 0..g.src_h {
            let at = sy as usize * row_bytes;
            let o = if g.weave { &mut field[at..at + row_bytes] } else { &mut out[at..at + row_bytes] };
            let have2 = use2 && sy >= g.off[1];
            if have2 {
                circuit_row(vram, dispfb2, sy - g.off[1], &mut row2);
            } else {
                row2.fill(bg);
            }
            if en1 && sy >= g.off[0] {
                circuit_row(vram, dispfb1, sy - g.off[0], &mut row1);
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
        if g.weave {
            // Output row 2y + p shows line y of this field. Row 2y + (p ^ 1) shows line y of
            // the previous field, limited per channel to the range of this field's lines
            // above and below it (median of the three). Still pictures keep the full vertical
            // resolution of plain weaving; where the fields differ (motion, fades) the
            // combing is replaced by an interpolation of this field. Without a previous field
            // the lines are doubled.
            let prev = &self.weave_buf[(p ^ 1) as usize];
            for y in 0..h {
                let d = y as usize * row_bytes;
                let line = |r: u32| (r >> 1) as usize * row_bytes;
                if y & 1 == p {
                    out[d..d + row_bytes].copy_from_slice(&field[line(y)..line(y) + row_bytes]);
                    continue;
                }
                // Neighbouring rows of this field's parity.
                let up = if y > 0 { y - 1 } else { y + 1 };
                let dn = if y + 1 < h && (y + 1) >> 1 < g.src_h { y + 1 } else { up };
                let (a, b) = (line(up), line(dn));
                if !valid {
                    out[d..d + row_bytes].copy_from_slice(&field[a..a + row_bytes]);
                    continue;
                }
                let s = (y >> 1) as usize * row_bytes;
                for i in 0..row_bytes {
                    let (x, u, v) = (prev[s + i], field[a + i], field[b + i]);
                    out[d + i] = x.clamp(u.min(v), u.max(v));
                }
            }
        }
        self.weave_buf[p as usize] = field;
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
