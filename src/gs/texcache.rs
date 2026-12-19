//! Decoded texture cache and VRAM write tracking.
//!
//! Small textures that are sampled by many primitives (typical for 3D models) are decoded once
//! into a linear RGBA32 array (`TexKind::Lin`), which makes every texel fetch a plain array
//! load instead of swizzle addressing plus format decoding.
//!
//! Validity: every 8 KB page of local memory carries the value of `write_seq` at the time it
//! was last (possibly) written. `write_seq` is incremented whenever a texture is decoded, so an
//! entry is current iff every page it covers has a stamp below the entry's stamp. Writers mark
//! pages: drawing marks the scissor rectangle of the frame (and Z) buffer at primitive setup,
//! image transfers mark each written pixel's page. TEXA and the palette are part of the key.

use super::pixel::{DrawCtx, TexKind};
use super::vram::Swizzle;
use super::Gs;

pub(super) const PAGES: usize = 512;
/// Largest texture (in texels) that is decoded into the cache.
const MAX_TEXELS: i32 = 128 * 128;
const ENTRIES: usize = 8;

#[derive(Clone)]
pub(super) struct TexEntry {
    key: (u64, u64, u64),
    stamp: u64,
    pages: (u32, u32),
    pub data: Vec<u32>,
    last_use: u64,
}

#[derive(Clone)]
pub(super) struct TexCache {
    /// Per 8 KB page: `write_seq` when last marked as written.
    pub page_stamp: Vec<u64>,
    pub write_seq: u64,
    /// Bumped whenever the resolved palette (`Gs::pal`) changes.
    pub pal_gen: u64,
    /// Last spans marked by `mark_draw` (skip re-marking while `write_seq` is unchanged).
    last_mark: (u64, (u32, u32), (u32, u32)),
    pub entries: Vec<TexEntry>,
    use_clock: u64,
}

impl Default for TexCache {
    fn default() -> Self {
        Self {
            page_stamp: vec![0; PAGES],
            write_seq: 1,
            pal_gen: 0,
            last_mark: (0, (0, 0), (0, 0)),
            entries: Vec::new(),
            use_clock: 0,
        }
    }
}

/// Block range [start, end) a buffer at `bp` (width `bw`) touches for pixels with x <= `xmax`,
/// y in `ymin..=ymax`; `None` if it is not a simple range inside the 4 MB (wraps around).
pub(super) fn block_span(swz: &Swizzle, bp: u32, bw: u32, xmax: u32, ymin: u32, ymax: u32) -> Option<(u32, u32)> {
    // Page sizes are powers of two: shifts instead of divisions.
    let (pws, phs) = swz.page_shifts();
    let ppr = (bw << 6) >> pws;
    let first = (ymin >> phs) * ppr;
    let last = (xmax >> pws) + (ymax >> phs) * ppr;
    let start = bp + first * 32;
    let end = bp + (last + 1) * 32;
    (end <= 0x4000).then_some((start, end))
}

/// Block span of everything a primitive drawn with `c` may write: (frame, Z); (0, 0x4000) when
/// the span is not a simple range. The Z span is empty without Z writes.
pub(super) fn draw_spans(c: &DrawCtx) -> ((u32, u32), (u32, u32)) {
    let (x1, y0, y1) = (c.sc[2] as u32, c.sc[1] as u32, c.sc[3] as u32);
    let fb = block_span(c.fb_swz, c.fbp, c.fbw, x1, y0, y1).unwrap_or((0, 0x4000));
    let z = if c.zwrite { block_span(c.z_swz, c.zbp, c.fbw, x1, y0, y1).unwrap_or((0, 0x4000)) } else { (0, 0) };
    (fb, z)
}

/// Largest texel coordinates `wrap` can produce for this texture.
pub(super) fn texel_bounds(t: &super::pixel::TexCtx) -> (u32, u32) {
    let xmax = if t.wms == 3 { 1023 } else { (t.w.max(t.maxu + 1) - 1).clamp(0, 2047) as u32 };
    let ymax = if t.wmt == 3 { 1023 } else { (t.h.max(t.maxv + 1) - 1).clamp(0, 2047) as u32 };
    (xmax, ymax)
}

fn overlaps(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

impl TexCache {
    #[inline(always)]
    pub fn mark_page(&mut self, page: u32) {
        self.page_stamp[page as usize & (PAGES - 1)] = self.write_seq;
    }

    fn mark_blocks(&mut self, (start, end): (u32, u32)) {
        if start >= end {
            return;
        }
        let seq = self.write_seq;
        for p in &mut self.page_stamp[(start / 32) as usize..=((end - 1) / 32).min(PAGES as u32 - 1) as usize] {
            *p = seq;
        }
    }

    /// Mark what a primitive drawn with `c` may write (called at primitive setup).
    pub fn mark_draw(&mut self, c: &DrawCtx) {
        let (fb, z) = draw_spans(c);
        if self.last_mark == (self.write_seq, fb, z) {
            return;
        }
        self.mark_blocks(fb);
        self.mark_blocks(z);
        self.last_mark = (self.write_seq, fb, z);
    }
}

impl Gs {
    /// Index of a current decoded copy of the texture of `c` in `texcache.entries`, decoding it
    /// if needed; `None` if the texture is not eligible (too large, coordinates may leave the
    /// texture, or it overlaps memory the primitive writes).
    pub(super) fn cached_texture(&mut self, c: &DrawCtx) -> Option<usize> {
        let t = &c.tex;
        if t.w * t.h > MAX_TEXELS || t.kind == TexKind::Lin {
            return None;
        }
        let (xmax, ymax) = texel_bounds(t);
        if xmax >= t.w as u32 || ymax >= t.h as u32 {
            return None;
        }
        // The whole w x h texture is decoded (and covers every coordinate `wrap` can produce).
        let span = block_span(t.swz, t.tbp, t.tbw, t.w as u32 - 1, 0, t.h as u32 - 1)?;
        let (fb, z) = draw_spans(c);
        if overlaps(span, fb) || overlaps(span, z) {
            return None;
        }
        let indexed = matches!(t.kind, TexKind::I8 | TexKind::I4 | TexKind::I8H | TexKind::I4HL | TexKind::I4HH);
        let key = (
            t.tex0 & 0x3_FFFF_FFFF,
            self.texa,
            if indexed { self.texcache.pal_gen } else { u64::MAX },
        );
        let pages = (span.0 / 32, (span.1 - 1) / 32);
        let tc = &mut self.texcache;
        tc.use_clock += 1;
        if let Some(i) = tc.entries.iter().position(|e| e.key == key) {
            let e = &tc.entries[i];
            let stamp = e.stamp;
            if tc.page_stamp[pages.0 as usize..=pages.1 as usize].iter().all(|&s| s < stamp) {
                tc.entries[i].last_use = tc.use_clock;
                self.prof.tex_cache.0 += 1;
                return Some(i);
            }
        }
        // Decode into a new or the least recently used entry.
        let i = match tc.entries.iter().position(|e| e.key == key) {
            Some(i) => i,
            None if tc.entries.len() < ENTRIES => {
                tc.entries.push(TexEntry { key, stamp: 0, pages, data: Vec::new(), last_use: 0 });
                tc.entries.len() - 1
            }
            None => (0..tc.entries.len()).min_by_key(|&i| tc.entries[i].last_use).unwrap(),
        };
        tc.write_seq += 1;
        let stamp = tc.write_seq;
        self.prof.tex_cache.1 += 1;
        let e = &mut tc.entries[i];
        e.key = key;
        e.stamp = stamp;
        e.pages = pages;
        e.last_use = tc.use_clock;
        e.data.clear();
        let vram: &super::pixel::Vram = (&self.vram[..]).try_into().unwrap();
        for y in 0..t.h {
            for x in 0..t.w {
                e.data.push(super::pixel::fetch(t, &self.pal, vram, &[], x, y));
            }
        }
        Some(i)
    }
}
