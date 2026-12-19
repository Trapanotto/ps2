//! GS state snapshots for recordings that start mid-run (`bios --gsdump-from N`): a `REC_SNAP`
//! record holds every register, the vertex queue, the CLUT buffer and the 4 MB local memory, so a
//! replay can start from it instead of from a fresh GS.
//!
//! Record layout: tag `REC_SNAP`, u32 payload length, payload = u64 words (registers, LE) followed
//! by the CLUT (512 u16) and the local memory (1M u32). A pending local->host transfer is not
//! saved (recordings start at a frame boundary).

use super::gif::GifPath;
use super::vram::{swizzle, VRAM_WORDS};
use super::{Gs, REC_SNAP};

struct W(Vec<u8>);
impl W {
    fn u(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn gif(&mut self, g: &GifPath) {
        for v in [g.nloop as u64, g.flg as u64, g.nreg as u64, g.regs, g.reg_idx as u64, g.q.to_bits() as u64] {
            self.u(v);
        }
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn u(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.0[self.1..self.1 + 8].try_into().unwrap());
        self.1 += 8;
        v
    }
    fn u32(&mut self) -> u32 {
        self.u() as u32
    }
    fn gif(&mut self) -> GifPath {
        GifPath {
            nloop: self.u32(),
            flg: self.u32(),
            nreg: self.u32(),
            regs: self.u(),
            reg_idx: self.u32(),
            q: f32::from_bits(self.u32()),
        }
    }
}

impl Gs {
    /// The complete GS state as a `REC_SNAP` record.
    pub fn snapshot_record(&self) -> Vec<u8> {
        let mut w = W(Vec::with_capacity(VRAM_WORDS * 4 + 4096));
        for &v in &self.preg {
            w.u(v);
        }
        for v in [self.csr as u64, self.field as u64, self.imr as u64, self.busdir, self.siglblid] {
            w.u(v);
        }
        w.gif(&self.gif);
        for g in &self.gif_saved {
            w.gif(g);
        }
        w.u(self.gif_path as u64);
        let t = &self.trx;
        for v in [t.active as u32, t.bp, t.bw, t.psm, t.sx, t.sy, t.w, t.h, t.x, t.y, t.carry, t.ncarry] {
            w.u(v as u64);
        }
        w.u(self.prim);
        w.u(u32::from_le_bytes(self.rgba) as u64);
        for f in [self.q, self.s, self.t] {
            w.u(f.to_bits() as u64);
        }
        for v in [self.u, self.v, self.fog as u32] {
            w.u(v as u64);
        }
        for v in [
            self.prmodecont,
            self.prmode,
            self.texclut,
            self.scanmsk,
            self.texa,
            self.fogcol,
            self.dimx,
            self.dthe,
            self.colclamp,
            self.pabe,
            self.bitbltbuf,
            self.trxpos,
            self.trxreg,
            self.trxdir,
        ] {
            w.u(v);
        }
        for c in &self.ctx {
            for v in [c.xyoffset, c.tex0, c.clamp, c.tex1, c.miptbp1, c.miptbp2, c.scissor, c.alpha, c.test, c.fba, c.frame, c.zbuf] {
                w.u(v);
            }
        }
        for v in &self.vq {
            for x in [
                v.x as u32,
                v.y as u32,
                v.z,
                v.f as u32,
                u32::from_le_bytes(v.rgba),
                v.q.to_bits(),
                v.s.to_bits(),
                v.t.to_bits(),
                v.u as u32,
                v.v as u32,
            ] {
                w.u(x as u64);
            }
        }
        w.u(self.vcount as u64);
        w.u(self.cbp0 as u64);
        w.u(self.cbp1 as u64);
        for c in &self.clut {
            w.0.extend_from_slice(&c.to_le_bytes());
        }
        for v in &self.vram {
            w.0.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = Vec::with_capacity(w.0.len() + 5);
        out.push(REC_SNAP);
        out.extend_from_slice(&(w.0.len() as u32).to_le_bytes());
        out.extend_from_slice(&w.0);
        out
    }

    /// Restore the state from a `REC_SNAP` payload (without tag and length).
    pub fn restore_snapshot(&mut self, d: &[u8]) {
        let mut r = R(d, 0);
        for i in 0..16 {
            self.preg[i] = r.u();
        }
        self.csr = r.u32();
        self.field = r.u() != 0;
        self.imr = r.u32();
        self.busdir = r.u();
        self.siglblid = r.u();
        self.gif = r.gif();
        for i in 0..4 {
            self.gif_saved[i] = r.gif();
        }
        self.gif_path = r.u() as usize;
        let mut t = [0u32; 12];
        for v in &mut t {
            *v = r.u32();
        }
        let tr = &mut self.trx;
        tr.active = t[0] != 0;
        (tr.bp, tr.bw, tr.psm, tr.sx, tr.sy, tr.w, tr.h, tr.x, tr.y, tr.carry, tr.ncarry) =
            (t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11]);
        tr.swz = swizzle(tr.psm);
        self.prim = r.u();
        self.rgba = r.u32().to_le_bytes();
        self.q = f32::from_bits(r.u32());
        self.s = f32::from_bits(r.u32());
        self.t = f32::from_bits(r.u32());
        self.u = r.u32();
        self.v = r.u32();
        self.fog = r.u32() as u8;
        for p in [
            &mut self.prmodecont,
            &mut self.prmode,
            &mut self.texclut,
            &mut self.scanmsk,
            &mut self.texa,
            &mut self.fogcol,
            &mut self.dimx,
            &mut self.dthe,
            &mut self.colclamp,
            &mut self.pabe,
            &mut self.bitbltbuf,
            &mut self.trxpos,
            &mut self.trxreg,
            &mut self.trxdir,
        ] {
            *p = r.u();
        }
        for i in 0..2 {
            let c = &mut self.ctx[i];
            for p in [
                &mut c.xyoffset,
                &mut c.tex0,
                &mut c.clamp,
                &mut c.tex1,
                &mut c.miptbp1,
                &mut c.miptbp2,
                &mut c.scissor,
                &mut c.alpha,
                &mut c.test,
                &mut c.fba,
                &mut c.frame,
                &mut c.zbuf,
            ] {
                *p = r.u();
            }
        }
        for i in 0..3 {
            let v = &mut self.vq[i];
            v.x = r.u32() as i32;
            v.y = r.u32() as i32;
            v.z = r.u32();
            v.f = r.u32() as u8;
            v.rgba = r.u32().to_le_bytes();
            v.q = f32::from_bits(r.u32());
            v.s = f32::from_bits(r.u32());
            v.t = f32::from_bits(r.u32());
            v.u = r.u32() as i32;
            v.v = r.u32() as i32;
        }
        self.vcount = r.u() as usize;
        self.cbp0 = r.u32();
        self.cbp1 = r.u32();
        let mut at = r.1;
        for c in self.clut.iter_mut() {
            *c = u16::from_le_bytes([d[at], d[at + 1]]);
            at += 2;
        }
        for (v, b) in self.vram.iter_mut().zip(d[at..at + VRAM_WORDS * 4].chunks_exact(4)) {
            *v = u32::from_le_bytes(b.try_into().unwrap());
        }
        self.dl = Default::default();
        self.texcache = Default::default();
        self.pal_valid = false;
        self.draw_cache = None;
        // Display weaving restarts (no previous field).
        self.weave_key = None;
        if let Some(g) = &mut self.gpu {
            // Everything recorded so far is obsolete: start over from the restored memory.
            **g = super::gpu::GpuRec::new();
        }
        self.gpu_request_sync();
    }
}

#[cfg(test)]
mod tests {
    use super::super::replay::replay_frame;
    use super::*;

    /// A snapshot taken mid-stream and replayed gives the same pictures and memory as the
    /// uninterrupted replay.
    #[test]
    fn snapshot_roundtrip() {
        let mut a = Gs::new();
        // Some state: registers, a CLUT, VRAM contents.
        for (i, v) in a.vram.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(0x9E37_79B9);
        }
        for (i, c) in a.clut.iter_mut().enumerate() {
            *c = i as u16 * 7;
        }
        a.ctx[1].tex0 = 0x1234_5678_9ABC;
        a.texa = 0x80_0000_8080;
        a.vq[2].s = 1.5;
        a.vcount = 2;
        a.preg[0] = 0x8067;
        let rec = a.snapshot_record();
        assert_eq!(rec[0], REC_SNAP);
        let mut b = Gs::new();
        let mut pos = 0;
        let mut out = Vec::new();
        // The recording ends after the snapshot: replay restores it and reports no frame.
        assert!(replay_frame(&mut b, &rec, &mut pos, &mut out).is_none());
        assert_eq!(pos, rec.len());
        assert_eq!(b.vram, a.vram);
        assert_eq!(b.clut, a.clut);
        assert_eq!(b.ctx[1].tex0, a.ctx[1].tex0);
        assert_eq!(b.texa, a.texa);
        assert_eq!(b.vq[2].s, 1.5);
        assert_eq!(b.vcount, 2);
        assert_eq!(b.snapshot_record(), rec);
    }
}
