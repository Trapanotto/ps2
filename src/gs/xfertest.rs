//! Randomized differential test: bulk host->local transfers against the per-word reference.

use super::vram::*;
use super::Gs;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn qw(v: &mut Vec<u8>, lo: u64, hi: u64) {
    v.extend_from_slice(&lo.to_le_bytes());
    v.extend_from_slice(&hi.to_le_bytes());
}

fn ad(v: &mut Vec<u8>, regs: &[(u8, u64)]) {
    qw(v, regs.len() as u64 | 1 << 15 | 1 << 60, 0xE);
    for &(r, d) in regs {
        qw(v, d, r as u64);
    }
}

const PSMS: [u32; 13] = [
    PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH, PSMZ32, PSMZ24, PSMZ16, PSMZ16S,
];

/// One random host->local transfer as GIF bytes: set-up registers, then pixel data delivered as
/// IMAGE runs and/or HWREG writes.
fn make_transfer(r: &mut Rng, psm: u32) -> Vec<u8> {
    let bpp = bits_per_pixel(psm) as u64;
    let big = r.below(8) == 0;
    let (w, h) = if big { (1 + r.below(150), 1 + r.below(40)) } else { (1 + r.below(40), 1 + r.below(40)) };
    let (w, h) = if r.below(4) == 0 { ((1 + r.below(8)) * 16, (1 + r.below(4)) * 16) } else { (w, h) };
    let bp = if r.below(3) == 0 { r.below(0x4000) } else { r.below(0x200) * 32 };
    let bw = if r.below(10) == 0 { 0 } else { 1 + r.below(40) };
    let wrap = r.below(5) == 0;
    let sx = if wrap { 2048 - 1 - r.below(40) } else { r.below(200) };
    let sy = if wrap { 2048 - 1 - r.below(20) } else { r.below(100) };
    let mut v = Vec::new();
    ad(
        &mut v,
        &[
            (0x50, bp << 32 | bw << 48 | (psm as u64) << 56),
            (0x51, sx << 32 | sy << 48),
            (0x52, w | h << 32),
            (0x53, 0),
        ],
    );
    let bits = w * h * bpp;
    let words = (bits + 63) / 64;
    // Fewer, exactly enough or too many words.
    let nwords = match r.below(6) {
        0 => r.below(words + 1),
        1 => words + r.below(6),
        _ => words,
    };
    let mut data: Vec<u64> = (0..nwords).map(|_| r.next()).collect();
    // Deliver in random runs: IMAGE tags (whole quadwords) or A+D HWREG words.
    while !data.is_empty() {
        let n = (1 + r.below(data.len() as u64 + 3)).min(data.len() as u64) as usize;
        let run: Vec<u64> = data.drain(..n).collect();
        if r.below(3) == 0 {
            ad(&mut v, &run.iter().map(|&d| (0x54u8, d)).collect::<Vec<_>>());
        } else {
            let q = (run.len() + 1) / 2;
            qw(&mut v, q as u64 | 1 << 15 | 2 << 58, 0);
            for c in run.chunks(2) {
                qw(&mut v, c[0], c.get(1).copied().unwrap_or(r.next()));
            }
        }
    }
    v
}

fn state(g: &Gs) -> (bool, u32, u32, u32, u32, u32, u32, u32) {
    let t = &g.trx;
    (t.active, t.x, t.y, t.carry, t.ncarry, g.gif.nloop, g.gif.flg, g.gif.reg_idx)
}

fn check(a: &Gs, b: &Gs, what: &str) {
    assert_eq!(state(a), state(b), "state: {what}");
    assert_eq!(a.texcache.write_seq, b.texcache.write_seq, "write_seq: {what}");
    assert!(a.texcache.page_stamp == b.texcache.page_stamp, "page stamps: {what}");
    if let (Some(ga), Some(gb)) = (&a.gpu, &b.gpu) {
        assert!(ga.upload == gb.upload, "gpu upload bytes: {what}");
        assert!(ga.ops == gb.ops, "gpu ops: {what}");
    }
}

fn run(gpu: bool, iters_per_psm: u32) {
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    let mut base = Gs::new();
    for w in base.vram.iter_mut() {
        *w = r.next() as u32;
    }
    base.set_gpu(gpu);
    for it in 0..iters_per_psm {
        for &psm in &PSMS {
            let mut fast = base.clone();
            let mut slow = base.clone();
            slow.use_ref = true;
            // Stale stamps must not hide missing marks.
            fast.texcache.write_seq += 1 + it as u64;
            slow.texcache.write_seq += 1 + it as u64;
            let mut v = Vec::new();
            for _ in 0..1 + r.below(3) {
                v.extend(make_transfer(&mut r, psm));
            }
            let nq = v.len() / 16;
            let mut pos = 0;
            while pos < nq {
                let n = (1 + r.below(nq as u64)).min((nq - pos) as u64) as usize;
                let chunk = &v[pos * 16..(pos + n) * 16];
                let path = 3;
                fast.gif_transfer_path(path, chunk);
                slow.gif_transfer_path(path, chunk);
                check(&fast, &slow, &format!("psm {psm:#x} it {it} pos {pos}/{nq}"));
                pos += n;
            }
            assert!(fast.vram == slow.vram, "vram: psm {psm:#x} it {it}");
        }
    }
}

#[test]
fn bulk_transfer_matches_reference() {
    run(false, 40);
}

#[test]
fn bulk_transfer_matches_reference_gpu_recorder() {
    run(true, 6);
}

/// The reference and the bulk path agree on a transfer that is restarted before it completes
/// and on data arriving after the rectangle is full.
#[test]
fn restart_and_overrun() {
    for &psm in &PSMS {
        let mut fast = Gs::new();
        let mut slow = Gs::new();
        slow.use_ref = true;
        let mut v = Vec::new();
        for &(w, h, nq) in &[(5u64, 3u64, 3u64), (7, 7, 100), (16, 16, 1)] {
            ad(&mut v, &[(0x50, 0x20 << 32 | 2 << 48 | (psm as u64) << 56), (0x51, 0), (0x52, w | h << 32), (0x53, 0)]);
            qw(&mut v, nq | 2 << 58 | 1 << 15, 0);
            for i in 0..nq {
                qw(&mut v, 0x0123_4567_89AB_CDEF ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15), !i);
            }
        }
        fast.gif_transfer(&v);
        slow.gif_transfer(&v);
        check(&fast, &slow, "restart");
        assert!(fast.vram == slow.vram, "vram restart psm {psm:#x}");
    }
}
