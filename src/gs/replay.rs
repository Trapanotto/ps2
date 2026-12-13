//! Replay of GS command recordings (`Gs::rec`, written by `bios --gsdump`), shared by the native
//! `gsreplay` example and an optional WASM benchmark export (see the bottom of this file).
#![allow(unexpected_cfgs)]

use super::{Gs, REC_FRAME, REC_GIF, REC_PRIV};

pub fn fnv(seed: u64, bytes: &[u8]) -> u64 {
    let mut x = seed;
    for b in bytes {
        x ^= *b as u64;
        x = x.wrapping_mul(0x100_0000_01b3);
    }
    x
}

pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a over width, height (LE) and the RGBA bytes (same as `bios --fbhash`).
pub fn fb_hash(w: u32, h: u32, fb: &[u8]) -> u64 {
    let x = fnv(FNV0, &w.to_le_bytes());
    let x = fnv(x, &h.to_le_bytes());
    fnv(x, fb)
}

/// Replays records starting at `*pos` until one frame was displayed (returns its size, the
/// picture is in `out`) or the recording ends (`None`).
pub fn replay_frame(gs: &mut Gs, dump: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<(u32, u32)> {
    while *pos < dump.len() {
        let p = *pos;
        match dump[p] {
            REC_GIF => {
                let path = dump[p + 1] as usize;
                let len = u32::from_le_bytes(dump[p + 2..p + 6].try_into().unwrap()) as usize;
                gs.gif_transfer_path(path, &dump[p + 6..p + 6 + len]);
                *pos = p + 6 + len;
            }
            REC_PRIV => {
                let addr = u32::from_le_bytes(dump[p + 1..p + 5].try_into().unwrap());
                let val = u64::from_le_bytes(dump[p + 5..p + 13].try_into().unwrap());
                gs.write_priv(addr, val);
                *pos = p + 13;
            }
            REC_FRAME => {
                *pos = p + 1;
                return Some(gs.render_display(out));
            }
            t => panic!("bad record tag {t} at {p}"),
        }
    }
    None
}

/// WASM benchmark exports, compiled only with `RUSTFLAGS="--cfg gs_replay_wasm"` so the shipped
/// module is unchanged. Driven by `examples/gsreplay.mjs`.
#[cfg(all(target_arch = "wasm32", gs_replay_wasm))]
mod wasm {
    use super::*;

    struct R {
        gs: Gs,
        dump: Vec<u8>,
        pos: usize,
        out: Vec<u8>,
        all: u64,
        last: u64,
    }
    static mut R: Option<R> = None;

    #[allow(static_mut_refs)]
    fn r() -> &'static mut R {
        unsafe { R.as_mut().unwrap() }
    }

    /// Take ownership of `len` bytes at `ptr` (allocated with `ps2_alloc`) as the recording.
    /// # Safety
    /// `ptr` must come from `ps2_alloc(len)` and be filled.
    #[no_mangle]
    pub unsafe extern "C" fn gsr_init(ptr: *mut u8, len: usize) {
        let dump = Vec::from_raw_parts(ptr, len, len.max(1));
        R = Some(R { gs: Gs::new(), dump, pos: 0, out: Vec::new(), all: FNV0, last: 0 });
    }

    /// Replay up to `n` frames; returns the number displayed.
    #[no_mangle]
    pub extern "C" fn gsr_run(n: u32) -> u32 {
        let r = r();
        let mut k = 0;
        while k < n {
            let Some((w, h)) = replay_frame(&mut r.gs, &r.dump, &mut r.pos, &mut r.out) else { break };
            r.last = fb_hash(w, h, &r.out);
            r.all = fnv(r.all, &r.last.to_le_bytes());
            k += 1;
        }
        k
    }

    /// 0: all-frames hash, 1: last frame hash, 2: VRAM hash (each as two 32-bit halves: 2i, 2i+1).
    #[no_mangle]
    pub extern "C" fn gsr_hash(i: u32) -> u32 {
        let r = r();
        let v = match i / 2 {
            0 => r.all,
            1 => r.last,
            _ => {
                let vb: Vec<u8> = r.gs.vram_words().iter().flat_map(|w| w.to_le_bytes()).collect();
                fnv(FNV0, &vb)
            }
        };
        (v >> (32 * (i & 1))) as u32
    }
}
