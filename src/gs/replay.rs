//! Replay of GS command recordings (`Gs::rec`, written by `bios --gsdump`), shared by the native
//! `gsreplay` example and an optional WASM benchmark export (see the bottom of this file).
#![allow(unexpected_cfgs)]

use super::{Gs, REC_FRAME, REC_GIF, REC_PRIV, REC_SNAP};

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
            REC_SNAP => {
                let len = u32::from_le_bytes(dump[p + 1..p + 5].try_into().unwrap()) as usize;
                gs.restore_snapshot(&dump[p + 5..p + 5 + len]);
                *pos = p + 5 + len;
            }
            REC_FRAME => {
                *pos = p + 1;
                // Every displayed frame follows a vertical blank start (CSR.FIELD toggle,
                // needed by interlaced display weaving).
                gs.on_vblank(true);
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
        /// Second instance recording WebGPU commands (web/gputest.js).
        g2: Gs,
        pos2: usize,
        out2: Vec<u8>,
        size: (u32, u32),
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
        let mut g2 = Gs::new();
        g2.set_gpu(true);
        R = Some(R { gs: Gs::new(), dump, pos: 0, out: Vec::new(), all: FNV0, last: 0, g2, pos2: 0, out2: Vec::new(), size: (0, 0) });
    }

    /// Replay up to `n` frames; returns the number displayed.
    #[no_mangle]
    pub extern "C" fn gsr_run(n: u32) -> u32 {
        let r = r();
        let mut k = 0;
        while k < n {
            let Some((w, h)) = replay_frame(&mut r.gs, &r.dump, &mut r.pos, &mut r.out) else { break };
            r.size = (w, h);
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

    // ---- second instance recording WebGPU commands (web/gputest.js) ----

    /// Replay up to `n` frames on the GPU instance (call gsr2_pkg / submit / gsr2_consumed
    /// after each); returns the number displayed.
    #[no_mangle]
    pub extern "C" fn gsr2_run(n: u32) -> u32 {
        let r = r();
        let mut k = 0;
        while k < n {
            if replay_frame(&mut r.g2, &r.dump, &mut r.pos2, &mut r.out2).is_none() {
                break;
            }
            r.g2.readback_done();
            k += 1;
        }
        k
    }
    /// Copy the software instance's VRAM and CLUT into the GPU instance (uploaded with the
    /// next package), so later differences are only those of the following frames.
    #[no_mangle]
    pub extern "C" fn gsr2_resync() {
        let r = r();
        let v = r.gs.vram_words().to_vec();
        r.g2.vram_mut().copy_from_slice(&v);
        let c = *r.gs.clut_words();
        *r.g2.clut_words() = c;
        r.g2.gpu.as_mut().unwrap().need_sync = true;
    }
    #[no_mangle]
    pub extern "C" fn gsr2_pkg() -> *const u32 {
        let r = r();
        r.g2.gpu_flush();
        r.g2.gpu.as_mut().unwrap().package()
    }
    #[no_mangle]
    pub extern "C" fn gsr2_consumed() {
        r().g2.gpu.as_mut().unwrap().consumed();
    }
    #[no_mangle]
    pub extern "C" fn gsr2_vram_ptr() -> *mut u32 {
        r().g2.vram_mut().as_mut_ptr()
    }
    #[no_mangle]
    pub extern "C" fn gsr2_clut_ptr() -> *mut u16 {
        r().g2.clut_words().as_mut_ptr()
    }
    #[no_mangle]
    pub extern "C" fn gsr2_stat(i: u32) -> f64 {
        r().g2.gpu.as_ref().unwrap().stats[i as usize] as f64
    }
    /// Software instance: VRAM, last displayed picture (RGBA8) and its size.
    #[no_mangle]
    pub extern "C" fn gsr_vram_ptr() -> *const u32 {
        r().gs.vram_words().as_ptr()
    }
    #[no_mangle]
    pub extern "C" fn gsr_out_ptr() -> *const u8 {
        r().out.as_ptr()
    }
    #[no_mangle]
    pub extern "C" fn gsr_out_size() -> u32 {
        let (w, h) = r().size;
        w | (h << 16)
    }
}
