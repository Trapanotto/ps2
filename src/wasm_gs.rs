//! Split GS over two wasm instances (see `gs::stream`): exports for the emulation instance
//! (`ps2_gs_*`, front end; the host collects the stream and answers download requests) and for
//! a second instance of the same module in the GS worker (`gsb_*`, back end). Driven by
//! web/worker.js, web/gs-worker.js and tools/gs-thread-test.mjs. No imports: everything
//! blocking happens in the host between calls.

use std::sync::Mutex;

use crate::gs::stream::GsBack;
use crate::wasm_api::with;

// ---- emulation instance: front end ------------------------------------------------------

/// 1: make the GS a front end (call right after `ps2_init`; survives `ps2_load_bios`, the back
/// end is reset through the stream); 0: self-contained GS again (also only right after init).
#[no_mangle]
pub extern "C" fn ps2_gs_remote(on: u32) {
    with(|s| {
        if on != 0 {
            s.bus.gs.set_remote(None);
        } else {
            s.bus.gs.clear_remote();
        }
    })
}

#[no_mangle]
pub extern "C" fn ps2_gs_is_remote() -> u32 {
    with(|s| s.bus.gs.is_remote() as u32)
}

/// Stream bytes produced since the last `ps2_gs_out_clear` (pointer valid until the next call
/// into the core).
#[no_mangle]
pub extern "C" fn ps2_gs_out_ptr() -> *const u8 {
    with(|s| s.bus.gs.remote_out().as_ptr())
}

#[no_mangle]
pub extern "C" fn ps2_gs_out_len() -> usize {
    with(|s| s.bus.gs.remote_out().len())
}

#[no_mangle]
pub extern "C" fn ps2_gs_out_clear() {
    with(|s| s.bus.gs.remote_out_clear())
}

/// 1 if `ps2_run_frame` returned early because a local->host transfer needs the back end's
/// data: send the stream (it ends with a download request), deliver the answer with
/// `ps2_gs_deliver`, then call `ps2_run_frame` again.
#[no_mangle]
pub extern "C" fn ps2_gs_waiting() -> u32 {
    with(|s| s.bus.gs.remote_waiting() as u32)
}

/// The back end's answer (`gsb_dl_*`): `len` bytes (whole u64 words) at `ptr`.
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ps2_gs_deliver(ptr: *const u8, len: usize) {
    let b = std::slice::from_raw_parts(ptr, len);
    let d: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    with(|s| s.bus.gs.remote_deliver(d))
}

/// Front-end counters: 0 stream bytes, 1 downloads (sync points), 2 host yields, 3 frames.
#[no_mangle]
pub extern "C" fn ps2_gs_stat(i: u32) -> f64 {
    with(|s| {
        let Some(st) = s.bus.gs.remote_stats() else { return 0.0 };
        (match i {
            0 => st.bytes + s.bus.gs.remote_out().len() as u64,
            1 => st.downloads,
            2 => st.yields,
            3 => st.frames,
            _ => 0,
        }) as f64
    })
}

// ---- GS instance: back end ------------------------------------------------------------------

static BACK: Mutex<Option<GsBack>> = Mutex::new(None);

fn back<R>(f: impl FnOnce(&mut GsBack) -> R) -> R {
    let mut g = BACK.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(GsBack::new))
}

/// (Re)create the back end (software renderer, power-on state).
#[no_mangle]
pub extern "C" fn gsb_init() {
    *BACK.lock().unwrap_or_else(|e| e.into_inner()) = Some(GsBack::new());
}

/// Room for `n` stream bytes; copy them there before the next call, then `gsb_run`.
#[no_mangle]
pub extern "C" fn gsb_input(n: usize) -> *mut u8 {
    back(|b| b.input(n).as_mut_ptr())
}

/// Process the stream: 0 all complete records done, 1 frame composed, 2 download request
/// (answer: `gsb_dl_*`), 3 WebGPU readback needed (as with `ps2_gpu_pkg` flag 2). Call again
/// after handling 1..3.
#[no_mangle]
pub extern "C" fn gsb_run() -> u32 {
    back(|b| b.run())
}

/// Bytes received but not processed (incomplete record).
#[no_mangle]
pub extern "C" fn gsb_pending() -> usize {
    back(|b| b.pending())
}

#[no_mangle]
pub extern "C" fn gsb_frames() -> f64 {
    back(|b| b.frames as f64)
}

/// Last composed picture (software renderer): RGBA8, width x height.
#[no_mangle]
pub extern "C" fn gsb_fb_ptr() -> *const u8 {
    back(|b| b.fb.as_ptr())
}

#[no_mangle]
pub extern "C" fn gsb_fb_width() -> u32 {
    back(|b| b.fb_size.0)
}

#[no_mangle]
pub extern "C" fn gsb_fb_height() -> u32 {
    back(|b| b.fb_size.1)
}

/// Low (0) / high (1) half of the last picture's hash (`gs::replay::fb_hash`, same as
/// `ps2_jit_hash(2 / 3)` of a self-contained GS).
#[no_mangle]
pub extern "C" fn gsb_hash(i: u32) -> u32 {
    back(|b| {
        let h = crate::gs::replay::fb_hash(b.fb_size.0, b.fb_size.1, &b.fb);
        (h >> (32 * (i & 1))) as u32
    })
}

/// Answer to a download request: the packed local->host data (`gsb_dl_len` bytes).
#[no_mangle]
pub extern "C" fn gsb_dl_ptr() -> *const u64 {
    back(|b| b.download().as_ptr())
}

#[no_mangle]
pub extern "C" fn gsb_dl_len() -> usize {
    back(|b| b.download().len() * 8)
}

/// WebGPU recorder in the back end (same contract as `ps2_gpu_enable` / `_pkg` / `_consumed` /
/// `_readback_done` / `_vram_ptr` / `_clut_ptr` / `_stat`).
#[no_mangle]
pub extern "C" fn gsb_gpu_enable(on: u32) {
    back(|b| b.gs.set_gpu(on != 0))
}

#[no_mangle]
pub extern "C" fn gsb_gpu_mode() -> u32 {
    back(|b| b.gs.gpu_mode() as u32)
}

#[no_mangle]
pub extern "C" fn gsb_gpu_pkg() -> *const u32 {
    back(|b| {
        b.gs.gpu_flush();
        b.gs.gpu.as_mut().map_or(std::ptr::null(), |g| g.package())
    })
}

#[no_mangle]
pub extern "C" fn gsb_gpu_consumed() {
    back(|b| {
        if let Some(g) = &mut b.gs.gpu {
            g.consumed();
        }
    })
}

#[no_mangle]
pub extern "C" fn gsb_gpu_readback_done() {
    back(|b| b.gs.readback_done())
}

#[no_mangle]
pub extern "C" fn gsb_vram_ptr() -> *mut u32 {
    back(|b| b.gs.vram_mut().as_mut_ptr())
}

#[no_mangle]
pub extern "C" fn gsb_clut_ptr() -> *mut u16 {
    back(|b| b.gs.clut_words().as_mut_ptr())
}

#[no_mangle]
pub extern "C" fn gsb_gpu_stat(i: u32) -> f64 {
    back(|b| b.gs.gpu.as_ref().map_or(0.0, |g| g.stats.get(i as usize).copied().unwrap_or(0) as f64))
}
