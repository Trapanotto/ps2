//! Plain C ABI exported to JavaScript (no wasm-bindgen).
//! JS passes buffers by calling `ps2_alloc`, copying into wasm memory, then the loader.

use std::sync::Mutex;

use crate::system::System;

static SYS: Mutex<Option<System>> = Mutex::new(None);

pub(crate) fn with<R>(f: impl FnOnce(&mut System) -> R) -> R {
    let mut g = SYS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(System::new))
}

/// (Re)create the machine.
#[no_mangle]
pub extern "C" fn ps2_init() {
    *SYS.lock().unwrap_or_else(|e| e.into_inner()) = Some(System::new());
}

#[no_mangle]
pub extern "C" fn ps2_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr`/`len` must come from `ps2_alloc(len)`.
#[no_mangle]
pub unsafe extern "C" fn ps2_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len.max(1)));
}

/// Returns 0 on success, -1 on error (message is appended to the TTY buffer).
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ps2_load_elf(ptr: *const u8, len: usize) -> i32 {
    let data = std::slice::from_raw_parts(ptr, len);
    with(|s| match s.load_elf(data) {
        Ok(()) => 0,
        Err(e) => {
            s.bus.tty.extend_from_slice(format!("[elf] {e}\n").as_bytes());
            -1
        }
    })
}

/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ps2_load_bios(ptr: *const u8, len: usize) {
    let data = std::slice::from_raw_parts(ptr, len);
    with(|s| s.boot_bios(data));
}

#[no_mangle]
pub extern "C" fn ps2_run_frame() {
    with(|s| s.run_frame());
}

/// RGBA8 pixels, `width * height * 4` bytes. Re-read after every frame.
#[no_mangle]
pub extern "C" fn ps2_fb_ptr() -> *const u8 {
    with(|s| s.fb.as_ptr())
}

#[no_mangle]
pub extern "C" fn ps2_fb_width() -> u32 {
    with(|s| s.fb_width)
}

#[no_mangle]
pub extern "C" fn ps2_fb_height() -> u32 {
    with(|s| s.fb_height)
}

/// Active-high DualShock button bits (bit0 Select, 3 Start, 4 Up, 5 Right, 6 Down, 7 Left,
/// 8 L2, 9 R2, 10 L1, 11 R1, 12 Triangle, 13 Circle, 14 Cross, 15 Square).
#[no_mangle]
pub extern "C" fn ps2_set_pad(buttons: u32) {
    with(|s| s.bus.pad_buttons = buttons as u16);
}

/// DualShock analog sticks of pad 0 (each 0..255, 128 = centre). Only used in analog mode.
#[no_mangle]
pub extern "C" fn ps2_set_pad_analog(lx: u32, ly: u32, rx: u32, ry: u32) {
    with(|s| s.bus.iop.sio2.set_analog(lx as u8, ly as u8, rx as u8, ry as u8));
}

/// Connect (1) or disconnect (0) the controller on port 0 / 1 (port 0 is connected by default).
#[no_mangle]
pub extern "C" fn ps2_pad_connect(port: u32, on: u32) {
    with(|s| {
        if let Some(p) = s.bus.iop.sio2.pads.get_mut(port as usize) {
            p.connected = on != 0;
        }
    });
}

/// Motor state requested by the game for the pad on `port`: bit 0..7 small motor (0 / 255),
/// bit 8..15 large motor (0..255).
#[no_mangle]
pub extern "C" fn ps2_pad_rumble(port: u32) -> u32 {
    with(|s| s.bus.iop.sio2.pads.get(port as usize).map_or(0, |p| p.rumble[0] as u32 | (p.rumble[1] as u32) << 8))
}

// ---- memory cards (see iop/mcd.rs). Slot 0 / 1. -------------------------------------------

/// Insert a card made from an image (raw `.ps2`, 8,650,752 bytes, or a bare 8 MiB image).
/// Returns 0, or -1 if the image is not a card image.
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ps2_mc_insert(slot: u32, ptr: *const u8, len: usize) -> i32 {
    let data = std::slice::from_raw_parts(ptr, len);
    with(|s| match (s.bus.iop.sio2.cards.get_mut(slot as usize), crate::iop::mcd::MemCard::from_image(data)) {
        (Some(c), Some(card)) => {
            *c = Some(Box::new(card));
            0
        }
        _ => -1,
    })
}

/// Insert a new card: formatted (1) or blank / unformatted (0).
#[no_mangle]
pub extern "C" fn ps2_mc_new(slot: u32, formatted: u32) {
    with(|s| {
        if let Some(c) = s.bus.iop.sio2.cards.get_mut(slot as usize) {
            *c = Some(Box::new(if formatted != 0 {
                crate::iop::mcd::MemCard::new_formatted()
            } else {
                crate::iop::mcd::MemCard::new_blank()
            }));
        }
    });
}

#[no_mangle]
pub extern "C" fn ps2_mc_eject(slot: u32) {
    with(|s| {
        if let Some(c) = s.bus.iop.sio2.cards.get_mut(slot as usize) {
            *c = None;
        }
    });
}

#[no_mangle]
pub extern "C" fn ps2_mc_present(slot: u32) -> u32 {
    with(|s| s.bus.iop.sio2.cards.get(slot as usize).is_some_and(|c| c.is_some()) as u32)
}

/// Pointer to the raw card image (`ps2_mc_size` bytes); valid until the card is replaced or the
/// machine is re-created. Null if the slot is empty.
#[no_mangle]
pub extern "C" fn ps2_mc_ptr(slot: u32) -> *const u8 {
    with(|s| s.bus.iop.sio2.cards.get(slot as usize).and_then(|c| c.as_ref()).map_or(std::ptr::null(), |c| c.raw.as_ptr()))
}

#[no_mangle]
pub extern "C" fn ps2_mc_size(slot: u32) -> usize {
    with(|s| s.bus.iop.sio2.cards.get(slot as usize).and_then(|c| c.as_ref()).map_or(0, |c| c.raw.len()))
}

/// 1 if the card was written since the last `ps2_mc_clear_dirty`.
#[no_mangle]
pub extern "C" fn ps2_mc_dirty(slot: u32) -> u32 {
    with(|s| s.bus.iop.sio2.cards.get(slot as usize).and_then(|c| c.as_ref()).is_some_and(|c| c.dirty) as u32)
}

/// Modification counter (wraps); changes with every erase / write.
#[no_mangle]
pub extern "C" fn ps2_mc_generation(slot: u32) -> u32 {
    with(|s| s.bus.iop.sio2.cards.get(slot as usize).and_then(|c| c.as_ref()).map_or(0, |c| c.generation))
}

/// Bitmap (one bit per 528-byte page, 2048 bytes) of the pages changed since the last clear.
#[no_mangle]
pub extern "C" fn ps2_mc_dirty_pages_ptr(slot: u32) -> *const u8 {
    with(|s| s.bus.iop.sio2.cards.get(slot as usize).and_then(|c| c.as_ref()).map_or(std::ptr::null(), |c| c.dirty_bits.as_ptr()))
}

#[no_mangle]
pub extern "C" fn ps2_mc_clear_dirty(slot: u32) {
    with(|s| {
        if let Some(Some(c)) = s.bus.iop.sio2.cards.get_mut(slot as usize) {
            c.clear_dirty();
        }
    });
}

#[no_mangle]
pub extern "C" fn ps2_tty_ptr() -> *const u8 {
    with(|s| s.bus.tty.as_ptr())
}

#[no_mangle]
pub extern "C" fn ps2_tty_len() -> usize {
    with(|s| s.bus.tty.len())
}

#[no_mangle]
pub extern "C" fn ps2_tty_clear() {
    with(|s| s.bus.tty.clear());
}

#[no_mangle]
pub extern "C" fn ps2_pc() -> u32 {
    with(|s| s.ee.pc)
}

/// Low 32 bits of GPR `i`.
#[no_mangle]
pub extern "C" fn ps2_gpr(i: u32) -> u32 {
    with(|s| s.ee.gpr[(i & 31) as usize] as u32)
}

/// Elapsed EE cycles (as f64 so JS gets a Number).
#[no_mangle]
pub extern "C" fn ps2_cycles() -> f64 {
    with(|s| s.bus.sched.now() as f64)
}

#[no_mangle]
pub extern "C" fn ps2_halted() -> i32 {
    with(|s| s.ee.halted as i32)
}

/// Text printed by IOP modules (BIOS boot only).
#[no_mangle]
pub extern "C" fn ps2_iop_tty_ptr() -> *const u8 {
    with(|s| s.bus.iop.tty.as_ptr())
}

#[no_mangle]
pub extern "C" fn ps2_iop_tty_len() -> usize {
    with(|s| s.bus.iop.tty.len())
}

#[no_mangle]
pub extern "C" fn ps2_iop_tty_clear() {
    with(|s| s.bus.iop.tty.clear());
}

#[no_mangle]
pub extern "C" fn ps2_iop_pc() -> u32 {
    with(|s| s.iop.pc)
}

// ---- WebGPU renderer (see src/gs/gpu.rs and web/gpu.js) ----

/// 1: record GPU commands instead of rasterising (the next package asks for a full VRAM/CLUT
/// upload), 0: back to the software renderer (the caller must first have copied the GPU VRAM
/// and current CLUT slot into `ps2_gpu_vram_ptr` / `ps2_gpu_clut_ptr`).
#[no_mangle]
pub extern "C" fn ps2_gpu_enable(on: u32) {
    with(|s| s.bus.gs.set_gpu(on != 0));
}

#[no_mangle]
pub extern "C" fn ps2_gpu_mode() -> u32 {
    with(|s| s.bus.gs.gpu_mode() as u32)
}

/// Close everything recorded so far and return the package header (0 in software mode).
#[no_mangle]
pub extern "C" fn ps2_gpu_pkg() -> *const u32 {
    with(|s| {
        s.bus.gs.gpu_flush();
        s.bus.gs.gpu.as_mut().map_or(std::ptr::null(), |g| g.package())
    })
}

/// The package returned by `ps2_gpu_pkg` was submitted.
#[no_mangle]
pub extern "C" fn ps2_gpu_consumed() {
    with(|s| {
        if let Some(g) = &mut s.bus.gs.gpu {
            g.consumed();
        }
    });
}

/// The readback requested in the package was copied into `ps2_gpu_vram_ptr`; the next
/// `ps2_run_frame` continues the interrupted frame.
#[no_mangle]
pub extern "C" fn ps2_gpu_readback_done() {
    with(|s| s.bus.gs.readback_done());
}

#[no_mangle]
pub extern "C" fn ps2_gpu_vram_ptr() -> *mut u32 {
    with(|s| s.bus.gs.vram_mut().as_mut_ptr())
}

/// CPU-side CLUT buffer (512 x u16).
#[no_mangle]
pub extern "C" fn ps2_gpu_clut_ptr() -> *mut u16 {
    with(|s| s.bus.gs.clut_words().as_mut_ptr())
}

/// EE main RAM (debugging: `ps2Debug.peek` in the frontend).
#[no_mangle]
pub extern "C" fn ps2_ram_ptr() -> *const u8 {
    with(|s| s.bus.ram.as_ptr())
}

/// Recorder statistics counter `i` (see `gs::gpu::GST_*`), cumulative.
#[no_mangle]
pub extern "C" fn ps2_gpu_stat(i: u32) -> f64 {
    with(|s| s.bus.gs.gpu.as_ref().map_or(0.0, |g| g.stats.get(i as usize).copied().unwrap_or(0) as f64))
}

// ---- EE JIT ---------------------------------------------------------------------------------

/// Switch JIT execution of EE code on (1) or off (0; also drops compiled code).
#[no_mangle]
pub extern "C" fn ps2_jit_enable(on: i32) {
    with(|s| {
        s.ee.jit.enabled = on != 0;
        if on == 0 {
            s.ee.jit.flush();
        }
        // The VU1 recompiler follows the global switch (`ps2_jit_config` key 7 alone).
        s.bus.vu1.jit.enabled = on != 0;
        if on == 0 {
            s.bus.vu1.jit.flush();
        }
    });
}

/// JIT tuning (benchmarks): `key` 0 = hit threshold before a block seeds a region,
/// 1 = regions per compiled module, 2 = plans stop at blocks other regions cover (0/1),
/// 3 = name region functions after their seed pc (profiling), 4 = count transitions in
/// generated code (`emit::COUNTERS`, profiling), 5 = record chain-end reasons (stats 32..63),
/// 6 = KiB of generated code compiled per frame at most (0: unlimited), 7 = VU1 recompiler
/// on / off (off drops its code), 8 = VU1 runs of an entry before it is compiled, 9 = inline
/// MMI / SA / plain COP0 moves (0: helper calls; applies to code compiled afterwards), 10 = float
/// mode: 0 fast (default), 1 accurate (`System::set_float_accurate`; drops compiled code; also
/// the mode of the machines the fuzzers, the float table aside, and `ps2_vu1_bench` build).
#[no_mangle]
pub extern "C" fn ps2_jit_config(key: u32, value: u32) {
    with(|s| {
        match key {
            7 => {
                s.bus.vu1.jit.enabled = value != 0;
                if value == 0 {
                    s.bus.vu1.jit.flush();
                }
                return;
            }
            10 => {
                s.set_float_accurate(value != 0);
                crate::vu::jit::fuzz::FLOAT_ACCURATE.store(value != 0, core::sync::atomic::Ordering::Relaxed);
                return;
            }
            8 => {
                s.bus.vu1.jit.threshold = value.max(1);
                return;
            }
            _ => {}
        }
        let j = &mut s.ee.jit;
        match key {
            0 => j.threshold = value.clamp(1, 60000) as u16,
            1 => j.batch = value.max(1) as usize,
            2 => j.share = value != 0,
            3 => j.names = value != 0,
            4 => crate::ee::jit::emit::COUNT.store(value != 0, core::sync::atomic::Ordering::Relaxed),
            5 => crate::ee::jit::emit::REASONS.store(value != 0, core::sync::atomic::Ordering::Relaxed),
            6 => j.frame_budget = value as usize * 1024,
            9 => crate::ee::jit::emit::MMI_INLINE.store(value != 0, core::sync::atomic::Ordering::Relaxed),
            _ => {}
        }
    });
}

/// JIT counter `i`: 0 modules, 1 regions, 2 blocks, 3 instructions, 4 wasm bytes,
/// 5 compile failures, 6 region calls, 7 resumes, 8 invalidated blocks, 9 freed regions,
/// 10 flushes, 11 live regions, 12..17 exits by kind, 18 guest cycles in compiled code,
/// 19..23 interpreted chain cycles by reason (see `JitStats::interp`), 24..26 block-boundary
/// exits by next pc (`JitStats::next`), 27 region-to-region chaining calls, 28 `Ee::run` calls,
/// 29 idle skips, 30 polling-loop skips, 31 single steps, 32..63 exits by
/// reason (`JitStats::reasons`).
#[no_mangle]
pub extern "C" fn ps2_jit_stat(i: u32) -> f64 {
    with(|s| {
        let t = &s.ee.jit.stats;
        let v = match i {
            0 => t.modules,
            1 => t.regions,
            2 => t.blocks,
            3 => t.instrs,
            4 => t.wasm_bytes,
            5 => t.compile_fail,
            6 => t.calls,
            7 => t.resumes,
            8 => t.invalidated,
            9 => t.freed,
            10 => t.flushes,
            11 => t.live_regions,
            12..=17 => t.exits[i as usize - 12],
            18 => t.cycles,
            19..=23 => t.interp[i as usize - 19],
            24..=26 => t.next[i as usize - 24],
            32..=63 => t.reasons[i as usize - 32],
            27 => t.hops,
            28 => s.ee.stats.runs,
            29 => s.ee.stats.idle_skips,
            30 => s.ee.stats.loop_skips,
            31 => s.ee.stats.stepped,
            64 => t.rechecks,
            65..=72 => crate::ee::jit::emit::COUNTERS[i as usize - 65].load(core::sync::atomic::Ordering::Relaxed),
            _ => 0,
        };
        v as f64
    })
}

static JIT_MSG: Mutex<String> = Mutex::new(String::new());

/// Differential JIT fuzz (`ee::jit::fuzz`): `rounds` random programs of `cycles` EE cycles
/// each, interpreter vs JIT. `broken` bit 0 mistranslates XOR, bit 2 VMADD, bits 8..15 one
/// MMI case (`emit::BREAK_MMI`) on purpose (the fuzzer must notice). Returns the number of
/// failing programs; `ps2_jit_msg_*` describes the first one and the JIT activity.
#[no_mangle]
pub extern "C" fn ps2_jit_fuzz(seed: u32, rounds: u32, cycles: u32, broken: i32) -> u32 {
    use core::sync::atomic::Ordering;
    crate::ee::jit::emit::BREAK_XOR.store(broken & 1 != 0, Ordering::Relaxed);
    crate::ee::jit::emit::BREAK_COP2.store(broken & 4 != 0, Ordering::Relaxed);
    crate::ee::jit::emit::BREAK_MMI.store((broken as u32 >> 8) & 0xFF, Ordering::Relaxed);
    let r = crate::ee::jit::fuzz::run_opts(seed as u64 | (seed as u64) << 32, rounds, cycles as u64, broken & 2 != 0);
    crate::ee::jit::emit::BREAK_XOR.store(false, Ordering::Relaxed);
    crate::ee::jit::emit::BREAK_COP2.store(false, Ordering::Relaxed);
    crate::ee::jit::emit::BREAK_MMI.store(0, Ordering::Relaxed);
    *JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()) = format!(
        "{} rounds, {} failing | region calls {} resumes {} regions {} exits {:?} | runs while probing {} probe skips {} | TLB exceptions {} | MMI/SA instructions {} ({} distinct encodings) | {}",
        r.rounds, r.failures, r.calls, r.resumes, r.regions, r.exits, r.probing, r.loop_skips, r.tlb_faults, r.mmi_ops, r.mmi_kinds, r.first
    );
    r.failures
}

/// VU1 recompiler counter `i` (`vu::jit::VuJitStats`): 0 enabled, 1 runs, 2 region calls,
/// 3 pairs in compiled code, 4 pairs interpreted in JIT runs, 5 compiles, 6 compile
/// failures, 7 wasm bytes, 8 invalidated, 9 re-validated, 10 live regions, 11 cap exits,
/// 12 runs left to the interpreter.
#[no_mangle]
pub extern "C" fn ps2_vu1_jit_stat(i: u32) -> f64 {
    with(|s| {
        let j = &s.bus.vu1.jit;
        let t = &j.stats;
        (match i {
            0 => j.enabled as u64,
            1 => t.runs,
            2 => t.calls,
            3 => t.pairs_jit,
            4 => t.pairs_interp,
            5 => t.compiles,
            6 => t.compile_fail,
            7 => t.wasm_bytes,
            8 => t.invalidated,
            9 => t.revalidated,
            10 => t.live,
            11 => t.cap_exits,
            12 => t.bypass,
            _ => 0,
        }) as f64
    })
}

/// Differential VU1 recompiler fuzz (`vu::jit::fuzz`): `rounds` random micro programs, `runs`
/// VU1 runs each, interpreter vs JIT. `broken` sets `vu::jit::emit::BREAK` (deliberate
/// mistranslations the fuzzer must notice). Returns the number of failing programs;
/// `ps2_jit_msg_*` describes the first one and the JIT activity.
#[no_mangle]
pub extern "C" fn ps2_vu1_jit_fuzz(seed: u32, rounds: u32, runs: u32, broken: u32) -> u32 {
    use core::sync::atomic::Ordering;
    crate::vu::jit::emit::BREAK.store(broken, Ordering::Relaxed);
    let r = crate::vu::jit::fuzz::run_opts(seed as u64 | (seed as u64) << 32, rounds, runs, true);
    crate::vu::jit::emit::BREAK.store(0, Ordering::Relaxed);
    *JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()) = format!(
        "{} rounds, {} failing | VU1 runs {} region calls {} pairs jit {} interp {} | compiles {} revalidated {} cap exits {} xgkicks {} | {}",
        r.rounds, r.failures, r.runs, r.calls, r.pairs_jit, r.pairs_interp, r.compiles, r.revalidated, r.caps, r.xgkicks, r.first
    );
    r.failures
}

/// Hand-written VU1 programs (transform / clip / perspective / XGKICK loop, lighting),
/// `runs` runs each, interpreter vs JIT. Returns the number of differing runs; the message
/// holds both state hashes.
#[no_mangle]
pub extern "C" fn ps2_vu1_jit_selftest(runs: u32) -> u32 {
    let (a, b, f, m) = crate::vu::jit::fuzz::selftest(runs);
    *JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()) = format!("interp {a:016x} jit {b:016x} failing {f} |{m}");
    f
}

/// PS2 float rule table (`vu::jit::ftable`) on every path: EE interpreter, block
/// interpreter, EE JIT, VU1 interpreter, VU1 JIT. Returns the number of failing checks; the
/// message holds the counts and the first failures.
#[no_mangle]
pub extern "C" fn ps2_float_table(accurate: u32) -> u32 {
    let r = crate::vu::jit::ftable::run(accurate != 0);
    *JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()) = format!(
        "{} checks, {} failing | EE JIT region calls {} | VU1 JIT pairs {} | {}",
        r.checks, r.failures, r.ee_jit_calls, r.vu1_jit_pairs, r.first
    );
    r.failures
}

/// VU1 benchmark: `runs` runs of a transform loop over `verts` vertices with the recompiler
/// on (`jit` 1) or off. Returns the number of instruction pairs executed; the message holds
/// the resulting state hash.
#[no_mangle]
pub extern "C" fn ps2_vu1_bench(verts: u32, runs: u32, jit: i32) -> f64 {
    let (pairs, h) = crate::vu::jit::fuzz::bench(verts, runs, jit != 0);
    *JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()) = format!("{h:016x}");
    pairs as f64
}

/// Diagnostics: `on` != 0 starts recording exits to pcs without a region; 0 writes the
/// top `n` into the message (`ps2_jit_msg_*`).
#[no_mangle]
pub extern "C" fn ps2_jit_diag(on: i32, n: u32) {
    with(|s| {
        if on != 0 {
            s.ee.jit.diag = true;
        } else {
            *JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()) = s.ee.jit.none_report(&s.ee, n as usize);
        }
    })
}

#[no_mangle]
pub extern "C" fn ps2_jit_msg_ptr() -> *const u8 {
    JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()).as_ptr()
}

#[no_mangle]
pub extern "C" fn ps2_jit_msg_len() -> usize {
    JIT_MSG.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Verification hashes, as two u32 halves: `which` 0/1 = low/high of `System::state_hash`,
/// 2/3 = low/high of the frame-buffer hash (`gs::replay::fb_hash`, same as `bios --fbhash`).
#[no_mangle]
pub extern "C" fn ps2_jit_hash(which: u32) -> u32 {
    with(|s| {
        let h = if which < 2 {
            s.state_hash()
        } else {
            let (w, hgt) = (s.fb_width, s.fb_height);
            crate::gs::replay::fb_hash(w, hgt, &s.fb)
        };
        (h >> (32 * (which & 1))) as u32
    })
}

// ---- Disc images ---------------------------------------------------------------------
//
// The image stays in the host (a `File` in the worker); the core reads blocks through the
// import `env.disc_read` (see `disc::HostSource`). Sequence: `ps2_disc_probe` with the first
// bytes and the file size, then `ps2_disc_insert`. Messages and the description of the
// inserted disc are in `ps2_disc_msg_*`.

static DISC_MSG: Mutex<String> = Mutex::new(String::new());
static DISC_PROBE: Mutex<Option<(crate::disc::Layout, u64)>> = Mutex::new(None);

fn disc_msg(s: String) {
    *DISC_MSG.lock().unwrap_or_else(|e| e.into_inner()) = s;
}

/// Detects the image format from its first bytes (`disc::PROBE_BYTES` or the whole file if
/// smaller) and the file size. Returns the block size the host must use for `disc_read`
/// (2048, or 2352 for raw images), or 0 if the image is not usable (message in
/// `ps2_disc_msg_*`).
/// # Safety
/// `ptr` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ps2_disc_probe(ptr: *const u8, len: usize, size_lo: u32, size_hi: u32) -> u32 {
    let head = std::slice::from_raw_parts(ptr, len);
    let size = size_lo as u64 | (size_hi as u64) << 32;
    match crate::disc::probe_layout(head, size) {
        Ok(layout) => {
            let sectors = crate::disc::sector_count(layout, size);
            *DISC_PROBE.lock().unwrap_or_else(|e| e.into_inner()) = Some((layout, sectors));
            disc_msg(String::new());
            layout.block as u32
        }
        Err(e) => {
            *DISC_PROBE.lock().unwrap_or_else(|e| e.into_inner()) = None;
            disc_msg(e);
            0
        }
    }
}

/// Inserts the probed image (closing the tray if a BIOS is running). `name` is shown in
/// messages. Returns the disc type register value; the description is in `ps2_disc_msg_*`.
/// # Safety
/// `ptr` must point to `len` readable bytes (UTF-8).
#[no_mangle]
pub unsafe extern "C" fn ps2_disc_insert(ptr: *const u8, len: usize) -> u32 {
    let name = String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned();
    let probe = *DISC_PROBE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((layout, sectors)) = probe else {
        disc_msg("Kein geprüftes Abbild".into());
        return 0;
    };
    #[cfg(target_arch = "wasm32")]
    let src: Box<dyn crate::disc::SectorSource> = Box::new(crate::disc::HostSource::new(sectors, layout));
    #[cfg(not(target_arch = "wasm32"))]
    let src: Box<dyn crate::disc::SectorSource> = {
        let _ = sectors;
        Box::new(crate::disc::MemSource(Vec::new()))
    };
    let disc = crate::disc::Disc::new(src, layout, &name);
    let t = disc.info.type_code as u32;
    disc_msg(disc.describe());
    with(|s| s.insert_disc(disc));
    t
}

/// Opens the tray and removes the disc. Returns 1 if there was one.
#[no_mangle]
pub extern "C" fn ps2_disc_eject() -> u32 {
    with(|s| s.eject_disc().is_some() as u32)
}

/// Description of the inserted disc (or empty) into `ps2_disc_msg_*`; returns its type code
/// (0 = none).
#[no_mangle]
pub extern "C" fn ps2_disc_info() -> u32 {
    with(|s| match s.disc() {
        Some(d) => {
            disc_msg(d.describe());
            d.info.type_code as u32
        }
        None => {
            disc_msg(String::new());
            0
        }
    })
}

#[no_mangle]
pub extern "C" fn ps2_disc_msg_ptr() -> *const u8 {
    DISC_MSG.lock().unwrap_or_else(|e| e.into_inner()).as_ptr()
}

#[no_mangle]
pub extern "C" fn ps2_disc_msg_len() -> usize {
    DISC_MSG.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Fast boot (skip the BIOS menu and logo, start the disc's boot file directly). Takes
/// effect at the next BIOS start.
#[no_mangle]
pub extern "C" fn ps2_fast_boot(on: u32) {
    with(|s| s.fast_boot.enabled = on != 0)
}

/// Drive timing: 0 = fast (default), 1 = closer to the real drive (seek and spin-up times).
#[no_mangle]
pub extern "C" fn ps2_cdvd_timing(accurate: u32) {
    with(|s| {
        s.bus.iop.cdvd.timing = if accurate != 0 { crate::iop::cdvd::Timing::Accurate } else { crate::iop::cdvd::Timing::Fast }
    })
}

// ---- Audio (SPU2 output, 48 kHz interleaved stereo i16) -------------------------------------

/// 1: collect the SPU2 output in a ring buffer (up to 1 s; older frames are dropped if not
/// taken), 0: stop collecting and drop what is buffered. Survives nothing: call again after
/// `ps2_init` / `ps2_load_bios` (they recreate the machine).
#[no_mangle]
pub extern "C" fn ps2_audio_enable(on: u32) {
    with(|s| {
        let a = &mut s.bus.iop.spu2.mix.audio;
        a.enabled = on != 0;
        if on == 0 {
            a.ring.clear();
        }
    });
}

/// Stereo frames waiting in the ring.
#[no_mangle]
pub extern "C" fn ps2_audio_available() -> u32 {
    with(|s| (s.bus.iop.spu2.mix.audio.ring.len() / 2) as u32)
}

/// Move up to `max` frames into the staging buffer (`ps2_audio_ptr`, 2 x i16 per frame,
/// valid until the next call). Returns the number of frames.
#[no_mangle]
pub extern "C" fn ps2_audio_take(max: u32) -> u32 {
    with(|s| s.bus.iop.spu2.mix.audio.take(max as usize) as u32)
}

#[no_mangle]
pub extern "C" fn ps2_audio_ptr() -> *const i16 {
    with(|s| s.bus.iop.spu2.mix.audio.staging.as_ptr())
}

/// Stage profiler snapshot taken by `ps2_prof_enable(1)`: frame, GS counters, VU1 JIT counters.
#[cfg(feature = "stageprof")]
static PROF_BASE: Mutex<Option<(u64, [u64; crate::gs::STAT_COUNT], crate::vu::jit::VuJitStats, crate::ee::jit::JitStats, u64, crate::ee::block::Stats, u64)>> = Mutex::new(None);

/// Stage profiler (feature `stageprof`): `on` != 0 resets and starts it, 0 stops it.
#[cfg(feature = "stageprof")]
#[no_mangle]
pub extern "C" fn ps2_prof_enable(on: u32) {
    if on != 0 {
        with(|s| *PROF_BASE.lock().unwrap_or_else(|e| e.into_inner()) = Some((s.frame, s.bus.gs.stats, s.bus.vu1.jit.stats, s.ee.jit.stats, s.bus.sched.now(), s.ee.stats, s.bus.mmu.stats.code_flushes)));
    }
    crate::sprof::enable(on != 0);
}

/// Stage profiler report (per frame since `ps2_prof_enable(1)`, plus GS and VU1 JIT counters
/// per frame) into the message buffer (`ps2_jit_msg_ptr`); returns its length.
#[cfg(feature = "stageprof")]
#[no_mangle]
pub extern "C" fn ps2_prof_text() -> usize {
    let msg = with(|s| {
        let (f0, g0, v0, e0, c0, b0, m0) = PROF_BASE.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_default();
        let f = (s.frame - f0).max(1) as f64;
        let t = &s.bus.vu1.jit.stats;
        let g = &s.bus.gs.stats;
        let pf = |a: u64, b: u64| (a - b) as f64 / f;
        let e = &s.ee.jit.stats;
        let cyc = (s.bus.sched.now() - c0).max(1) as f64;
        let pc = |a: u64, b: u64| 100.0 * (a - b) as f64 / cyc;
        let mut reasons = String::new();
        for i in 0..32 {
            if e.reasons[i] != e0.reasons[i] {
                reasons += &format!(" {i}:{:.0}", pf(e.reasons[i], e0.reasons[i]));
            }
        }
        let ee = format!(
            "  ee jit per frame: calls {:.0} cycles in jit {:.1}% interp [none {:.1} idle {:.1} probe {:.1} loop {:.1} tail {:.1}]% resumes {:.0} exits {:?} next same/other/none {:.0}/{:.0}/{:.0} regions {:.1} freed {:.1} live {} queue {} invalidated {:.1} flushes {:.2} reasons{}\n",
            pf(e.calls, e0.calls), pc(e.cycles, e0.cycles),
            pc(e.interp[0], e0.interp[0]), pc(e.interp[1], e0.interp[1]), pc(e.interp[2], e0.interp[2]), pc(e.interp[3], e0.interp[3]), pc(e.interp[4], e0.interp[4]),
            pf(e.resumes, e0.resumes), core::array::from_fn::<f64, 6, _>(|i| ((e.exits[i] - e0.exits[i]) as f64 / f).round()),
            pf(e.next[0], e0.next[0]), pf(e.next[1], e0.next[1]), pf(e.next[2], e0.next[2]),
            pf(e.regions, e0.regions), pf(e.freed, e0.freed), e.live_regions, s.ee.jit.queue_len(), pf(e.invalidated, e0.invalidated), pf(e.flushes, e0.flushes), reasons
        );
        let b = &s.ee.stats;
        let ee = format!(
            "{ee}  ee blocks per frame: decoded {:.0} revalidated {:.0} flushes {:.2} compactions {:.2} (tlb code flushes {:.2}) code stores {:.0} generic {:.0} runs {:.0} blocks {:.0} instrs {:.0} idle skips {:.0} loop skips {:.0} stepped {:.0} evictions {:.0} changed {:.0}\n",
            pf(b.decoded, b0.decoded), pf(b.revalidated, b0.revalidated), pf(b.flushes, b0.flushes), pf(b.compactions, b0.compactions),
            pf(s.bus.mmu.stats.code_flushes, m0), pf(b.code_stores, b0.code_stores), pf(b.generic, b0.generic), pf(b.runs, b0.runs),
            pf(b.blocks, b0.blocks), pf(b.instrs, b0.instrs), pf(b.idle_skips, b0.idle_skips), pf(b.loop_skips, b0.loop_skips), pf(b.stepped, b0.stepped), pf(b.evictions, b0.evictions), pf(b.changed, b0.changed)
        );
        format!(
            "{}{}  per frame: vu1 runs {:.0} (jit runs {:.0} calls {:.0} pairs jit {:.0} interp {:.0} compiles {:.2} revalidated {:.1} invalidated {:.2} bypass {:.1}) xgkicks {:.0} path1/2/3 qw {:.0}/{:.0}/{:.0} prims {:.0} vu0 runs {:.0}\n",
            crate::sprof::report(f),
            ee,
            pf(g[crate::gs::STAT_VU1_RUNS], g0[crate::gs::STAT_VU1_RUNS]),
            pf(t.runs, v0.runs),
            pf(t.calls, v0.calls),
            pf(t.pairs_jit, v0.pairs_jit),
            pf(t.pairs_interp, v0.pairs_interp),
            pf(t.compiles, v0.compiles),
            pf(t.revalidated, v0.revalidated),
            pf(t.invalidated, v0.invalidated),
            pf(t.bypass, v0.bypass),
            pf(g[crate::gs::STAT_XGKICKS], g0[crate::gs::STAT_XGKICKS]),
            pf(g[crate::gs::STAT_PATH1_QW], g0[crate::gs::STAT_PATH1_QW]),
            pf(g[crate::gs::STAT_PATH2_QW], g0[crate::gs::STAT_PATH2_QW]),
            pf(g[crate::gs::STAT_PATH3_QW], g0[crate::gs::STAT_PATH3_QW]),
            pf(g[crate::gs::STAT_PRIMS], g0[crate::gs::STAT_PRIMS]),
            pf(g[crate::gs::STAT_VU0_RUNS], g0[crate::gs::STAT_VU0_RUNS]),
        )
    });
    let mut m = JIT_MSG.lock().unwrap_or_else(|e| e.into_inner());
    *m = msg;
    m.len()
}
