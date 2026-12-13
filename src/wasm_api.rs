//! Plain C ABI exported to JavaScript (no wasm-bindgen).
//! JS passes buffers by calling `ps2_alloc`, copying into wasm memory, then the loader.

use std::sync::Mutex;

use crate::system::System;

static SYS: Mutex<Option<System>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut System) -> R) -> R {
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
