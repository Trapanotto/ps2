//! Fast boot (off by default): skip the BIOS menu and the disc logo.
//!
//! The accurate path is untouched: the BIOS boots, its kernel and the IOP modules come up,
//! and OSDSYS would then show the menu, check the disc and start it through `rom0:PS2LOGO`.
//! With fast boot, the EE is stopped at the first block executed in user memory
//! (0x00100000..0x02000000), which is the entry of OSDSYS: at that point the kernel and the
//! default IOP modules (CDVDMAN, CDVDFSV, LOADFILE, ...) are running. Instead of OSDSYS the EE
//! then executes a three-instruction stub that calls the kernel's `LoadExecPS2` with the boot
//! file from SYSTEM.CNF, so the game ELF is loaded from the disc by the BIOS itself (EELOAD,
//! IOP LOADFILE, CDVDMAN reading through the emulated drive) - only the menu, the logo screen
//! and the disc check are skipped.

use crate::system::System;

/// User-space range watched for the OSDSYS entry.
pub const USER_LO: u32 = 0x0010_0000;
pub const USER_LEN: u32 = 0x01F0_0000;
/// Where the stub and the path string go: below the user ELF area, above EELOAD.
const STUB: u32 = 0x000F_FF00;
const PATH: u32 = 0x000F_FE00;
/// Kernel syscall number of LoadExecPS2.
const SYSCALL_LOAD_EXEC_PS2: u32 = 6;

#[derive(Default, Debug)]
pub struct FastBoot {
    /// Option chosen by the front end (survives `boot_bios`).
    pub enabled: bool,
    /// Waiting for the OSDSYS entry.
    pub armed: bool,
    /// Diagnostics (`examples/bios.rs --ee-break`): one-shot stop at this EE pc that prints
    /// a0..a3 and, reading a1 as argv, a0 strings to stderr.
    pub debug_break: Option<u32>,
    /// The boot file that was started (diagnostics).
    pub started: Option<String>,
}

/// Arms the trap after a BIOS reset if fast boot is on and a bootable PS2 disc is inserted.
pub fn arm(sys: &mut System) {
    sys.fast_boot.armed = false;
    sys.ee.trap_len = 0;
    if let Some(pc) = sys.fast_boot.debug_break {
        sys.ee.trap_lo = pc;
        sys.ee.trap_len = 4;
        return;
    }
    if !sys.fast_boot.enabled {
        return;
    }
    let bootable = sys.disc().is_some_and(|d| {
        matches!(d.info.type_code, crate::disc::TYPE_PS2CD | crate::disc::TYPE_PS2DVD) && d.info.boot.is_some()
    });
    if bootable {
        sys.fast_boot.armed = true;
        sys.ee.trap_lo = USER_LO;
        sys.ee.trap_len = USER_LEN;
    }
}

/// Called by the run loop when the EE stopped at the trap.
pub fn hit(sys: &mut System) {
    sys.ee.trap_len = 0;
    if let Some(pc) = sys.fast_boot.debug_break.take() {
        let r = |i: usize| sys.ee.gpr[i] as u32;
        eprintln!(
            "[break] pc {:08x} (want {pc:08x}) a0 {:08x} a1 {:08x} a2 {:08x} a3 {:08x} sp {:08x} ra {:08x}",
            sys.ee.pc, r(4), r(5), r(6), r(7), r(29), r(31)
        );
        for i in 0..r(4).min(16) {
            let p = sys.bus.peek32(r(5).wrapping_add(4 * i));
            let s: String = (0..64)
                .map(|k| sys.bus.peek32((p + k) & !3).to_le_bytes()[((p + k) & 3) as usize])
                .take_while(|&b| b != 0)
                .map(|b| b as char)
                .collect();
            eprintln!("[break]   argv[{i}] = {s:?}");
        }
        return;
    }
    if !sys.fast_boot.armed {
        return;
    }
    sys.fast_boot.armed = false;
    let Some(boot) = sys.disc().and_then(|d| d.info.boot.clone()) else { return };
    let entry = sys.ee.pc;
    let msg = format!("[fastboot] OSDSYS entry 0x{entry:08x} reached: LoadExecPS2(\"{boot}\")\n");
    sys.bus.tty.extend_from_slice(msg.as_bytes());
    let mut s: Vec<u8> = boot.bytes().take(0xF0).collect();
    s.push(0);
    for (i, b) in s.iter().enumerate() {
        sys.bus.write8(PATH + i as u32, *b);
    }
    let code = [
        0x3C04_0000 | (PATH >> 16),                  // lui   a0, hi(PATH)
        0x3484_0000 | (PATH & 0xFFFF),               // ori   a0, a0, lo(PATH)
        0x2405_0000,                                 // li    a1, 0  (argc)
        0x2406_0000,                                 // li    a2, 0  (argv)
        0x2403_0000 | SYSCALL_LOAD_EXEC_PS2,         // li    v1, LoadExecPS2
        0x0000_000C,                                 // syscall
        0x1000_FFFF,                                 // b     .  (not reached)
        0,
    ];
    for (i, w) in code.iter().enumerate() {
        sys.bus.write32(STUB + 4 * i as u32, *w);
    }
    sys.ee.set_pc(STUB);
    sys.fast_boot.started = Some(boot);
}
