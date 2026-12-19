//! EE memory access for the CPU, shared by the interpreter (`Ee::step`) and the block
//! executor: a lookup in the virtual-page tables (`ee::tlb`) gives plain RAM / scratchpad
//! directly; everything else translates through the TLB (`Bus::translate_cpu`, which may
//! fault) and uses the physical `Bus` accessors.
//!
//! `None` means the access faulted; the fault is in `bus.mmu.fault` and the caller raises
//! the exception (nothing was read or written). Addresses must be naturally aligned (the
//! callers raise address errors first); a misaligned address takes the slow path.
//!
//! Stores into RAM notify `bus.code` (decoded-code page tracking, see `block.rs`).

use crate::bus::{Bus, RAM_SIZE};

macro_rules! rd {
    ($name:ident, $t:ty, $n:expr, $slow:ident) => {
        #[inline(always)]
        pub(crate) fn $name(bus: &mut Bus, addr: u32) -> Option<$t> {
            let e = bus.mmu.rlook(addr);
            if e != 0 && addr & ($n - 1) == 0 {
                // SAFETY: a non-zero table word maps the whole 4 KiB page to live host memory
                // (RAM or scratchpad); the access is aligned, so it stays inside the page.
                Some(unsafe { ((addr as usize).wrapping_add(e) as *const $t).read_unaligned() })
            } else {
                let p = bus.translate_cpu(addr, false)?;
                Some(bus.$slow(p))
            }
        }
    };
}

rd!(rd8, u8, 1, read_phys8);
rd!(rd16, u16, 2, read_phys16);
rd!(rd32, u32, 4, read_phys32);
rd!(rd64, u64, 8, read_phys64);
rd!(rd128, u128, 16, read_phys128);

macro_rules! wr {
    ($name:ident, $t:ty, $n:expr, $slow:ident) => {
        /// `Some(true)` when the store hit a RAM page that holds decoded code.
        #[inline(always)]
        pub(crate) fn $name(bus: &mut Bus, addr: u32, v: $t) -> Option<bool> {
            let e = bus.mmu.wlook(addr);
            if e != 0 && addr & ($n - 1) == 0 {
                let h = (addr as usize).wrapping_add(e);
                let ptr = h as *mut $t;
                // SAFETY: as in `rd`.
                unsafe {
                    if bus.code.probe && ptr.read_unaligned() != v {
                        bus.code.probe_dirty = true;
                    }
                    ptr.write_unaligned(v);
                }
                let o = h.wrapping_sub(bus.mmu.ram_base());
                Some(o < RAM_SIZE && bus.code.note_write(o as u32))
            } else {
                let p = bus.translate_cpu(addr, true)?;
                bus.$slow(p, v);
                Some(false)
            }
        }
    };
}

wr!(wr8, u8, 1, write_phys8);
wr!(wr16, u16, 2, write_phys16);
wr!(wr32, u32, 4, write_phys32);
wr!(wr64, u64, 8, write_phys64);
wr!(wr128, u128, 16, write_phys128);

macro_rules! rd_w {
    ($name:ident, $t:ty, $n:expr, $slow:ident) => {
        /// Read for a read-modify-write store (SWL/SWR/SDL/SDR): translated with store
        /// permission, so faults are TLBS / Mod and the following store cannot fault.
        #[inline(always)]
        pub(crate) fn $name(bus: &mut Bus, addr: u32) -> Option<$t> {
            let e = bus.mmu.wlook(addr);
            if e != 0 && addr & ($n - 1) == 0 {
                // SAFETY: as in `rd`.
                Some(unsafe { ((addr as usize).wrapping_add(e) as *const $t).read_unaligned() })
            } else {
                let p = bus.translate_cpu(addr, true)?;
                Some(bus.$slow(p))
            }
        }
    };
}
rd_w!(rd32_w, u32, 4, read_phys32);
rd_w!(rd64_w, u64, 8, read_phys64);

/// Instruction word at `pc` for decoding (no side effects, 0 if not readable). Only used
/// for pages a block lookup (or the JIT planner, `Ee::code_phys_plan`) already translated;
/// translates with the kernel's view, so it ignores the privilege level.
#[inline]
pub(crate) fn peek_code(bus: &Bus, pc: u32) -> u32 {
    let e = bus.mmu.rlook(pc);
    if e != 0 && pc & 3 == 0 {
        // SAFETY: as in `rd`.
        return unsafe { ((pc as usize).wrapping_add(e) as *const u32).read_unaligned() };
    }
    match bus.mmu.translate_kernel(pc, false) {
        Ok(p) => bus.mem(p, 4).map_or(0, |m| u32::from_le_bytes(m.try_into().unwrap())),
        Err(_) => 0,
    }
}

/// True when physical address `p` is not RAM/scratchpad/BIOS/VU memory, i.e. a device
/// register access (which may have side effects or change the event schedule).
#[inline]
pub(crate) fn is_io(p: u32) -> bool {
    if p >= crate::ee::tlb::SPR_PHYS {
        return false;
    }
    !((p as usize) < RAM_SIZE || p >= crate::bus::BIOS_BASE || (0x1100_0000..0x1101_0000).contains(&p))
}

/// Device registers that idle-loop detection may treat as constant between scheduler
/// events: reads have no side effects and do not depend on the current cycle. (EE timers,
/// the RDRAM init interface and unclaimed registers are excluded.) Physical address.
#[inline]
pub(crate) fn io_is_idle_safe(p: u32) -> bool {
    matches!(p,
        0x1000_2000..=0x1000_203F       // IPU registers (FIFOs excluded)
        | 0x1000_3000..=0x1000_3FFF     // GIF / VIF0 / VIF1 registers
        | 0x1000_8000..=0x1000_EFFF     // DMAC channels
        | 0x1000_F000 | 0x1000_F010     // INTC
        | 0x1000_F200..=0x1000_F24F     // SIF (IOP-driven: idle skips are chunked)
        | 0x1000_F520 | 0x1000_F590
        | 0x1200_0000..=0x1200_1FFF)    // GS privileged
}
