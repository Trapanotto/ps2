//! Inline EE memory fast paths shared by the interpreter (`Ee::step`) and the block
//! executor. Plain RAM (any segment that folds to physical 0..32 MiB with `& 0x1FFF_FFFF`)
//! is accessed directly; everything else goes through the `Bus` accessors, so behaviour is
//! identical to calling `bus.readN/writeN` (the `Bus` folds the same addresses to RAM).
//!
//! Stores into RAM notify `bus.code` (decoded-code page tracking, see `block.rs`).

use crate::bus::Bus;

#[inline(always)]
fn ram_off(addr: u32) -> usize {
    (addr & 0x1FFF_FFFF) as usize
}

macro_rules! rd {
    ($name:ident, $t:ty, $n:expr, $slow:ident) => {
        #[inline(always)]
        pub(crate) fn $name(bus: &mut Bus, addr: u32) -> $t {
            let p = ram_off(addr);
            match bus.ram.get(p..p + $n) {
                Some(b) => <$t>::from_le_bytes(b.try_into().unwrap()),
                None => bus.$slow(addr),
            }
        }
    };
}

rd!(rd8, u8, 1, read8);
rd!(rd16, u16, 2, read16);
rd!(rd32, u32, 4, read32);
rd!(rd64, u64, 8, read64);
rd!(rd128, u128, 16, read128);

macro_rules! wr {
    ($name:ident, $t:ty, $n:expr, $slow:ident) => {
        /// Returns true when the store hit a RAM page that holds decoded code.
        #[inline(always)]
        pub(crate) fn $name(bus: &mut Bus, addr: u32, v: $t) -> bool {
            let p = ram_off(addr);
            match bus.ram.get_mut(p..p + $n) {
                Some(b) => {
                    if bus.code.probe && b != &v.to_le_bytes()[..] {
                        bus.code.probe_dirty = true;
                    }
                    b.copy_from_slice(&v.to_le_bytes());
                    bus.code.note_write(p as u32)
                }
                None => {
                    bus.$slow(addr, v);
                    false
                }
            }
        }
    };
}

wr!(wr8, u8, 1, write8);
wr!(wr16, u16, 2, write16);
wr!(wr32, u32, 4, write32);
wr!(wr64, u64, 8, write64);
wr!(wr128, u128, 16, write128);

/// True when `addr` is not RAM/scratchpad/BIOS/VU memory, i.e. a device register access
/// (which may have side effects or change the event schedule).
#[inline]
pub(crate) fn is_io(addr: u32) -> bool {
    if addr >= 0xFFFF_8000 || (0x7000_0000..0x7000_4000).contains(&addr) {
        return false;
    }
    let p = addr & 0x1FFF_FFFF;
    !((p as usize) < crate::bus::RAM_SIZE
        || p >= crate::bus::BIOS_BASE
        || (0x1100_0000..0x1101_0000).contains(&p))
}

/// Device registers that idle-loop detection may treat as constant between scheduler
/// events: reads have no side effects and do not depend on the current cycle. (EE timers,
/// the RDRAM init interface and unclaimed registers are excluded.)
#[inline]
pub(crate) fn io_is_idle_safe(addr: u32) -> bool {
    let p = addr & 0x1FFF_FFFF;
    matches!(p,
        0x1000_3000..=0x1000_3FFF       // GIF / VIF0 / VIF1 registers
        | 0x1000_8000..=0x1000_EFFF     // DMAC channels
        | 0x1000_F000 | 0x1000_F010     // INTC
        | 0x1000_F200..=0x1000_F24F     // SIF (IOP-driven: idle skips are chunked)
        | 0x1000_F520 | 0x1000_F590
        | 0x1200_0000..=0x1200_1FFF)    // GS privileged
}
