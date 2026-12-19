//! I/O processor (R3000A, 36.864 MHz = EE clock / 8) and its devices.
//!
//! The CPU state (`IopCpu`) lives in `System`; everything else lives in `Bus::iop`
//! (`IopState`). IOP memory accessors are methods on `Bus` (see `iop/bus.rs`) so that
//! devices can reach both sides (SIF, DMA into IOP RAM, interrupts).

pub mod bus;
pub mod cdvd;
pub mod cpu;
pub mod dma;
pub mod intc;
pub mod mcd;
pub mod pad;
pub mod sio2;
pub mod spu2;
pub mod timers;

/// EE cycles per IOP cycle.
pub const EE_CYCLES_PER_IOP_CYCLE: u64 = 8;
pub const IOP_RAM_SIZE: usize = 2 * 1024 * 1024;

pub struct IopState {
    pub ram: Vec<u8>,
    /// 0x1F80_0000 scratchpad (1 KiB).
    pub scratch: Vec<u8>,
    pub intc: intc::Intc,
    pub timers: timers::Timers,
    pub dma: dma::Dma,
    pub cdvd: cdvd::Cdvd,
    pub spu2: spu2::Spu2,
    pub sio2: sio2::Sio2,
    /// Text printed by IOP modules (captured by the TTY hook of the CPU).
    pub tty: Vec<u8>,
    /// Backing store / diagnostics for unclaimed IOP I/O (addr -> (reads, writes, last value)).
    pub io_misc: std::collections::HashMap<u32, u32>,
    pub io_unknown: std::collections::HashMap<u32, (u32, u32, u32)>,
}

impl Default for IopState {
    fn default() -> Self {
        Self::new()
    }
}

impl IopState {
    pub fn new() -> Self {
        Self {
            ram: vec![0; IOP_RAM_SIZE],
            scratch: vec![0; 0x400],
            intc: intc::Intc::new(),
            timers: timers::Timers::new(),
            dma: dma::Dma::new(),
            cdvd: cdvd::Cdvd::new(),
            spu2: spu2::Spu2::new(),
            sio2: sio2::Sio2::new(),
            tty: Vec::new(),
            io_misc: Default::default(),
            io_unknown: Default::default(),
        }
    }
}
