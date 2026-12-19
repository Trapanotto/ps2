//! PS2 emulator core (cycle-counted interpreter + event scheduler).
//!
//! Ownership: `System { ee: Ee, bus: Bus }`. `Bus` owns RAM and every device.
//! Time base: EE cycles (294.912 MHz), kept in `bus.sched`.

pub mod bus;
pub mod coverage;
pub mod disc;
pub mod dmac;
pub mod ee;
pub mod elf;
pub mod fastboot;
pub mod gif;
pub mod gs;
pub mod hle;
pub mod intc;
pub mod ipu;
pub mod iop;
pub mod savestate;
pub mod scheduler;
pub mod system;
pub mod sif;
pub mod sprof;
pub mod timers;
pub mod tlbtest;
pub mod vif;
pub mod vu;
pub mod wasm_api;
pub mod wasm_gs;
