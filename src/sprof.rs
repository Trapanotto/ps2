//! Stage profiler (cargo feature `stageprof`; compiled out otherwise).
//!
//! Exclusive wall time per emulator stage: `let _g = sprof::enter(sprof::VIF);` charges the
//! time until the guard drops to `VIF`, minus time spent in stages entered inside it. Without
//! the feature `enter` returns a zero-sized guard and every probe compiles to nothing.
//!
//! In wasm32 builds the clock is the host import `env.prof_now` (milliseconds, e.g.
//! `performance.now()`), natively `std::time::Instant`.

pub const OTHER: usize = 0;
pub const EE_INTERP: usize = 1;
pub const EE_JIT: usize = 2;
pub const EE_COMPILE: usize = 3;
pub const VU1_INTERP: usize = 4;
pub const VU1_JIT: usize = 5;
pub const VU1_GLUE: usize = 6;
pub const VU1_COMPILE: usize = 7;
pub const VU0: usize = 8;
pub const GIF: usize = 9;
pub const VIF: usize = 10;
pub const DMA: usize = 11;
pub const IOP: usize = 12;
pub const SPU2: usize = 13;
pub const EVENT: usize = 14;
pub const DISPLAY: usize = 15;
pub const IPU: usize = 16;
pub const GS_REC: usize = 17;
pub const N: usize = 18;

pub const NAMES: [&str; N] = [
    "other", "ee interp", "ee jit", "ee compile", "vu1 interp", "vu1 jit", "vu1 glue", "vu1 compile", "vu0", "gif parse",
    "vif", "dma", "iop", "spu2", "events", "display", "ipu", "gs record",
];

#[cfg(feature = "stageprof")]
mod imp {
    use super::N;

    pub struct State {
        pub on: bool,
        pub ms: [f64; N],
        pub calls: [u64; N],
        pub stack: [u8; 64],
        pub depth: usize,
        pub last: f64,
    }

    pub static mut S: State = State { on: false, ms: [0.0; N], calls: [0; N], stack: [0; 64], depth: 0, last: 0.0 };

    #[cfg(target_arch = "wasm32")]
    mod clock {
        #[link(wasm_import_module = "env")]
        extern "C" {
            fn prof_now() -> f64;
        }
        pub fn now() -> f64 {
            unsafe { prof_now() }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    mod clock {
        use std::sync::OnceLock;
        use std::time::Instant;
        static T0: OnceLock<Instant> = OnceLock::new();
        pub fn now() -> f64 {
            T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
        }
    }
    pub use clock::now;

    pub struct Guard(bool);

    #[inline]
    pub fn enter(stage: usize) -> Guard {
        // Single-threaded core: plain static state.
        let s = unsafe { &mut *core::ptr::addr_of_mut!(S) };
        if !s.on || s.depth >= s.stack.len() {
            return Guard(false);
        }
        let t = now();
        let top = s.stack[s.depth.saturating_sub(1)] as usize;
        s.ms[if s.depth == 0 { super::OTHER } else { top }] += t - s.last;
        s.last = t;
        s.stack[s.depth] = stage as u8;
        s.depth += 1;
        s.calls[stage] += 1;
        Guard(true)
    }

    impl Drop for Guard {
        #[inline]
        fn drop(&mut self) {
            if !self.0 {
                return;
            }
            let s = unsafe { &mut *core::ptr::addr_of_mut!(S) };
            if s.depth == 0 {
                return;
            }
            let t = now();
            s.depth -= 1;
            s.ms[s.stack[s.depth] as usize] += t - s.last;
            s.last = t;
        }
    }

    pub fn enable(on: bool) {
        let s = unsafe { &mut *core::ptr::addr_of_mut!(S) };
        if on {
            s.ms = [0.0; N];
            s.calls = [0; N];
            s.depth = 0;
            s.last = now();
        } else if s.on {
            // Time outside every stage since the last probe.
            let t = now();
            s.ms[super::OTHER] += t - s.last;
            s.last = t;
        }
        s.on = on;
    }

    pub fn report(frames: f64) -> String {
        let s = unsafe { &*core::ptr::addr_of!(S) };
        let total: f64 = s.ms.iter().sum();
        let mut out = format!("total {:.2} ms/frame\n", total / frames);
        let mut idx: Vec<usize> = (0..N).collect();
        idx.sort_by(|&a, &b| s.ms[b].partial_cmp(&s.ms[a]).unwrap());
        for i in idx {
            if s.ms[i] > 0.0 || s.calls[i] > 0 {
                out += &format!(
                    "  {:<12} {:8.3} ms/frame {:5.1}%  {:10.0} calls/frame\n",
                    super::NAMES[i],
                    s.ms[i] / frames,
                    100.0 * s.ms[i] / total.max(1e-9),
                    s.calls[i] as f64 / frames
                );
            }
        }
        out
    }
}

#[cfg(feature = "stageprof")]
pub use imp::{enable, enter, report, Guard};

#[cfg(not(feature = "stageprof"))]
pub struct Guard;

/// Charge the time until the guard drops to `stage` (no-op without `stageprof`).
#[cfg(not(feature = "stageprof"))]
#[inline(always)]
pub fn enter(_stage: usize) -> Guard {
    Guard
}
