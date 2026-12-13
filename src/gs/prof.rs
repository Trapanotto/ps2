//! Optional, cheap profiling of the graphics path (native builds only).
//!
//! Disabled by default: every probe then costs one well-predicted branch. Enable with
//! `gs.prof.enabled = true`; the timers use `std::time::Instant` and compile to nothing on
//! wasm32 (where `Instant::now` is unavailable). Times are inclusive (nested regions overlap,
//! e.g. VIF1 DMA contains GIF parsing contains primitive fills).

pub const P_DMA_VIF1: usize = 0;
pub const P_DMA_GIF: usize = 1;
pub const P_DMA_OTHER: usize = 2;
pub const P_VU1: usize = 3;
pub const P_GIF: usize = 4;
pub const P_SETUP: usize = 5;
pub const P_POINT: usize = 6;
pub const P_LINE: usize = 7;
pub const P_TRI: usize = 8;
pub const P_SPRITE: usize = 9;
pub const P_XFER: usize = 10;
pub const P_DISPLAY: usize = 11;
pub const P_COUNT: usize = 12;

pub const P_NAMES: [&str; P_COUNT] = [
    "dma vif1", "dma gif", "dma other", "vu1 run", "gif parse", "setup_draw", "point", "line",
    "triangle", "sprite", "image xfer", "display",
];

#[cfg(not(target_arch = "wasm32"))]
pub type Stamp = Option<std::time::Instant>;
#[cfg(target_arch = "wasm32")]
pub type Stamp = ();

#[derive(Clone)]
pub struct Prof {
    pub enabled: bool,
    /// Accumulated nanoseconds per region.
    pub ns: [u64; P_COUNT],
    /// Number of times each region was entered.
    pub calls: [u64; P_COUNT],
    /// Pixels covered (after scissor) per primitive region (always counted, per span).
    pub pixels: [u64; P_COUNT],
    /// Per feature combination (see `feature_key`) for triangles [0] and sprites [1]:
    /// (primitives, pixels, ns).
    pub feat: [[(u64, u64, u64); 512]; 2],
    /// Feature key of the last primitive set up.
    pub last_key: usize,
    /// Print every primitive (diagnostics).
    pub trace: bool,
    /// Texture cache: (lookups that hit, decodes).
    pub tex_cache: (u64, u64),
}

impl Default for Prof {
    fn default() -> Self {
        Prof {
            enabled: false,
            ns: [0; P_COUNT],
            calls: [0; P_COUNT],
            pixels: [0; P_COUNT],
            feat: [[(0, 0, 0); 512]; 2],
            last_key: 0,
            trace: false,
            tex_cache: (0, 0),
        }
    }
}

/// Describe a `feature_key` value.
pub fn feature_name(k: usize) -> String {
    let mut s = String::new();
    for (bit, n) in ["tex", "bilin", "blend", "ztest", "atest", "fog", "fb16", "date", "zwr"].iter().enumerate() {
        if k & (1 << bit) != 0 {
            s.push_str(n);
            s.push(' ');
        }
    }
    if s.is_empty() {
        s.push_str("flat");
    }
    s
}

impl Prof {
    #[inline(always)]
    pub fn start(&self) -> Stamp {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.enabled {
                Some(std::time::Instant::now())
            } else {
                None
            }
        }
    }

    #[inline(always)]
    #[allow(unused_variables)]
    pub fn stop(&mut self, k: usize, t: Stamp) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = t {
            self.ns[k] += t.elapsed().as_nanos() as u64;
            self.calls[k] += 1;
        }
    }

    pub fn reset(&mut self) {
        let e = self.enabled;
        *self = Prof { enabled: e, ..Default::default() };
    }
}

/// Diagnostics: primitives drawn by the span pipeline / the per-pixel fast path
/// ([sprite span, sprite per-pixel, triangle span, triangle per-pixel]).
pub static PATHS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[inline(always)]
pub fn count_path(i: usize) {
    PATHS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
