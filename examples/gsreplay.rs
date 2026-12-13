//! Replay a GS command recording made with `bios --gsdump <file>`:
//! `cargo run --release --example gsreplay -- <file> [--from N] [--frames M] [--reps R] [--prof]
//!  [--every N] [--trace-frame N] [--ppm-frame N <path>]`.
//!
//! The recording is replayed untimed up to frame `--from`, then frames `from+1 ..= from+M` are
//! replayed `--reps` times from a copy of that state; the minimum time is reported. Prints a hash
//! of every displayed frame of the segment folded into one value ("all-frames hash"), the final
//! VRAM hash and, with `--every N`, the picture hash of every N-th frame (same FNV-1a as
//! `bios --fbhash-every`).

use ps2_core::gs::{self, Gs};
use std::time::Instant;

/// CPU time of the current thread in seconds (Windows; wall time elsewhere). Less sensitive to a
/// loaded machine than wall time.
#[cfg(windows)]
fn cpu_secs() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime(u32, u32);
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(h: isize, c: *mut FileTime, e: *mut FileTime, k: *mut FileTime, u: *mut FileTime) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = Default::default();
    unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    let t = |f: &FileTime| ((f.1 as u64) << 32 | f.0 as u64) as f64 * 1e-7;
    t(&k) + t(&u)
}
#[cfg(not(windows))]
fn cpu_secs() -> f64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn fnv(seed: u64, bytes: &[u8]) -> u64 {
    let mut x = seed;
    for b in bytes {
        x ^= *b as u64;
        x = x.wrapping_mul(0x100_0000_01b3);
    }
    x
}

fn fb_hash(w: u32, h: u32, fb: &[u8]) -> u64 {
    let x = fnv(0xcbf2_9ce4_8422_2325, &w.to_le_bytes());
    let x = fnv(x, &h.to_le_bytes());
    fnv(x, fb)
}

struct Opts {
    every: u32,
    trace: Option<u32>,
    ppm: Option<(u32, String)>,
}

struct Seg {
    /// Thread CPU time.
    secs: f64,
    wall: f64,
    all: u64,
    vram: u64,
    frames: u32,
    marks: Vec<(u32, u64)>,
    gs: Gs,
    pos: usize,
}

/// Replay from `pos` until `max_frames` more frames were displayed (or the end).
fn replay(mut gs: Gs, dump: &[u8], mut pos: usize, first_frame: u32, max_frames: u32, opt: &Opts) -> Seg {
    let mut out = Vec::new();
    let mut all = 0xcbf2_9ce4_8422_2325u64;
    let mut frames = 0u32;
    let mut marks = Vec::new();
    let t = Instant::now();
    let c0 = cpu_secs();
    while pos < dump.len() && frames < max_frames {
        let tag = dump[pos];
        pos += 1;
        match tag {
            gs::REC_GIF => {
                let path = dump[pos] as usize;
                let len = u32::from_le_bytes(dump[pos + 1..pos + 5].try_into().unwrap()) as usize;
                pos += 5;
                gs.gif_transfer_path(path, &dump[pos..pos + len]);
                pos += len;
            }
            gs::REC_PRIV => {
                let addr = u32::from_le_bytes(dump[pos..pos + 4].try_into().unwrap());
                let val = u64::from_le_bytes(dump[pos + 4..pos + 12].try_into().unwrap());
                pos += 12;
                gs.write_priv(addr, val);
            }
            gs::REC_FRAME => {
                let (w, h) = gs.render_display(&mut out);
                frames += 1;
                let n = first_frame + frames;
                let fh = fb_hash(w, h, &out);
                all = fnv(all, &fh.to_le_bytes());
                if opt.every > 0 && n % opt.every == 0 {
                    marks.push((n, fh));
                }
                if let Some((f, p)) = &opt.ppm {
                    if *f == n {
                        write_ppm(p, w, h, &out);
                    }
                }
                gs.prof.trace = opt.trace == Some(n + 1);
                if gs.prof.trace {
                    println!("=== trace frame {}", n + 1);
                }
            }
            _ => panic!("bad tag {tag} at {}", pos - 1),
        }
    }
    let wall = t.elapsed().as_secs_f64();
    let secs = cpu_secs() - c0;
    let vb: Vec<u8> = gs.vram_words().iter().flat_map(|w| w.to_le_bytes()).collect();
    let vram = fnv(0xcbf2_9ce4_8422_2325, &vb);
    Seg { secs, wall, all, vram, frames, marks, gs, pos }
}

/// Binary PPM (P6).
fn write_ppm(path: &str, w: u32, h: u32, rgba: &[u8]) {
    let mut v = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in rgba.chunks(4) {
        v.extend_from_slice(&p[..3]);
    }
    std::fs::write(path, v).expect("write ppm");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: gsreplay <dump> [--from N] [--frames M] [--reps R] [--prof] [--every N]");
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let reps: usize = get("--reps").and_then(|s| s.parse().ok()).unwrap_or(1);
    let from: u32 = get("--from").and_then(|s| s.parse().ok()).unwrap_or(0);
    let count: u32 = get("--frames").and_then(|s| s.parse().ok()).unwrap_or(u32::MAX);
    let prof = args.iter().any(|a| a == "--prof");
    let opt = Opts {
        every: get("--every").and_then(|s| s.parse().ok()).unwrap_or(0),
        trace: get("--trace-frame").and_then(|s| s.parse().ok()),
        ppm: args
            .iter()
            .position(|a| a == "--ppm-frame")
            .map(|i| (args[i + 1].parse::<u32>().unwrap(), args[i + 2].clone())),
    };
    let dump = std::fs::read(path).expect("read dump");
    let mut start = Gs::new();
    start.prof.trace = opt.trace == Some(1);
    let mut pos = 0;
    if from > 0 {
        let quiet = Opts { every: 0, trace: opt.trace, ppm: None };
        let s = replay(start, &dump, 0, 0, from, &quiet);
        println!("  (prefix: {} frames in {:.3} s)", s.frames, s.secs);
        start = s.gs;
        pos = s.pos;
    }
    let trace = start.prof.trace;
    start.prof = Default::default();
    start.prof.enabled = prof;
    start.prof.trace = trace;
    start.generic_only = args.iter().any(|a| a == "--generic");
    let mut best: Option<Seg> = None;
    for _ in 0..reps {
        let r = replay(start.clone(), &dump, pos, from, count, &opt);
        if let Some(b) = &best {
            assert_eq!((b.all, b.vram), (r.all, r.vram), "replay not deterministic");
        }
        println!("  run: cpu {:.3} s wall {:.3} s", r.secs, r.wall);
        if best.as_ref().map_or(true, |b| r.secs < b.secs) {
            best = Some(r);
        }
    }
    let r = best.unwrap();
    for (f, h) in &r.marks {
        println!("fbhash frame {f}: {h:016x}");
    }
    println!(
        "--- frames {}..={}: GS cpu time {:.3} s ({:.2} ms/frame) | all-frames hash {:016x} | vram hash {:016x}",
        from + 1,
        from + r.frames,
        r.secs,
        r.secs * 1000.0 / r.frames.max(1) as f64,
        r.all,
        r.vram
    );
    if prof {
        use ps2_core::gs::prof::*;
        let p = &r.gs.prof;
        for k in 0..P_COUNT {
            if p.calls[k] == 0 {
                continue;
            }
            let px = p.pixels[k];
            println!(
                "    {:<11} {:>10.1} ms {:>9} calls {:>12} px {}",
                P_NAMES[k],
                p.ns[k] as f64 / 1e6,
                p.calls[k],
                px,
                if px > 0 { format!("{:.2} ns/px", p.ns[k] as f64 / px as f64) } else { String::new() }
            );
        }
        println!("    texture cache: {} hits, {} decodes", p.tex_cache.0, p.tex_cache.1);
        for (i, name) in ["triangle", "sprite"].iter().enumerate() {
            let mut v: Vec<(usize, (u64, u64, u64))> =
                p.feat[i].iter().copied().enumerate().filter(|e| e.1 .0 > 0).collect();
            v.sort_by(|a, b| b.1 .2.cmp(&a.1 .2));
            for (key, (n, px, ns)) in v.into_iter().take(10) {
                println!(
                    "      {name:<8} [{:<34}] {:>9} prims {:>11} px {:>9.1} ms {:>7.2} ns/px",
                    feature_name(key),
                    n,
                    px,
                    ns as f64 / 1e6,
                    ns as f64 / px.max(1) as f64
                );
            }
        }
    }
}
