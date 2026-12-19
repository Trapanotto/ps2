//! Statistics of the WebGPU command recorder on a GS recording (no GPU involved):
//! `cargo run --release --example gsgpu -- <dump> [--from N] [--frames M] [--seg S]`.
//!
//! Replays the recording with `Gs::gpu` enabled, consumes the command package after every
//! frame like the JS side does, and prints per segment: recording CPU time per frame, batches,
//! ops, primitives, tile references, state records, upload bytes and the reasons batches were
//! split.

use ps2_core::gs::gpu::*;
use ps2_core::gs::replay::replay_frame;
use ps2_core::gs::Gs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: gsgpu <dump> [--from N] [--frames M] [--seg S]");
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).and_then(|s| s.parse::<u32>().ok());
    let from = get("--from").unwrap_or(0);
    let frames = get("--frames").unwrap_or(u32::MAX);
    let seg = get("--seg").unwrap_or(100).max(1);
    let dump = std::fs::read(path).expect("read dump");
    let mut gs = Gs::new();
    let mut pos = 0;
    let mut out = Vec::new();
    for _ in 0..from {
        if replay_frame(&mut gs, &dump, &mut pos, &mut out).is_none() {
            break;
        }
    }
    gs.set_gpu(true);
    let mut n = 0u32;
    let mut last = [0u64; GST_COUNT];
    let mut secs = 0f64;
    let mut bytes = 0u64;
    let mut max_ops = 0usize;
    let mut pkg_hash = 0xcbf29ce484222325u64;
    let fold = |h: u64, b: &[u8]| b.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
    println!("frames      ms/frame batches  ops   prims  tilerefs states  upKB  pkgKB  split: feedback war mapping op | self-fb readbacks");
    while n < frames {
        let t = Instant::now();
        let r = replay_frame(&mut gs, &dump, &mut pos, &mut out);
        let g = gs.gpu.as_mut().unwrap();
        g.package();
        let el = t.elapsed().as_secs_f64();
        if r.is_none() {
            break;
        }
        secs += el;
        for v in [&g.ops, &g.prims, &g.states, &g.tiles, &g.index] {
            for w in v.iter() {
                pkg_hash = fold(pkg_hash, &w.to_le_bytes());
            }
        }
        pkg_hash = fold(pkg_hash, &g.upload);
        bytes += (g.prims.len() + g.states.len() + g.tiles.len() + g.index.len() + g.ops.len()) as u64 * 4 + g.upload.len() as u64;
        max_ops = max_ops.max(g.ops.len() / OP_WORDS);
        g.consumed();
        gs.readback_done();
        n += 1;
        if n % seg == 0 {
            let g = gs.gpu.as_ref().unwrap();
            let d: Vec<f64> = (0..GST_COUNT).map(|i| (g.stats[i] - last[i]) as f64 / seg as f64).collect();
            println!(
                "{:>5}-{:<5} {:>6.2} {:>7.1} {:>5.0} {:>7.0} {:>8.0} {:>6.0} {:>5.1} {:>6.1}        {:>8.1} {:>3.1} {:>7.1} {:>2.1} | {:>7.1} {:>5.1}   (max ops {})",
                from + n - seg + 1,
                from + n,
                secs * 1000.0 / seg as f64,
                d[GST_BATCHES],
                d[GST_OPS],
                d[GST_PRIMS],
                d[GST_TILE_REFS],
                d[GST_STATES],
                d[GST_UPLOAD_BYTES] / 1024.0,
                bytes as f64 / seg as f64 / 1024.0,
                d[GST_SPLIT_FEEDBACK],
                d[GST_SPLIT_WAR],
                d[GST_SPLIT_MAPPING],
                d[GST_SPLIT_OP],
                d[GST_SELF_FEEDBACK],
                d[GST_READBACKS],
                max_ops
            );
            last = g.stats;
            secs = 0.0;
            bytes = 0;
            max_ops = 0;
        }
    }
    println!("package hash {pkg_hash:016x}");
}
