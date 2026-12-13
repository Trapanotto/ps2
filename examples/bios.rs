//! BIOS boot diagnostics:
//! `cargo run --release --example bios -- <bios.bin> [frames] [--png <path>] [--png-every <n>]
//!  [--press <frame>[:<buttons hex>]] [--vram <dispfb hex>,<w>,<h>]`.
//!
//! `--png <path>` writes the final frame; `--png-every <n>` writes every n-th frame to
//! `target/bios-frames/frame_NNNNN.png` and prints the non-black pixel count of each sample.
//! `--hash` prints `System::state_hash()` after the run (determinism check), `--quiet` skips
//! the diagnostic dumps, `--mode step|exact|block` selects the EE run mode (`EeMode`;
//! `exact` must reproduce the `step` hash bit for bit, `block` is the default).

use ps2_core::ee::disasm::disassemble;
use ps2_core::gs;
use ps2_core::system::System;

// ---- minimal PNG encoder (stored deflate blocks) ------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode RGBA8 pixels as a PNG (alpha forced to 255).
fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w as usize * 4 + 1) * h as usize);
    for row in rgba.chunks(w as usize * 4).take(h as usize) {
        raw.push(0);
        for px in row.chunks(4) {
            raw.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, blk) in blocks.iter().enumerate() {
        z.push((i + 1 == blocks.len()) as u8);
        let len = blk.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(blk);
    }
    if blocks.is_empty() {
        z.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

/// FNV-1a 64 over the displayed RGB bytes plus the picture size.
fn fb_hash(w: u32, h: u32, fb: &[u8]) -> u64 {
    let mut x: u64 = 0xcbf2_9ce4_8422_2325;
    for b in w.to_le_bytes().iter().chain(h.to_le_bytes().iter()).chain(fb.iter()) {
        x ^= *b as u64;
        x = x.wrapping_mul(0x100_0000_01b3);
    }
    x
}

fn non_black(fb: &[u8]) -> usize {
    fb.chunks(4).filter(|p| p[0] | p[1] | p[2] != 0).count()
}

fn write_png(path: &std::path::Path, sys: &System) {
    if sys.fb_width == 0 || sys.fb_height == 0 {
        println!("(no picture to write to {})", path.display());
        return;
    }
    let png = encode_png(sys.fb_width, sys.fb_height, &sys.fb);
    if let Err(e) = std::fs::write(path, png) {
        println!("write {}: {e}", path.display());
    }
}

fn print_gs(sys: &System) {
    let g = &sys.bus.gs;
    let s = &g.stats;
    println!(
        "    GS: PMODE={:x} SMODE2={:x} DISPFB1={:x} DISPLAY1={:x} DISPFB2={:x} DISPLAY2={:x} BGCOLOR={:x}",
        g.priv_reg(0),
        g.priv_reg(2),
        g.priv_reg(7),
        g.priv_reg(8),
        g.priv_reg(9),
        g.priv_reg(10),
        g.priv_reg(14)
    );
    println!(
        "    qw path1/2/3={}/{}/{} xgkicks={} vu0/vu1 runs={}/{} prims={} image xfers={} priv writes={}",
        s[gs::STAT_PATH1_QW],
        s[gs::STAT_PATH2_QW],
        s[gs::STAT_PATH3_QW],
        s[gs::STAT_XGKICKS],
        s[gs::STAT_VU0_RUNS],
        s[gs::STAT_VU1_RUNS],
        s[gs::STAT_PRIMS],
        s[gs::STAT_IMAGE_XFERS],
        s[gs::STAT_PRIV_WRITES]
    );
}

fn print_gs_prof(sys: &System) {
    use ps2_core::gs::prof::*;
    let p = &sys.bus.gs.prof;
    if !p.enabled {
        return;
    }
    println!("--- graphics profile (inclusive ms, calls, pixels, ns/pixel):");
    for k in 0..P_COUNT {
        if p.calls[k] == 0 && p.pixels[k] == 0 {
            continue;
        }
        let ms = p.ns[k] as f64 / 1e6;
        let px = p.pixels[k];
        let nspx = if px > 0 { format!("{:.2}", p.ns[k] as f64 / px as f64) } else { String::new() };
        let avg = if px > 0 && p.calls[k] > 0 { format!("avg {:.0} px", px as f64 / p.calls[k] as f64) } else { String::new() };
        println!("    {:<11} {:>10.1} ms {:>9} calls {:>12} px {:>8} ns/px {}", P_NAMES[k], ms, p.calls[k], px, nspx, avg);
    }
    for (i, name) in ["triangle", "sprite"].iter().enumerate() {
        let mut v: Vec<(usize, (u64, u64, u64))> =
            p.feat[i].iter().copied().enumerate().filter(|e| e.1 .0 > 0).collect();
        v.sort_by(|a, b| b.1 .2.cmp(&a.1 .2));
        for (key, (n, px, ns)) in v.into_iter().take(8) {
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

fn main() {
    let mut path = None;
    let mut frames: u32 = 60;
    let mut png: Option<String> = None;
    let mut every: u32 = 0;
    let mut vram: Option<String> = None;
    let mut presses: Vec<(u32, u16)> = Vec::new();
    let mut hash = false;
    let mut mode = String::from("block");
    let mut quiet = false;
    let mut fbhash = false;
    let mut prof = false;
    let mut gsdump: Option<String> = None;
    let mut fbhash_every: u32 = 0;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--png" => png = args.next(),
            "--vram" => vram = args.next(),
            // --press <frame>[:<buttons hex>]: hold buttons (default Cross) for 10 frames.
            "--press" => {
                let s = args.next().unwrap_or_default();
                let mut it = s.split(':');
                let f = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                let b = it.next().and_then(|v| u16::from_str_radix(v, 16).ok()).unwrap_or(1 << 14);
                presses.push((f, b));
            }
            "--png-every" => every = args.next().and_then(|s| s.parse().ok()).unwrap_or(0),
            "--hash" => hash = true,
            "--mode" => mode = args.next().unwrap_or_default(),
            "--quiet" => quiet = true,
            "--fbhash" => fbhash = true,
            "--prof" => prof = true,
            "--gsdump" => gsdump = args.next(),
            "--fbhash-every" => fbhash_every = args.next().and_then(|s| s.parse().ok()).unwrap_or(0),
            _ if path.is_none() => path = Some(a),
            _ => frames = a.parse().unwrap_or(frames),
        }
    }
    let path = path.expect("usage: bios <bios.bin> [frames] [--png <path>] [--png-every <n>]");
    let data = std::fs::read(&path).expect("read bios");
    let out_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("bios-frames");
    if every > 0 {
        std::fs::create_dir_all(&out_dir).expect("create target/bios-frames");
    }
    let mut sys = System::new();
    sys.boot_bios(&data);
    sys.bus.gs.prof.enabled = prof;
    if gsdump.is_some() {
        sys.bus.gs.rec = Some(Vec::new());
    }
    sys.ee_mode = match mode.as_str() {
        "step" => ps2_core::system::EeMode::Step,
        "exact" => ps2_core::system::EeMode::BlockExact,
        _ => ps2_core::system::EeMode::Block,
    };
    let mut last_pc = 0;
    let t0 = std::time::Instant::now();
    for f in 0..frames {
        sys.bus.pad_buttons = presses.iter().filter(|p| f >= p.0 && f < p.0 + 10).fold(0, |a, p| a | p.1);
        sys.run_frame();
        if sys.ee.halted {
            println!("EE halted in frame {f}");
            break;
        }
        last_pc = sys.ee.pc;
        if fbhash_every > 0 && (f + 1) % fbhash_every == 0 {
            println!("fbhash frame {}: {:016x}", f + 1, fb_hash(sys.fb_width, sys.fb_height, &sys.fb));
        }
        if every > 0 && (f + 1) % every == 0 {
            println!(
                "frame {}: {}x{} non-black={} EE pc={:08x} IOP pc={:08x}",
                f + 1,
                sys.fb_width,
                sys.fb_height,
                non_black(&sys.fb),
                sys.ee.pc,
                sys.iop.pc
            );
            print_gs(&sys);
            write_png(&out_dir.join(format!("frame_{:05}.png", f + 1)), &sys);
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    println!("--- {frames} frames in {:.3} s ({:.2} ms/frame)", wall, wall * 1000.0 / frames.max(1) as f64);
    println!("--- EE mode {:?}: {:?}", sys.ee_mode, sys.ee.stats);
    if fbhash {
        println!("--- fbhash {:016x}", fb_hash(sys.fb_width, sys.fb_height, &sys.fb));
    }
    print_gs_prof(&sys);
    if let (Some(p), Some(r)) = (&gsdump, &sys.bus.gs.rec) {
        std::fs::write(p, r).expect("write gs dump");
        println!("--- wrote GS dump {p} ({} bytes)", r.len());
    }
    if hash {
        println!(
            "--- state hash {:016x} (frame {} cycles {} fb non-black {})",
            sys.state_hash(),
            sys.frame,
            sys.bus.sched.now(),
            non_black(&sys.fb)
        );
    }
    if quiet {
        if let Some(p) = png {
            write_png(std::path::Path::new(&p), &sys);
            println!("wrote {p}");
        }
        println!("--- final frame: {}x{} non-black={}", sys.fb_width, sys.fb_height, non_black(&sys.fb));
        return;
    }
    println!("--- tty ---\n{}", String::from_utf8_lossy(&sys.bus.tty));
    let pc = sys.ee.pc;
    println!("--- EE pc=0x{pc:08x} (prev frame 0x{last_pc:08x}) status=0x{:08x} cause=0x{:08x} epc=0x{:08x} cycles={}",
        sys.ee.cop0[12], sys.ee.cop0[13], sys.ee.cop0[14], sys.bus.sched.now());
    for a in (pc.wrapping_sub(16)..pc.wrapping_add(16)).step_by(4) {
        let op = sys.bus.read32(a);
        println!("  {a:08x}: {op:08x}  {}", disassemble(op, a));
    }
    for i in 0..32 {
        print!("r{i:<2}={:016x}{}", sys.ee.gpr[i] as u64, if i % 4 == 3 { "\n" } else { " " });
    }
    println!("--- IOP tty ---\n{}", String::from_utf8_lossy(&sys.bus.iop.tty));
    println!("--- IOP pc=0x{:08x} ra=0x{:08x} status=0x{:08x} cause=0x{:08x} epc=0x{:08x} istat=0x{:08x} imask=0x{:08x}",
        sys.iop.pc, sys.iop.gpr[31], sys.iop.cop0[12], sys.iop.cop0[13], sys.iop.cop0[14], sys.bus.iop.intc.stat, sys.bus.iop.intc.mask);
    let mut iio: Vec<_> = sys.bus.iop.io_unknown.iter().collect();
    iio.sort();
    println!("--- unclaimed IOP I/O ---");
    for (a, (r, w, v)) in iio.iter().take(80) {
        println!("  {a:08x}: r{r} w{w} last=0x{v:08x}");
    }
    let mut io: Vec<_> = sys.bus.io_unknown.iter().collect();
    io.sort();
    println!("--- unclaimed I/O (addr: reads writes last) ---");
    for (a, (r, w, v)) in io.into_iter().filter(|(a, _)| !(0x1100_0000..0x1101_0000).contains(*a)).take(80) {
        println!("  {a:08x}: r{r} w{w} last=0x{v:08x}");
    }
    println!("--- final frame: {}x{} non-black={}", sys.fb_width, sys.fb_height, non_black(&sys.fb));
    print_gs(&sys);
    if let Some(spec) = vram {
        // --vram <dispfb hex>,<w>,<h>: dump a VRAM rectangle to target/bios-frames/vram.png
        let v: Vec<&str> = spec.split(',').collect();
        let fb = u64::from_str_radix(v[0], 16).unwrap_or(0);
        let w: u32 = v.get(1).and_then(|s| s.parse().ok()).unwrap_or(640);
        let h: u32 = v.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
        std::fs::create_dir_all(&out_dir).ok();
        let p = out_dir.join("vram.png");
        std::fs::write(&p, encode_png(w, h, &sys.bus.gs.dump_rect(fb, w, h))).ok();
        println!("wrote {}", p.display());
    }
    if let Some(p) = png {
        write_png(std::path::Path::new(&p), &sys);
        println!("wrote {p}");
    }
}
