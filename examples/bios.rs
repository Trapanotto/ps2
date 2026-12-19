//! BIOS boot diagnostics:
//! `cargo run --release --example bios -- <bios.bin> [frames] [--png <path>] [--png-every <n>]
//!  [--press <frame>[:<buttons hex>]] [--vram <dispfb hex>,<w>,<h>]`.
//!
//! `--png <path>` writes the final frame; `--png-every <n>` writes every n-th frame to
//! `target/bios-frames/frame_NNNNN.png` and prints the non-black pixel count of each sample.
//! `--hash` prints `System::state_hash()` after the run (determinism check), `--quiet` skips
//! the diagnostic dumps, `--mode step|exact|block` selects the EE run mode (`EeMode`;
//! `exact` must reproduce the `step` hash bit for bit, `block` is the default). `--float
//! accurate|fast` selects the float mode (`System::set_float_accurate`; fast is the default).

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


/// `--sysprof`: run-loop breakdown (EE / IOP / events), hot EE blocks and IOP pcs.
fn print_sys_prof(sys: &System, frames: u32, wall: f64, per_frame: &[(f64, f64)], share: f64) {
    use ps2_core::gs::prof::*;
    let p = &sys.prof;
    if !p.enabled {
        return;
    }
    let g = &sys.bus.gs.prof;
    let gfx = if g.enabled { (g.ns[P_DMA_VIF1] + g.ns[P_DMA_GIF] + g.ns[P_DMA_OTHER] + g.ns[P_DISPLAY]) as f64 / 1e6 } else { 0.0 };
    let f = frames.max(1) as f64;
    let ms = |ns: u64| ns as f64 / 1e6 / f;
    println!("--- system profile (ms/frame): wall {:.2} | gfx {:.2} | EE run {:.2} (minus in-EE gfx DMA ~{:.2}) | IOP {:.2} | events {:.2} | other {:.2}",
        wall * 1e3 / f, gfx / f, ms(p.ns_ee), ms(p.ns_ee) - (g.ns[P_DMA_VIF1] + g.ns[P_DMA_GIF] + g.ns[P_DMA_OTHER]) as f64 / 1e6 / f,
        ms(p.ns_iop), ms(p.ns_ev), wall * 1e3 / f - (p.ns_ee + p.ns_iop + p.ns_ev) as f64 / 1e6 / f - g.ns[P_DISPLAY] as f64 / 1e6 / f);
    let gdma = (g.ns[P_DMA_VIF1] + g.ns[P_DMA_GIF] + g.ns[P_DMA_OTHER]) as f64 / 1e6 / f;
    println!("    x{:.2} (contention-corrected ms/frame): wall {:.2} | gfx {:.2} | non-gfx {:.2} = EE-minus-gfx {:.2} + IOP {:.2} + events {:.2} + rest {:.2}",
        share, wall * 1e3 / f * share, gfx / f * share, (wall * 1e3 - gfx) / f * share, (ms(p.ns_ee) - gdma) * share, ms(p.ns_iop) * share, ms(p.ns_ev) * share,
        ((wall * 1e3 - gfx) / f - (ms(p.ns_ee) - gdma) - ms(p.ns_iop) - ms(p.ns_ev)) * share);
    let s = &sys.ee.stats;
    println!("    EE: runs/frame {:.0} blocks/frame {:.0} instrs/frame {:.0} generic {:.1}% stepped/frame {:.0} cycles/frame {:.0} idle-skipped {:.1}% decoded {} revalidated {} flushes {}",
        s.runs as f64 / f, s.blocks as f64 / f, s.instrs as f64 / f, s.generic as f64 * 100.0 / s.instrs.max(1) as f64,
        s.stepped as f64 / f, sys.bus.sched.now() as f64 / f, s.idle_cycles as f64 * 100.0 / sys.bus.sched.now().max(1) as f64,
        s.decoded, s.revalidated, s.flushes);
    let mut g: Vec<(usize, u64)> = s.generic_ops.iter().copied().enumerate().filter(|e| e.1 > 0).collect();
    g.sort_by(|a, b| b.1.cmp(&a.1));
    let g: Vec<String> = g.iter().take(10).map(|(o, n)| format!("{:02x}:{:.0}", o, *n as f64 / f)).collect();
    println!("    EE generic by opcode (per frame): {} | chain exits/frame hard/soft/limit/budget {:?} code stores {:.0}", g.join(" "), s.exits.map(|x| (x as f64 / f) as u64), s.code_stores as f64 / f);
    println!("    IOP: runs/frame {:.0} instrs/frame {:.0} idle-skipped cycles/frame {:.0} ns/instr {:.1}",
        sys.iop.runs as f64 / f, sys.iop.insns as f64 / f, sys.iop.idle_cycles as f64 / f, p.ns_iop as f64 / sys.iop.insns.max(1) as f64);
    const EV: [&str; 12] = ["hblank", "timer", "dmac", "hle", "ioptimer", "iopdma", "sif", "cdvd", "spu2", "sio2", "vif", "ipu"];
    let ev: Vec<String> = EV.iter().zip(p.events.iter()).filter(|e| *e.1 > 0).map(|(n, c)| format!("{n} {:.1}", *c as f64 / f)).collect();
    println!("    events/frame: {} | EE calls/frame {:.0} IOP calls/frame {:.0}", ev.join(", "), p.ee_calls as f64 / f, p.iop_calls as f64 / f);
    // Non-graphics ms per frame: worst 30-frame window.
    let side: Vec<f64> = per_frame.iter().map(|&(w, g)| w - g).collect();
    let mut worst = (0.0, 0);
    for i in 0..side.len().saturating_sub(30) {
        let a = side[i..i + 30].iter().sum::<f64>() / 30.0;
        if a > worst.0 {
            worst = (a, i);
        }
    }
    println!("    non-gfx ms/frame: avg {:.2}, worst 30-frame window {:.2} at frame {}", side.iter().sum::<f64>() / side.len().max(1) as f64, worst.0, worst.1);
    let w: Vec<String> = side.chunks(25).map(|c| format!("{:.1}", c.iter().sum::<f64>() / c.len() as f64)).collect();
    println!("    non-gfx ms/frame per 25 frames: {}", w.join(" "));
    if let Some(h) = &sys.ee.hot {
        let mut v: Vec<(&u32, &(u64, u64, u64))> = h.iter().collect();
        v.sort_by(|a, b| b.1 .2.cmp(&a.1 .2));
        let tot: u64 = h.values().map(|x| x.2).sum();
        let ntop: usize = std::env::var("HOT_N").ok().and_then(|s| s.parse().ok()).unwrap_or(25);
        println!("    hot EE blocks by host time (pc, execs/frame, cycles/frame, host ms/frame, share of block time):");
        for (pc, (n, c, t)) in v.iter().take(ntop) {
            println!("      {:08x} {:>10.0} {:>10.0} {:>7.2} {:5.1}%", pc, *n as f64 / f, *c as f64 / f, *t as f64 / 3.7e6 / f, *t as f64 * 100.0 / tot.max(1) as f64);
            let mut a = **pc;
            for _ in 0..12 {
                let op = sys.bus.peek32(a);
                println!("          {:08x}: {}", a, disassemble(op, a));
                a += 4;
                if op >> 26 == 2 || op >> 26 == 3 || (op >> 26 == 0 && (op & 0x3E) == 8) {
                    let op = sys.bus.peek32(a);
                    println!("          {:08x}: {}", a, disassemble(op, a));
                    break;
                }
            }
        }
    }
    if let Some(h) = &sys.ee.hard_hist {
        let mut v: Vec<(&u32, &u64)> = h.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        println!("    EE hard block exits by instruction (per frame):");
        for (op, n) in v.iter().take(12) {
            println!("      {:08x} {:>8.0}  {}", op, **n as f64 / f, disassemble(**op, 0));
        }
    }
    if let Some(h) = &sys.ee.io_hist {
        let mut v: Vec<(&u32, &u64)> = h.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let v: Vec<String> = v.iter().take(16).map(|(a, n)| format!("{:08x}:{:.0}", a, **n as f64 / f)).collect();
        println!("    EE I/O stores ending a chain (addr:per frame): {}", v.join(" "));
    }
    if let Some(h) = &sys.iop.hot {
        let mut v: Vec<(&u32, &u64)> = h.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        println!("    hot IOP pcs (instrs/frame):");
        for (pc, n) in v.iter().take(30) {
            println!("      {:08x} {:>10.0}  {}", pc, **n as f64 / f, disassemble(sys.bus.iop_peek32(**pc), **pc));
        }
    }
}

fn gfx_ns(sys: &System) -> u64 {
    use ps2_core::gs::prof::*;
    let g = &sys.bus.gs.prof.ns;
    g[P_DMA_VIF1] + g[P_DMA_GIF] + g[P_DMA_OTHER] + g[P_DISPLAY]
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
    let mut sysprof = false;
    let mut gsdump: Option<String> = None;
    let mut gsdump_ranges: Vec<(u32, u32, String)> = Vec::new();
    let mut fbhash_every: u32 = 0;
    let mut no_idle = false;
    let mut disc_path: Option<String> = None;
    let mut insert_at: Option<u32> = None;
    let mut eject_at: Option<u32> = None;
    let mut fastboot = false;
    let mut ee_break: Option<u32> = None;
    let mut cdvd_accurate = false;
    let mut live = false;
    let mut stop_on: Option<String> = None;
    let mut nvram_in: Option<String> = None;
    let mut nvram_out: Option<String> = None;
    let mut iop_find: Vec<u32> = Vec::new();
    let mut iop_dis: Vec<(u32, u32)> = Vec::new();
    let mut dump_ram: Option<String> = None;
    let mut tlb_dump = false;
    let mut ipu_trace = false;
    let mut wav: Option<String> = None;
    let mut audio: Vec<i16> = Vec::new();
    // --mc <file> / --mc1 <file>: memory card image for slot 0 / 1 (created formatted when the
    // file does not exist, or blank with --mc-blank; written back at the end if modified).
    let mut mc_files: [Option<String>; 2] = [None, None];
    let mut mc_blank = false;
    // --float accurate|fast: float mode of the EE FPU and the VUs (`System::set_float_accurate`).
    let mut float_accurate = false;
    let mut mc_trace: Option<usize> = None;
    // --gs loop|sync|async: split GS (gs::stream): back end in-process through the stream,
    // on a thread returning every picture, or on a thread pipelined (pictures and their
    // hashes are taken from the back end at the end).
    let mut gs_split: Option<String> = None;
    // --save-state <path> <frame>: write a save state once <frame> frames have run (and keep
    // running); --load-state <path>: continue from a save state (frame numbers stay absolute).
    let mut save_state: Option<(String, u32)> = None;
    let mut load_state: Option<String> = None;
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
            "--tlb" => tlb_dump = true,
            // --wav <name>: write the SPU2 output to target/audio/<name> (48 kHz stereo) and
            // print a level / spectrum summary.
            "--wav" => wav = args.next(),
            "--prof" => prof = true,
            "--sysprof" => sysprof = true,
            "--gsdump" => gsdump = args.next(),
            // --gsdump-range <first>:<end>:<file>: GS recording of frames first..end (exclusive),
            // starting with a state snapshot (repeatable, ranges must not overlap).
            "--gsdump-range" => {
                let s = args.next().unwrap_or_default();
                let mut it = s.splitn(3, ':');
                let a = it.next().and_then(|v| v.parse().ok()).expect("--gsdump-range first:end:file");
                let b = it.next().and_then(|v| v.parse().ok()).expect("--gsdump-range first:end:file");
                gsdump_ranges.push((a, b, it.next().expect("--gsdump-range first:end:file").to_string()));
            }
            "--no-idle" => no_idle = true,
            // --disc <image>: disc in the drive at power-on (or at --insert <frame>, like closing
            // the tray); --eject <frame> opens the tray; --fastboot skips menu and logo;
            // --cdvd-accurate uses the CAV / seek-distance drive timing; --live prints the TTYs
            // while running; --stop-on <text> ends the run when the EE TTY shows <text>.
            "--disc" => disc_path = args.next(),
            "--insert" => insert_at = args.next().and_then(|s| s.parse().ok()),
            "--eject" => eject_at = args.next().and_then(|s| s.parse().ok()),
            "--fastboot" => fastboot = true,
            // --ee-break <pc hex>: diagnostics, see FastBoot::debug_break.
            "--ee-break" => ee_break = args.next().and_then(|s| u32::from_str_radix(&s, 16).ok()),
            "--cdvd-accurate" => cdvd_accurate = true,
            "--float" => {
                float_accurate = match args.next().as_deref() {
                    Some("accurate") => true,
                    Some("fast") => false,
                    o => panic!("--float accurate|fast, got {o:?}"),
                }
            }
            "--live" => live = true,
            "--rpc-trace" => ps2_core::sif::RPC_TRACE.store(true, std::sync::atomic::Ordering::Relaxed),
            "--cdvd-trace" => ps2_core::iop::cdvd::TRACE.store(true, std::sync::atomic::Ordering::Relaxed),
            "--stop-on" => stop_on = args.next(),
            // --nvram <file>: mechacon NVRAM (1 KiB, console settings) at power-on;
            // --nvram-save <file>: write it at the end.
            "--nvram" => nvram_in = args.next(),
            "--nvram-save" => nvram_out = args.next(),
            // --dump-ram <prefix>: write <prefix>.ee (32 MiB) and <prefix>.iop (2 MiB) at the end.
            "--dump-ram" => dump_ram = args.next(),
            // --iop-find <imm hex>: IOP code with loads/stores using this 16-bit offset
            // (diagnostics); --iop-dis <addr hex>,<count>: disassemble IOP memory.
            "--iop-find" => iop_find.push(args.next().and_then(|s| u32::from_str_radix(&s, 16).ok()).unwrap_or(0)),
            "--iop-dis" => {
                let s = args.next().unwrap_or_default();
                let (a, n) = s.split_once(',').unwrap_or((&s, "32"));
                iop_dis.push((u32::from_str_radix(a, 16).unwrap_or(0), n.parse().unwrap_or(32)));
            }
            // --ipu-trace: log every IPU command.
            "--ipu-trace" => ipu_trace = true,
            // --watch <pc hex>[,<pc hex>...]: (with --mode step) print registers at these EE pcs.
            "--watch" => {
                for (i, s) in args.next().unwrap_or_default().split(',').take(4).enumerate() {
                    let v = u32::from_str_radix(s, 16).unwrap_or(0);
                    ps2_core::ee::cop0::WATCH_PCS[i].store(v, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // --sys-trace <ee cycle>: log EE syscalls from that time on.
            "--fault-trace" => ps2_core::ee::cop0::FAULT_TRACE.store(args.next().and_then(|s| s.parse().ok()).unwrap_or(1), std::sync::atomic::Ordering::Relaxed),
            "--sys-trace" => ps2_core::ee::cop0::SYSCALL_TRACE.store(args.next().and_then(|s| s.parse().ok()).unwrap_or(1), std::sync::atomic::Ordering::Relaxed),
            "--mc" => mc_files[0] = args.next(),
            "--mc1" => mc_files[1] = args.next(),
            "--mc-blank" => mc_blank = true,
            // --mc-trace <n>: print the first n SIO2 transfers (pad / card) at the end.
            "--mc-trace" => mc_trace = args.next().and_then(|s| s.parse().ok()),
            "--save-state" => {
                let p = args.next().expect("--save-state <path> <frame>");
                let n = args.next().and_then(|s| s.parse().ok()).expect("--save-state <path> <frame>");
                save_state = Some((p, n));
            }
            "--load-state" => load_state = args.next(),
            "--fbhash-every" => fbhash_every = args.next().and_then(|s| s.parse().ok()).unwrap_or(0),
            "--gs" => gs_split = args.next(),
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
    if cdvd_accurate {
        sys.bus.iop.cdvd.timing = ps2_core::iop::cdvd::Timing::Accurate;
    }
    sys.fast_boot.enabled = fastboot;
    sys.fast_boot.debug_break = ee_break;
    sys.set_float_accurate(float_accurate);
    let gs_async = gs_split.as_deref() == Some("async");
    match gs_split.as_deref() {
        None => {}
        Some("loop") => sys.bus.gs.set_remote(Some(ps2_core::gs::stream::LoopLink::new())),
        Some("sync") => sys.bus.gs.set_remote(Some(ps2_core::gs::stream::ThreadLink::spawn(true, 0, false))),
        Some("async") => sys.bus.gs.set_remote(Some(ps2_core::gs::stream::ThreadLink::spawn(false, 1, true))),
        Some(m) => panic!("--gs {m}: expected loop, sync or async"),
    }
    let disc = disc_path.as_ref().map(|p| ps2_core::disc::Disc::open(std::path::Path::new(p)).unwrap_or_else(|e| panic!("disc: {e}")));
    let mut disc = disc;
    if let Some(d) = &disc {
        println!("--- disc: {}", d.describe());
    }
    if insert_at.is_none() {
        if let Some(d) = disc.take() {
            sys.insert_disc(d);
        }
    }
    sys.boot_bios(&data);
    sys.bus.ipu.trace = ipu_trace;
    for (slot, f) in mc_files.iter().enumerate() {
        if let Some(f) = f {
            let card = match std::fs::read(f) {
                Ok(img) => ps2_core::iop::mcd::MemCard::from_image(&img).unwrap_or_else(|| panic!("{f}: not a memory card image")),
                Err(_) if mc_blank => ps2_core::iop::mcd::MemCard::new_blank(),
                Err(_) => ps2_core::iop::mcd::MemCard::new_formatted(),
            };
            sys.bus.iop.sio2.cards[slot] = Some(Box::new(card));
        }
    }
    sys.bus.iop.sio2.trace_on = mc_trace.is_some();
    if let Some(p) = &nvram_in {
        let n = std::fs::read(p).expect("read nvram");
        sys.bus.iop.cdvd.nvram[..n.len().min(1024)].copy_from_slice(&n[..n.len().min(1024)]);
    }
    let (mut tty_seen, mut itty_seen) = (0usize, 0usize);
    sys.bus.gs.prof.enabled = prof || sysprof;
    if sysprof {
        sys.prof.enabled = true;
        if std::env::args().any(|a| a == "--hot") {
            sys.ee.hot = Some(Default::default());
            sys.iop.hot = Some(Default::default());
            sys.ee.hard_hist = Some(Default::default());
            sys.ee.io_hist = Some(Default::default());
        }
    }
    let mut per_frame: Vec<(f64, f64)> = Vec::new();
    if gsdump.is_some() {
        sys.bus.gs.rec = Some(Vec::new());
    }
    sys.ee_mode = match mode.as_str() {
        "step" => ps2_core::system::EeMode::Step,
        "exact" => ps2_core::system::EeMode::BlockExact,
        _ => ps2_core::system::EeMode::Block,
    };
    // --no-idle: disable all EE idle / polling-loop fast-forwarding.
    sys.ee.idle_skip = !no_idle;
    let mut last_pc = 0;
    let sampler = std::env::args().any(|a| a == "--sample").then(|| {
        sys.prof.enabled = true;
        sys.ee.sample = true;
        Sampler::start()
    });
    let mut start = 0;
    if let Some(p) = &load_state {
        let data = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let t = std::time::Instant::now();
        sys.load_state(&data).unwrap_or_else(|e| panic!("{p}: {e}"));
        start = sys.frame as u32;
        println!("--- loaded state {p} ({} bytes, {:.0} ms): continuing at frame {start}", data.len(), t.elapsed().as_secs_f64() * 1e3);
    }
    let t0 = std::time::Instant::now();
    let (c0, s0) = (cpu::cycles(), tsc());
    for f in start..frames {
        sys.bus.pad_buttons = presses.iter().filter(|p| f >= p.0 && f < p.0 + 10).fold(0, |a, p| a | p.1);
        let (tf, g0) = (std::time::Instant::now(), gfx_ns(&sys));
        if f == std::env::var("SAMPLE_FROM").ok().and_then(|s| s.parse().ok()).unwrap_or(0) {
            SAMPLING.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if Some(f) == insert_at {
            if let Some(d) = disc.take() {
                println!("--- frame {f}: disc inserted (tray closed)");
                sys.insert_disc(d);
            }
        }
        if Some(f) == eject_at {
            println!("--- frame {f}: tray opened, disc {}", if sys.eject_disc().is_some() { "removed" } else { "absent" });
        }
        if wav.is_some() {
            sys.bus.iop.spu2.mix.audio.enabled = true;
        }
        if let Some(r) = gsdump_ranges.iter().find(|r| r.0 == f) {
            println!("--- frame {f}: GS recording for {} starts", r.2);
            sys.bus.gs.rec = Some(sys.bus.gs.snapshot_record());
        }
        // STALL_SECS=<s>: run the frame slice by slice; if it takes longer than <s> seconds of
        // wall time, dump EE/IOP RAM to target/gta3/stall.{ee,iop}, print the EE state and the
        // code around the EE pc, and stop.
        let stall_from: u32 = std::env::var("STALL_FROM").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        if let Some(lim) = std::env::var("STALL_SECS").ok().and_then(|s| s.parse::<f64>().ok()).filter(|_| f >= stall_from) {
            let f0 = sys.frame;
            let ts = std::time::Instant::now();
            let mut slices = 0u64;
            while sys.frame == f0 {
                ps2_core::vif::after_slice(&mut sys.bus);
                sys.run_slice();
                slices += 1;
                if ts.elapsed().as_secs_f64() > lim {
                    std::fs::write("target/gta3/stall.ee", &sys.bus.ram).ok();
                    std::fs::write("target/gta3/stall.iop", &sys.bus.iop.ram).ok();
                    for (n, v) in [(0, &sys.bus.vu0), (1, &sys.bus.vu1)] {
                        std::fs::write(format!("target/gta3/stall.vu{n}c"), &v.code).ok();
                        std::fs::write(format!("target/gta3/stall.vu{n}d"), &v.data).ok();
                        println!("VU{n} pc {:04x} tpc {:04x} cycles {} running {} vi {:04x?} fbrst {:x}", v.pc, v.tpc, v.cycles, v.running, v.vi, v.fbrst);
                    }
                    println!("--- stall in frame {f}: {slices} slices, cycle {} scanline {}", sys.bus.sched.now(), sys.scanline);
                    let g = &sys.ee.gpr;
                    for r in 0..32 {
                        print!("r{r}={:016x}{}", g[r] as u64, if r % 4 == 3 { "\n" } else { " " });
                    }
                    println!("EE pc {:08x} status {:08x} cause {:08x} epc {:08x} IOP pc {:08x}", sys.ee.pc, sys.ee.cop0[12], sys.ee.cop0[13], sys.ee.cop0[14], sys.iop.pc);
                    let pc = sys.ee.pc;
                    for k in 0..48u32 {
                        let a = (pc & !3).wrapping_sub(64).wrapping_add(4 * k);
                        println!("  {a:08x}: {}", disassemble(sys.bus.peek32(a), a));
                    }
                    print_gs(&sys);
                    println!("--- ipu: {}", sys.bus.ipu.describe());
                    println!("--- intc stat {:04x} mask {:04x} | d_stat {:08x}", sys.bus.intc.stat, sys.bus.intc.mask, sys.bus.dmac.stat);
                    std::process::exit(3);
                }
            }
            let (w, h) = sys.bus.gs.render_display(&mut sys.fb);
            sys.fb_width = w;
            sys.fb_height = h;
        } else {
            sys.run_frame();
        }
        if let Some(r) = gsdump_ranges.iter().find(|r| r.1 == f + 1) {
            if let Some(d) = sys.bus.gs.rec.take() {
                std::fs::write(&r.2, &d).expect("write gs dump");
                println!("--- wrote GS dump {} (frames {}..{}, {} bytes)", r.2, r.0, r.1, d.len());
            }
        }
        if wav.is_some() {
            let a = &mut sys.bus.iop.spu2.mix.audio;
            let n = a.take(usize::MAX);
            audio.extend_from_slice(&a.staging[..n * 2]);
        }
        per_frame.push((tf.elapsed().as_secs_f64() * 1e3, (gfx_ns(&sys) - g0) as f64 / 1e6));
        if let Some((p, n)) = &save_state {
            if f + 1 == *n {
                let t = std::time::Instant::now();
                let data = sys.save_state();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if let Some(d) = std::path::Path::new(p).parent() {
                    std::fs::create_dir_all(d).expect("create save state directory");
                }
                std::fs::write(p, &data).expect("write save state");
                println!("--- frame {n}: wrote state {p} ({} bytes, save {ms:.0} ms)", data.len());
            }
        }
        if live {
            if sys.bus.tty.len() > tty_seen {
                for l in String::from_utf8_lossy(&sys.bus.tty[tty_seen..]).lines() {
                    println!("[f{f} ee] {l}");
                }
                tty_seen = sys.bus.tty.len();
            }
            if sys.bus.iop.tty.len() > itty_seen {
                for l in String::from_utf8_lossy(&sys.bus.iop.tty[itty_seen..]).lines() {
                    println!("[f{f} iop] {l}");
                }
                itty_seen = sys.bus.iop.tty.len();
            }
        }
        if let Some(s) = &stop_on {
            if String::from_utf8_lossy(&sys.bus.tty).contains(s.as_str()) {
                println!("--- frame {f}: EE TTY shows {s:?}, stopping");
                break;
            }
        }
        if sys.ee.halted {
            println!("EE halted in frame {f}");
            break;
        }
        last_pc = sys.ee.pc;
        // PROGRESS_FROM=<frame>: one line per frame with wall time and EE counters (stderr).
        if let Some(pf) = std::env::var("PROGRESS_FROM").ok().and_then(|s| s.parse::<u32>().ok()) {
            if f >= pf {
                let s = &sys.ee.stats;
                let t = sys.bus.mmu.stats;
                eprintln!(
                    "[prog f{f}] {:.0} ms EE pc {:08x} IOP pc {:08x} blocks {} instrs {} decoded {} flushes {} code_stores {} idle_skips {} tlbw {} codeflush {} vu1 {} prims {} cyc {} cd {} vu1cyc {}",
                    per_frame.last().unwrap().0, sys.ee.pc, sys.iop.pc, s.blocks, s.instrs, s.decoded, s.flushes, s.code_stores, s.idle_skips, t.writes, t.code_flushes,
                    sys.bus.gs.stats[gs::STAT_VU1_RUNS], sys.bus.gs.stats[gs::STAT_PRIMS], sys.bus.sched.now(), sys.bus.iop.cdvd.drive.as_ref().map_or(0, |d| d.stats.sectors), sys.bus.vu1.cycles
                );
            }
        }
        if fbhash_every > 0 && (f + 1) % fbhash_every == 0 && !gs_async {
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
    let wall_emu = t0.elapsed().as_secs_f64();
    if let Some(st) = sys.bus.gs.remote_stats() {
        let back = sys.bus.gs.remote_finish().expect("GS back end");
        let wall = t0.elapsed().as_secs_f64();
        let ts = ps2_core::gs::stream::thread_last_stats();
        let n = frames.max(1) as f64;
        println!(
            "--- split GS: {} stream bytes ({:.0} KiB/frame), {} downloads ({} host yields), back end {} frames | emulation thread {:.2} ms/frame (waited {:.2}) | GS thread busy {:.2} ms/frame | drain {:.1} ms",
            st.bytes, st.bytes as f64 / 1024.0 / n, st.downloads, st.yields, back.frames,
            wall_emu * 1e3 / n, ts.wait_ns as f64 / 1e6 / n, ts.busy_ns as f64 / 1e6 / n, (wall - wall_emu) * 1e3
        );
        if gs_async {
            if let Some(h) = &back.hashes {
                for (i, x) in h.iter().enumerate() {
                    if fbhash_every > 0 && (i as u32 + 1) % fbhash_every == 0 {
                        println!("fbhash frame {}: {:016x}", i + 1, x);
                    }
                }
            }
            sys.fb = back.fb.clone();
            (sys.fb_width, sys.fb_height) = back.fb_size;
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let (c1, s1) = (cpu::cycles(), tsc());
    let share = if s1 > s0 && c1 > c0 { ((c1 - c0) as f64 / (s1 - s0) as f64).min(1.0) } else { 1.0 };
    println!("--- thread ran {:.0}% of the wall time (contention); scaled ms/frame below = wall x share", share * 100.0);
    println!("--- {frames} frames in {:.3} s ({:.2} ms/frame)", wall, wall * 1000.0 / frames.max(1) as f64);
    println!("--- EE mode {:?}: blocks {} instrs {} idle_cycles {} runs {}", sys.ee_mode, sys.ee.stats.blocks, sys.ee.stats.instrs, sys.ee.stats.idle_cycles, sys.ee.stats.runs);
    if fbhash {
        println!("--- fbhash {:016x}", fb_hash(sys.fb_width, sys.fb_height, &sys.fb));
    }
    {
        let m = &sys.bus.iop.spu2.mix;
        println!("--- audio: {} samples, hash {:016x}, key-ons {}/{}, irqs {}, ADMA blocks {}/{} underruns {}/{}", m.samples, m.hash, m.cores[0].keyons, m.cores[1].keyons, m.irq_count,
            m.cores[0].adma.blocks, m.cores[1].adma.blocks, m.cores[0].adma.underruns, m.cores[1].adma.underruns);
    }
    if let Some(name) = &wav {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("audio");
        std::fs::create_dir_all(&dir).expect("create target/audio");
        let file = std::path::Path::new(name).file_name().expect("wav file name");
        let p = dir.join(file);
        std::fs::write(&p, wav_bytes(&audio)).expect("write wav");
        println!("--- wrote {} ({} frames)", p.display(), audio.len() / 2);
        analyse_audio(&audio);
    }
    if tlb_dump {
        // EE TLB contents and MMU counters (`ee::tlb`).
        let s = sys.bus.mmu.stats;
        print!("--- {}", sys.bus.mmu.dump());
        println!(
            "--- TLB stats: writes {} reads {} probes {} | refills {} invalid {} modified {} addr errors {} | rebuilds {} code flushes {} slow {} | BadVAddr {:08x} EntryHi {:08x} Context {:08x}",
            s.writes, s.reads, s.probes, s.refills, s.invalid, s.modified, s.addr_errors, s.rebuilds, s.code_flushes, s.slow,
            sys.ee.cop0[8], sys.ee.cop0[10], sys.ee.cop0[4]
        );
    }
    print_gs_prof(&sys);
    print_sys_prof(&sys, frames, wall, &per_frame, share);
    if let Some(s) = sampler {
        print_samples(&sys, s.finish(), frames);
    }
    if let (Some(p), Some(r)) = (&gsdump, &sys.bus.gs.rec) {
        std::fs::write(p, r).expect("write gs dump");
        println!("--- wrote GS dump {p} ({} bytes)", r.len());
    }
    // --components: hashes of every part of the save state (find what diverges).
    if std::env::args().any(|a| a == "--components") {
        for (name, h) in sys.state_components() {
            println!("--- component {name:<12} {h:016x}");
        }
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
    if let Some(p) = &dump_ram {
        std::fs::write(format!("{p}.ee"), &sys.bus.ram).expect("dump");
        std::fs::write(format!("{p}.iop"), &sys.bus.iop.ram).expect("dump");
        std::fs::write(format!("{p}.spr"), &sys.bus.scratchpad).expect("dump");
        std::fs::write(format!("{p}.vu0c"), &sys.bus.vu0.code).expect("dump");
        std::fs::write(format!("{p}.vu0d"), &sys.bus.vu0.data).expect("dump");
        std::fs::write(format!("{p}.vu1c"), &sys.bus.vu1.code).expect("dump");
        std::fs::write(format!("{p}.vu1d"), &sys.bus.vu1.data).expect("dump");
        println!("--- vu1 pc {:04x} tpc {:04x} vi {:04x?}", sys.bus.vu1.pc, sys.bus.vu1.tpc, sys.bus.vu1.vi);
    }
    for imm in &iop_find {
        for a in (0..0x20_0000u32).step_by(4) {
            let op = sys.bus.iop_peek32(a);
            let o = op >> 26;
            if ((0x20..=0x2B).contains(&o) && op & 0xFFFF == *imm) || (matches!(o, 0x0F | 0x0D | 0x09) && op & 0xFFFF == *imm && (o != 0x0F || *imm >= 0x8000)) {
                println!("iop {a:08x}: {}", disassemble(op, a));
            }
        }
    }
    for (a, n) in &iop_dis {
        for k in 0..*n {
            let x = a + 4 * k;
            println!("  {x:08x}: {:08x}  {}", sys.bus.iop_peek32(x), disassemble(sys.bus.iop_peek32(x), x));
        }
    }
    if let Some(p) = &nvram_out {
        std::fs::write(p, &sys.bus.iop.cdvd.nvram).expect("write nvram");
    }
    println!("--- ipu: {}", sys.bus.ipu.describe());
    println!("--- vif0: {}\n--- vif1: {}", sys.bus.vif[0].describe(), sys.bus.vif[1].describe());
    println!("--- D0 chcr/madr/qwc/tadr {:08x} {:08x} {:08x} {:08x}", sys.bus.dmac.read(0x1000_8000), sys.bus.dmac.read(0x1000_8010), sys.bus.dmac.read(0x1000_8020), sys.bus.dmac.read(0x1000_8030));
    println!("--- intc stat {:04x} mask {:04x} | EE pc {:08x} status {:08x} cause {:08x} epc {:08x} | d_stat {:08x}", sys.bus.intc.stat, sys.bus.intc.mask, sys.ee.pc, sys.ee.cop0[12], sys.ee.cop0[13], sys.ee.cop0[14], sys.bus.dmac.stat);
    if let Ok(l) = ps2_core::iop::dma::LAST.lock() {
        for (c, s) in ps2_core::iop::dma::STARTS.iter().enumerate() {
            let n = s.load(std::sync::atomic::Ordering::Relaxed);
            if n > 0 {
                println!("--- iop dma ch{c}: starts {n} last t={} madr {:08x} bcr {:08x} chcr {:08x}", l[c].0, l[c].1, l[c].2, l[c].3);
            }
        }
    }
    if std::env::args().any(|a| a == "--spu-regs") {
        let s = &sys.bus.iop.spu2;
        for (i, a) in s.acc.iter().enumerate() {
            if a[0] + a[1] > 0 {
                println!("--- spu2 {:08x}: r {} w {} last {:04x} now {:04x}", 0x1F90_0000 + i * 2, a[0], a[1], a[2], s.regs[i]);
            }
        }
    }
    for (n, base) in [(3, 0x1000_B000u32), (4, 0x1000_B400), (5, 0x1000_C000), (6, 0x1000_C400)] {
        let r: Vec<String> = [0, 0x10, 0x20, 0x30].iter().map(|o| format!("{:08x}", sys.bus.dmac.read(base + o))).collect();
        println!("    D{n} chcr/madr/qwc/tadr {}", r.join(" "));
    }
    {
        let s = &sys.bus.sif;
        println!("    SIF fifo0 {} fifo1 {} words, smflg {:08x} msflg {:08x} ctrl {:08x}", s.fifo0.len(), s.fifo1.len(), s.smflg, s.msflg, s.ctrl);
    }
    if let Some(d) = &sys.bus.iop.cdvd.drive {
        let s = &d.stats;
        let cmds: Vec<String> = s.ncmds.iter().enumerate().filter(|e| *e.1 > 0).map(|(c, n)| format!("{c:02x}:{n}")).collect();
        println!(
            "--- cdvd: status {:02x} type {:02x} N-cmds [{}] sectors {} dma bytes {} seeks {} fast boot {:?}",
            d.status,
            sys.bus.iop.cdvd.disc_type_reg(),
            cmds.join(" "),
            s.sectors,
            s.dma_bytes,
            s.seeks,
            sys.fast_boot.started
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
    // DISASM=<from hex>-<to hex>: disassemble EE memory at the end (diagnostics).
    if let Ok(r) = std::env::var("DISASM") {
        let mut it = r.split('-').map(|s| u32::from_str_radix(s, 16).unwrap_or(0));
        let (lo, hi) = (it.next().unwrap_or(0), it.next().unwrap_or(0));
        for a in (lo..hi).step_by(4) {
            let op = sys.bus.peek32(a);
            println!("  {a:08x}: {op:08x}  {}", disassemble(op, a));
        }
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
    for (slot, f) in mc_files.iter().enumerate() {
        if let (Some(f), Some(c)) = (f, sys.bus.iop.sio2.cards[slot].as_ref()) {
            if c.dirty || !std::path::Path::new(f).exists() {
                std::fs::write(f, &c.raw).expect("write memory card");
                println!("--- memory card {slot} written to {f} (dirty pages: {})", c.dirty_bits.iter().map(|b| b.count_ones()).sum::<u32>());
            }
            if !c.unknown.is_empty() {
                println!("--- card {slot} unknown commands: {:02x?}", c.unknown);
            }
        }
    }
    if let Some(n) = mc_trace {
        for l in sys.bus.iop.sio2.trace.iter().take(n) {
            println!("sio2: {l}");
        }
    }
    if let Some(p) = png {
        write_png(std::path::Path::new(&p), &sys);
        println!("wrote {p}");
    }
}

/// `--sample`: a background thread samples the run-loop phase and the current EE block pc
/// every ~20 us (low overhead; time inside device work started by an EE store is attributed
/// to the storing block).
static SAMPLING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Sampler {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    h: std::thread::JoinHandle<std::collections::HashMap<(u32, u32), u64>>,
}

impl Sampler {
    fn start() -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = stop.clone();
        // WATCH_PCS=<seconds>: also print the hottest (phase, EE block pc) of every window.
        let watch = std::env::var("WATCH_PCS").ok().and_then(|s| s.parse::<u64>().ok());
        let h = std::thread::spawn(move || {
            let mut m = std::collections::HashMap::new();
            let mut win: std::collections::HashMap<(u32, u32), u64> = std::collections::HashMap::new();
            let mut tw = std::time::Instant::now();
            let mut t = std::time::Instant::now();
            while !s2.load(Relaxed) {
                if let Some(w) = watch {
                    if tw.elapsed().as_secs() >= w && !win.is_empty() {
                        let mut v: Vec<_> = win.drain().collect();
                        v.sort_by(|a, b| b.1.cmp(&a.1));
                        let tot: u64 = v.iter().map(|e| e.1).sum();
                        let s: Vec<String> = v.iter().take(12).map(|((p, pc), n)| format!("{p}:{pc:08x} {:.0}%", *n as f64 * 100.0 / tot as f64)).collect();
                        eprintln!("[watch] {}", s.join(" | "));
                        tw = std::time::Instant::now();
                    }
                }
                while t.elapsed().as_micros() < 20 {
                    std::hint::spin_loop();
                }
                t = std::time::Instant::now();
                if !SAMPLING.load(Relaxed) {
                    continue;
                }
                let ph = ps2_core::system::PROF_PHASE.load(Relaxed);
                let pc = if ph == 1 { ps2_core::ee::block::PROF_PC.load(Relaxed) } else { 0 };
                *m.entry((ph, pc)).or_insert(0u64) += 1;
                if watch.is_some() {
                    *win.entry((ph, pc)).or_insert(0u64) += 1;
                }
            }
            m
        });
        Sampler { stop, h }
    }
    fn finish(self) -> std::collections::HashMap<(u32, u32), u64> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.h.join().unwrap()
    }
}

fn print_samples(sys: &System, m: std::collections::HashMap<(u32, u32), u64>, frames: u32) {
    let tot: u64 = m.values().sum();
    let mut ph = [0u64; 5];
    for (&(p, _), &n) in &m {
        ph[p.min(4) as usize] += n;
    }
    let pct = |n: u64| n as f64 * 100.0 / tot.max(1) as f64;
    println!(
        "--- samples {tot}: EE {:.1}% IOP {:.1}% events {:.1}% display {:.1}% other {:.1}%",
        pct(ph[1]), pct(ph[2]), pct(ph[3]), pct(ph[4]), pct(ph[0])
    );
    let mut v: Vec<(u32, u64)> = m.iter().filter(|e| e.0 .0 == 1).map(|(k, n)| (k.1, *n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let n: usize = std::env::var("HOT_N").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    println!("    EE blocks by samples (pc, % of all samples, first instructions):");
    for (pc, c) in v.iter().take(n) {
        let ops: Vec<String> = (0..4).map(|k| disassemble(sys.bus.peek32(pc + 4 * k), pc + 4 * k)).collect();
        println!("      {:08x} {:5.2}%  {}", pc, pct(*c), ops.join(" ; "));
    }
    let _ = frames;
}

/// Share of the wall time this thread actually ran (CPU contention correction for the
/// profiles; 1.0 where unavailable).
#[cfg(windows)]
mod cpu {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn QueryThreadCycleTime(h: isize, cycles: *mut u64) -> i32;
    }
    pub fn cycles() -> u64 {
        let mut c = 0u64;
        unsafe {
            QueryThreadCycleTime(GetCurrentThread(), &mut c);
        }
        c
    }
}
#[cfg(not(windows))]
mod cpu {
    pub fn cycles() -> u64 {
        0
    }
}

fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// 16-bit PCM stereo WAV at 48 kHz.
fn wav_bytes(pcm: &[i16]) -> Vec<u8> {
    let data = pcm.len() as u32 * 2;
    let mut o = Vec::with_capacity(44 + data as usize);
    o.extend_from_slice(b"RIFF");
    o.extend_from_slice(&(36 + data).to_le_bytes());
    o.extend_from_slice(b"WAVEfmt ");
    o.extend_from_slice(&16u32.to_le_bytes());
    o.extend_from_slice(&1u16.to_le_bytes());
    o.extend_from_slice(&2u16.to_le_bytes());
    o.extend_from_slice(&48_000u32.to_le_bytes());
    o.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    o.extend_from_slice(&4u16.to_le_bytes());
    o.extend_from_slice(&16u16.to_le_bytes());
    o.extend_from_slice(b"data");
    o.extend_from_slice(&data.to_le_bytes());
    for s in pcm {
        o.extend_from_slice(&s.to_le_bytes());
    }
    o
}

/// Level / DC / clipping per channel, RMS per half second, and the spectrum of the loudest
/// half second (octave bands and the strongest DFT bins).
fn analyse_audio(pcm: &[i16]) {
    let frames = pcm.len() / 2;
    if frames == 0 {
        println!("--- audio analysis: no samples");
        return;
    }
    for (ch, name) in [(0usize, "L"), (1, "R")] {
        let x: Vec<f64> = (0..frames).map(|i| pcm[i * 2 + ch] as f64).collect();
        let mean = x.iter().sum::<f64>() / frames as f64;
        let rms = (x.iter().map(|v| v * v).sum::<f64>() / frames as f64).sqrt();
        let peak = x.iter().fold(0f64, |a, v| a.max(v.abs()));
        let clip = x.iter().filter(|v| v.abs() >= 32767.0).count();
        let nz = x.iter().filter(|v| **v != 0.0).count();
        println!("--- audio {name}: peak {peak:.0} ({:.1} dBFS) rms {rms:.1} ({:.1} dBFS) DC {mean:.2} clipped {clip} non-zero {:.1}%",
            20.0 * (peak.max(1.0) / 32768.0).log10(), 20.0 * (rms.max(1e-3) / 32768.0).log10(), nz as f64 * 100.0 / frames as f64);
    }
    let win = 24_000;
    let mono: Vec<f64> = (0..frames).map(|i| (pcm[i * 2] as f64 + pcm[i * 2 + 1] as f64) * 0.5).collect();
    let rms_of = |s: &[f64]| (s.iter().map(|v| v * v).sum::<f64>() / s.len().max(1) as f64).sqrt();
    let per: Vec<f64> = mono.chunks(win).map(rms_of).collect();
    let line: Vec<String> = per.iter().map(|r| format!("{:.0}", r)).collect();
    println!("--- audio rms per 0.5 s: {}", line.join(" "));
    let (best, _) = per.iter().enumerate().fold((0, -1.0), |a, (i, r)| if *r > a.1 { (i, *r) } else { a });
    let seg = &mono[best * win..(best * win + 8192).min(frames)];
    if seg.len() < 8192 {
        return;
    }
    // DFT of 8192 samples (Hann window), 5.86 Hz bins.
    let n = seg.len();
    let mut mag = vec![0f64; n / 2];
    for (k, m) in mag.iter_mut().enumerate().skip(1) {
        let (mut re, mut im) = (0.0, 0.0);
        let w = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        for (i, v) in seg.iter().enumerate() {
            let h = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos();
            re += v * h * (w * i as f64).cos();
            im -= v * h * (w * i as f64).sin();
        }
        *m = re * re + im * im;
    }
    let hz = |k: usize| k as f64 * 48_000.0 / n as f64;
    let total: f64 = mag.iter().sum();
    let mut bands = Vec::new();
    let mut lo = 31.25;
    while lo < 24_000.0 {
        let e: f64 = mag.iter().enumerate().filter(|(k, _)| hz(*k) >= lo && hz(*k) < lo * 2.0).map(|e| e.1).sum();
        bands.push(format!("{:.0}Hz:{:.1}%", lo, e * 100.0 / total.max(1e-9)));
        lo *= 2.0;
    }
    println!("--- audio spectrum of loudest 0.5 s (t={:.1} s), energy per octave: {}", best as f64 * 0.5, bands.join(" "));
    let mut idx: Vec<usize> = (1..n / 2).collect();
    idx.sort_by(|a, b| mag[*b].partial_cmp(&mag[*a]).unwrap());
    let mut peaks: Vec<usize> = Vec::new();
    for k in idx {
        if peaks.iter().all(|p| p.abs_diff(k) > 3) {
            peaks.push(k);
        }
        if peaks.len() == 8 {
            break;
        }
    }
    let p: Vec<String> = peaks.iter().map(|k| format!("{:.0}Hz", hz(*k))).collect();
    let centroid = mag.iter().enumerate().map(|(k, m)| hz(k) * m).sum::<f64>() / total.max(1e-9);
    println!("--- audio strongest bins: {} | spectral centroid {:.0} Hz", p.join(" "), centroid);
}
