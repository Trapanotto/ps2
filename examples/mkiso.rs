//! ISO 9660 image builder (see `ps2_core::disc::mkiso`).
//!
//!   cargo run --release --example mkiso -- <out.iso> [options] <file>[=<ISO PATH>] ...
//!
//! Options:
//!   --udf               add a UDF volume recognition sequence (the drive then reports a DVD)
//!   --sectors <n>       pad the image to n sectors of 2048 bytes (sparse tail)
//!   --at <PATH>=<lba>   place the file stored as PATH at a fixed LBA
//!   --layer1 <lba>      dual layer: layer 1 starts at this LBA
//!   --volid <id>        volume identifier (default PS2TEST)
//!   --cnf <text>        add a SYSTEM.CNF with this content (`\n` for line breaks)
//!
//! Files are stored under their file name in upper case unless `=<ISO PATH>` is given.

use ps2_core::disc::mkiso::{build, Options};

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("usage: mkiso <out.iso> [options] <file>[=<ISO PATH>] ...");
    let mut opt = Options::default();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--udf" => opt.udf_vrs = true,
            "--sectors" => opt.total_sectors = args.next().and_then(|s| s.parse().ok()),
            "--layer1" => opt.layer1_start = args.next().and_then(|s| s.parse().ok()),
            "--volid" => opt.volume_id = args.next().unwrap_or_default(),
            "--at" => {
                let s = args.next().unwrap_or_default();
                let (p, l) = s.split_once('=').expect("--at PATH=LBA");
                opt.placements.push((p.to_string(), l.parse().expect("LBA")));
            }
            "--cnf" => {
                let t = args.next().unwrap_or_default().replace("\\n", "\r\n");
                files.push(("SYSTEM.CNF".into(), t.into_bytes()));
            }
            _ => {
                let (src, name) = match a.split_once('=') {
                    Some((s, n)) => (s.to_string(), n.to_string()),
                    None => {
                        let n = std::path::Path::new(&a).file_name().unwrap().to_string_lossy().to_ascii_uppercase();
                        (a.clone(), n)
                    }
                };
                let data = std::fs::read(&src).unwrap_or_else(|e| panic!("{src}: {e}"));
                files.push((name, data));
            }
        }
    }
    let img = build(&files, &opt).unwrap_or_else(|e| panic!("mkiso: {e}"));
    img.write_to(std::path::Path::new(&out)).expect("write image");
    println!("wrote {out}: {} sectors ({} bytes)", img.total_sectors, img.total_sectors * 2048);
    for (p, l, s) in &img.files {
        println!("  {p:<24} LBA {l:>9} size {s}");
    }
}
