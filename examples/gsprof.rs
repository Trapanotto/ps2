//! Sampling profiler for the GS (Windows only): replays a `bios --gsdump` recording on a worker
//! thread and samples its instruction pointer every millisecond; prints the hottest source
//! functions (symbols from the COFF symbol table of the GNU-toolchain executable):
//! `cargo run --release --example gsprof --
//!  <dump> [--from N] [--frames M] [--reps R]`.

#[cfg(not(windows))]
fn main() {
    eprintln!("gsprof: Windows only");
}

#[cfg(windows)]
fn main() {
    win::main();
}

#[cfg(windows)]
mod win {
    use ps2_core::gs::replay::replay_frame;
    use ps2_core::gs::Gs;
    use std::collections::HashMap;
    use std::ffi::{c_void, CStr};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    #[repr(C, align(16))]
    struct Context([u8; 1232]);

    #[repr(C)]
    struct LineInfo {
        size: u32,
        key: *mut c_void,
        line: u32,
        file: *const i8,
        addr: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn GetCurrentProcess() -> isize;
        fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
        fn SuspendThread(h: isize) -> u32;
        fn ResumeThread(h: isize) -> u32;
        fn GetThreadContext(h: isize, c: *mut Context) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
    }

    /// Symbols of this executable from its COFF symbol table (the GNU toolchain keeps one;
    /// dbghelp cannot read its DWARF): sorted (runtime address, name).
    fn coff_symbols() -> Vec<(u64, String)> {
        let exe = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let u16_ = |o: usize| u16::from_le_bytes([exe[o], exe[o + 1]]) as usize;
        let u32_ = |o: usize| u32::from_le_bytes(exe[o..o + 4].try_into().unwrap()) as usize;
        let pe = u32_(0x3C);
        let fh = pe + 4;
        let nsec = u16_(fh + 2);
        let symtab = u32_(fh + 8);
        let nsym = u32_(fh + 12);
        let opt = u16_(fh + 16);
        let sec0 = fh + 20 + opt;
        let strtab = symtab + nsym * 18;
        let base = unsafe { GetModuleHandleW(std::ptr::null()) } as u64;
        let mut v = Vec::new();
        let mut i = 0;
        while symtab != 0 && i < nsym {
            let o = symtab + i * 18;
            let secn = u16_(o + 12) as i16;
            let aux = exe[o + 17] as usize;
            if secn > 0 && (secn as usize) <= nsec {
                let name = if u32_(o) == 0 {
                    let so = strtab + u32_(o + 4);
                    let end = exe[so..].iter().position(|&b| b == 0).unwrap();
                    String::from_utf8_lossy(&exe[so..so + end]).into_owned()
                } else {
                    let raw = &exe[o..o + 8];
                    let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
                    String::from_utf8_lossy(&raw[..end]).into_owned()
                };
                let va = u32_(sec0 + (secn as usize - 1) * 40 + 12) as u64;
                v.push((base + va + u32_(o + 8) as u64, name));
            }
            i += 1 + aux;
        }
        v.sort();
        v
    }

    /// Shorten a mangled Rust name: the last path components without the hash.
    fn short_name(m: &str) -> String {
        if !m.starts_with("_ZN") {
            return m.to_string();
        }
        let b = m.as_bytes();
        let mut i = 3;
        let mut parts = Vec::new();
        while i < b.len() && b[i].is_ascii_digit() {
            let mut n = 0;
            while i < b.len() && b[i].is_ascii_digit() {
                n = n * 10 + (b[i] - b'0') as usize;
                i += 1;
            }
            parts.push(&m[i.min(m.len())..(i + n).min(m.len())]);
            i += n;
        }
        parts.retain(|p| !(p.starts_with('h') && p.len() == 17));
        let k = parts.len().saturating_sub(3);
        parts[k..].join("::")
    }

    #[link(name = "dbghelp")]
    extern "system" {
        fn SymSetOptions(o: u32) -> u32;
        fn SymInitialize(p: isize, path: *const i8, invade: i32) -> i32;
        fn SymFromAddr(p: isize, a: u64, disp: *mut u64, info: *mut u8) -> i32;
        fn SymGetLineFromAddr64(p: isize, a: u64, disp: *mut u32, line: *mut LineInfo) -> i32;
    }

    pub fn main() {
        let args: Vec<String> = std::env::args().collect();
        let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).and_then(|s| s.parse::<u32>().ok());
        let from = get("--from").unwrap_or(0);
        let frames = get("--frames").unwrap_or(u32::MAX);
        let reps = get("--reps").unwrap_or(1);
        let dump = std::fs::read(&args[1]).expect("read dump");
        // Prefix (unsampled).
        let mut gs = Gs::new();
        let mut pos = 0;
        let mut out = Vec::new();
        for _ in 0..from {
            replay_frame(&mut gs, &dump, &mut pos, &mut out);
        }
        let done = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let d2 = done.clone();
        let worker = std::thread::spawn(move || {
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            for _ in 0..reps {
                let mut g = gs.clone();
                let mut p = pos;
                let mut o = Vec::new();
                for _ in 0..frames {
                    if replay_frame(&mut g, &dump, &mut p, &mut o).is_none() {
                        break;
                    }
                }
            }
            d2.store(true, Ordering::SeqCst);
        });
        let tid = rx.recv().unwrap();
        let h = unsafe { OpenThread(0x0002 | 0x0008 | 0x0040, 0, tid) };
        assert!(h != 0, "OpenThread");
        let mut samples: Vec<u64> = Vec::new();
        let mut ctx = Box::new(Context([0; 1232]));
        while !done.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
            unsafe {
                if SuspendThread(h) == u32::MAX {
                    break;
                }
                ctx.0[0x30..0x34].copy_from_slice(&0x0010_0001u32.to_le_bytes());
                if GetThreadContext(h, &mut *ctx) != 0 {
                    samples.push(u64::from_le_bytes(ctx.0[0xF8..0x100].try_into().unwrap()));
                }
                ResumeThread(h);
            }
        }
        worker.join().unwrap();
        let total = samples.len().max(1) as f64;
        println!("{} samples", samples.len());
        let p = unsafe { GetCurrentProcess() };
        unsafe {
            SymSetOptions(0x10 | 0x2);
            SymInitialize(p, std::ptr::null(), 1);
        }
        let syms = coff_symbols();
        println!("{} COFF symbols", syms.len());
        let mut by_fn: HashMap<String, usize> = HashMap::new();
        let mut by_line: HashMap<String, usize> = HashMap::new();
        let mut cache: HashMap<u64, (String, String)> = HashMap::new();
        for &a in &samples {
            let (f, l) = cache
                .entry(a)
                .or_insert_with(|| unsafe {
                    let mut buf = vec![0u8; 88 + 1024];
                    buf[0..4].copy_from_slice(&88u32.to_le_bytes());
                    buf[80..84].copy_from_slice(&1024u32.to_le_bytes());
                    let mut disp = 0u64;
                    let k = syms.partition_point(|s| s.0 <= a);
                    let f = if k > 0 && a - syms[k - 1].0 < 0x10_0000 {
                        short_name(&syms[k - 1].1)
                    } else if SymFromAddr(p, a, &mut disp, buf.as_mut_ptr()) != 0 {
                        CStr::from_ptr(buf[84..].as_ptr() as *const i8).to_string_lossy().into_owned()
                    } else {
                        format!("{a:#x}")
                    };
                    let mut li = LineInfo { size: 40, key: std::ptr::null_mut(), line: 0, file: std::ptr::null(), addr: 0 };
                    let mut d = 0u32;
                    let l = if SymGetLineFromAddr64(p, a, &mut d, &mut li) != 0 {
                        let file = CStr::from_ptr(li.file).to_string_lossy().into_owned();
                        let short = file.rsplit(['\\', '/']).take(2).collect::<Vec<_>>();
                        format!("{}/{}:{}", short.get(1).unwrap_or(&""), short[0], li.line)
                    } else {
                        "?".into()
                    };
                    (f, l)
                })
                .clone();
            *by_fn.entry(f).or_default() += 1;
            *by_line.entry(l).or_default() += 1;
        }
        for (title, m, k) in [("functions", &by_fn, 25), ("lines", &by_line, 60)] {
            println!("--- {title}");
            let mut v: Vec<_> = m.iter().collect();
            v.sort_by(|a, b| b.1.cmp(a.1));
            for (name, n) in v.into_iter().take(k) {
                println!("{:6.2}%  {}", *n as f64 * 100.0 / total, name);
            }
        }
    }
}
