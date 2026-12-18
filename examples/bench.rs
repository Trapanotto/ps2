//! Rough timing breakdown for web/demo.elf: `cargo run --release --example bench`.
//!
//! `--hash`: determinism check instead — load web/demo.elf, run 120 frames and print the
//! machine state hash (`System::state_hash`) plus a checksum of the last frame.
//! `--loops`: only the CPU loop timings (repeat with `--reps N`, the minimum is printed;
//! `--step` runs them through the reference per-instruction loop instead of blocks).
//! `--raw`: `Ee::step` / `Ee::run` called directly in a tight loop.
//! `--disasm <ram dump> <hex address> <count>`: disassemble guest code from a RAM image.

use std::time::Instant;

fn fb_checksum(fb: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in fb {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args
        .iter()
        .position(|a| a == "--reps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    if let Some(i) = args.iter().position(|a| a == "--disasm") {
        // --disasm <ram dump> <hex address> <count>: list guest code from a RAM image.
        let ram = std::fs::read(&args[i + 1]).expect("ram dump");
        let a0 = u32::from_str_radix(args[i + 2].trim_start_matches("0x"), 16).expect("address");
        let n: u32 = args.get(i + 3).and_then(|s| s.parse().ok()).unwrap_or(32);
        for k in 0..n {
            let a = a0 + 4 * k;
            let p = (a & 0x1FF_FFFF) as usize;
            let w = u32::from_le_bytes(ram[p..p + 4].try_into().unwrap());
            println!("{a:08x}: {w:08x}  {}", ps2_core::ee::disasm::disassemble(w, a));
        }
        return;
    }
    if args.iter().any(|a| a == "--hash") {
        let elf = std::fs::read("web/demo.elf").expect("run gen_demo first");
        let mut sys = ps2_core::system::System::new();
        sys.load_elf(&elf).expect("load");
        let t = Instant::now();
        for _ in 0..120 {
            sys.run_frame();
        }
        println!(
            "demo 120 frames: {:.1} ms | state hash {:016x} | frame checksum {:016x} | cycles {}",
            t.elapsed().as_secs_f64() * 1000.0,
            sys.state_hash(),
            fb_checksum(&sys.fb),
            sys.bus.sched.now()
        );
        if std::env::var_os("EE_STATS").is_some() {
            eprintln!("{:?} hle {}", sys.ee.stats, sys.bus.hle.enabled);
        }
        return;
    }
    if args.iter().any(|a| a == "--raw") {
        raw_steps();
        raw_blocks();
        return;
    }
    if args.iter().any(|a| a == "--loops") {
        cpu_loops(reps);
        return;
    }
    let elf = std::fs::read("web/demo.elf").expect("run gen_demo first");
    let mut sys = ps2_core::system::System::new();
    sys.load_elf(&elf).expect("load");
    for _ in 0..5 {
        sys.run_frame();
    }
    let n = 60;

    let mut total = f64::MAX;
    let mut cycles = 0;
    for _ in 0..reps {
        let t = Instant::now();
        let c0 = sys.bus.sched.now();
        for _ in 0..n {
            sys.run_frame();
        }
        total = total.min(t.elapsed().as_secs_f64() * 1000.0 / n as f64);
        cycles = (sys.bus.sched.now() - c0) / n as u64;
    }

    let packet = sys.bus.ram[0x10_1000..0x10_1000 + 18 * 16].to_vec();
    let t = Instant::now();
    for _ in 0..n {
        sys.bus.gs.gif_transfer(&packet);
    }
    let gs = t.elapsed().as_secs_f64() * 1000.0 / n as f64;

    let mut fb = Vec::new();
    let t = Instant::now();
    for _ in 0..n {
        sys.bus.gs.render_display(&mut fb);
    }
    let disp = t.elapsed().as_secs_f64() * 1000.0 / n as f64;

    raw_steps();
    cpu_loops(reps);
    println!("frame total {total:.2} ms ({cycles} cycles) | GS draw {gs:.2} ms | display {disp:.2} ms | CPU+rest {:.2} ms", total - gs - disp);
}

/// Time guest loops patched over the demo (HLE mode, demo interrupts still fire).
/// `cpi` = EE cycles per instruction of the loop body, used to derive ns/instr from the
/// cycle count (frames are cycle-bounded, so instructions = cycles / cpi).
#[allow(dead_code)]
pub fn cpu_loops(reps: usize) {
    use ps2_core::system::System;
    let time = |name: &str, words: &[u32], cpi: f64| {
        let elf = std::fs::read("web/demo.elf").unwrap();
        let mut best = f64::MAX;
        let mut ns = 0.0;
        for _ in 0..reps.max(1) {
            let mut sys = System::new();
            sys.load_elf(&elf).unwrap();
            for (i, w) in words.iter().enumerate() {
                sys.bus.write32(0x20_0000 + 4 * i as u32, *w);
            }
            sys.ee.set_pc(0x20_0000);
            if std::env::args().any(|a| a == "--step") {
                sys.ee_mode = ps2_core::system::EeMode::Step;
            }
            let c0 = sys.bus.sched.now();
            let t = Instant::now();
            for _ in 0..30 {
                sys.run_frame();
            }
            let el = t.elapsed().as_secs_f64();
            let ms = el * 1000.0 / 30.0;
            if ms < best {
                best = ms;
                ns = el * 1e9 / ((sys.bus.sched.now() - c0) as f64 / cpi);
            }
        }
        println!("{name}: {best:.2} ms/frame ({ns:.2} ns/instr)");
    };
    // j self; nop
    time("j/nop", &[0x0808_0000, 0], 1.0);
    // lui t1,0x1200 ; L: ld t0,0x1000(t1) ; andi t0,t0,8 ; j L ; nop
    time("gs poll", &[0x3C09_1200, 0xDD28_1000, 0x3108_0008, 0x0808_0001, 0], 5.0 / 4.0);
    // L: addiu t0,t0,1 ; addu t2,t0,t0 ; j L ; nop
    time("alu", &[0x2508_0001, 0x0108_5021, 0x0808_0000, 0], 1.0);
    // lui t1,0x0030 ; L: ld t0,0(t1) ; sd t0,8(t1) ; j L ; nop
    time("ram ld/sd", &[0x3C09_0030, 0xDD28_0000, 0xFD28_0008, 0x0808_0001, 0], 6.0 / 4.0);
    // Longer ALU block: 14 ALU ops + bne/nop back edge (16 instructions, 16 cycles).
    // L: addiu t0,t0,1 ; xor t1,t1,t0 ; sll t2,t0,3 ; addu t3,t3,t2 ; or t4,t4,t1 ;
    //    subu t5,t3,t4 ; slt t6,t5,t0 ; andi t7,t0,0xff ; daddu s0,s0,t3 ; srl s1,t1,2 ;
    //    addiu s2,s2,-1 ; sltu s3,s2,t0 ; nor s4,t1,t0 ; dsll s5,t3,4 ; bne t0,zero,L ; nop
    time(
        "alu16",
        &[
            0x2508_0001, 0x0128_4826, 0x0008_50C0, 0x016A_5821, 0x0189_6025, 0x016C_6823, 0x01A8_702A,
            0x310F_00FF, 0x020B_802D, 0x0009_8882, 0x2652_FFFF, 0x0248_982B, 0x0128_A027, 0x000B_A938,
            0x1500_FFF1, 0,
        ],
        1.0,
    );
}

/// `Ee::run` (block engine) called directly, without the system loop.
#[allow(dead_code)]
pub fn raw_blocks() {
    use ps2_core::{bus::Bus, ee::Ee};
    let progs: [(&str, &[u32]); 2] = [
        ("alu4", &[0x2508_0001, 0x0108_5021, 0x0808_0000, 0]),
        (
            "alu16",
            &[
                0x2508_0001, 0x0128_4826, 0x0008_50C0, 0x016A_5821, 0x0189_6025, 0x016C_6823, 0x01A8_702A,
                0x310F_00FF, 0x020B_802D, 0x0009_8882, 0x2652_FFFF, 0x0248_982B, 0x0128_A027, 0x000B_A938,
                0x1500_FFF1, 0,
            ],
        ),
    ];
    for (name, words) in progs {
        let mut bus = Bus::new();
        bus.hle.enabled = true;
        let mut ee = Ee::new();
        for (i, w) in words.iter().enumerate() {
            bus.write32(0x20_0000 + 4 * i as u32, *w);
        }
        ee.set_pc(0x20_0000);
        ee.cop0[12] = 0;
        let t = Instant::now();
        let mut c = 0u64;
        while c < 50_000_000 {
            let n = ee.run(&mut bus, u64::MAX, u64::MAX, u64::MAX) as u64;
            bus.sched.advance(n);
            c += n;
        }
        println!("raw run {name}: {:.2} ns/instr", t.elapsed().as_secs_f64() * 1e9 / c as f64);
    }
}

#[allow(dead_code)]
pub fn raw_steps() {
    use ps2_core::{bus::Bus, ee::Ee};
    for status in [0x7001_0C01u32, 0] {
        let mut bus = Bus::new();
        bus.hle.enabled = true;
        let mut ee = Ee::new();
        bus.write32(0x20_0000, 0x0808_0000);
        ee.set_pc(0x20_0000);
        ee.cop0[12] = status;
        let t = Instant::now();
        let mut c = 0u64;
        for _ in 0..50_000_000u32 {
            c += ee.step(&mut bus) as u64;
        }
        println!("raw step status={status:08x}: {:.2} ns/instr ({c})", t.elapsed().as_secs_f64() * 1e9 / 5e7);
    }
}
