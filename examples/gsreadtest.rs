//! Writes the GS local->host test program (`ps2_core::gs::readtest`) as an ELF and runs it in
//! software: `cargo run --release --example gsreadtest -- [out.elf]`
//! (default target/agent-gpu/readback.elf). Load the ELF in the browser with either renderer;
//! the EE console must print the same "readback <hash>" line as this run.

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "target/agent-gpu/readback.elf".into());
    let (elf, steps) = ps2_core::gs::readtest::build();
    std::fs::write(&out, &elf).expect("write elf");
    println!("wrote {out} ({} bytes, {} steps)", elf.len(), steps.len());
    let mut sys = ps2_core::system::System::new();
    sys.load_elf(&elf).expect("load");
    for f in 0..30 {
        sys.run_frame();
        let tty = String::from_utf8_lossy(&sys.bus.tty).to_string();
        if tty.contains('\n') {
            println!("frame {f}: {}", tty.trim_end());
            // The result buffers, for byte comparisons against a browser run.
            let r = ps2_core::gs::readtest::RESULTS as usize;
            let n = 9 * ps2_core::gs::readtest::RESULT_STRIDE as usize;
            let bin = out.replace(".elf", "") + "_sw.bin";
            std::fs::write(&bin, &sys.bus.ram[r..r + n]).expect("write results");
            println!("wrote {bin}");
            return;
        }
    }
    println!("no output; pc={:08x} tty={:?}", sys.ee.pc, String::from_utf8_lossy(&sys.bus.tty));
}
