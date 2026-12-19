//! Writes the EE TLB self-test boot images (`ps2_core::tlbtest`) to target/:
//! tlbtest.bin (60 iterations, hot code remapped in each) and tlbtest-long.bin
//! (20000 iterations, remap every 256th: lets the JIT compile and run the loop).
//!
//!   cargo run --release --example gen_tlbtest
//!   cargo run --release --example bios -- target/tlbtest.bin 6 --tlb    # "tlbtest: OK"
//!   node tools/wasm-bench.mjs web/ps2_core.wasm verify target/tlbtest-long.bin 120
fn main() {
    std::fs::create_dir_all("target").expect("target/");
    for (name, rom) in [("tlbtest.bin", ps2_core::tlbtest::rom()), ("tlbtest-long.bin", ps2_core::tlbtest::rom_opts(20000, 256))] {
        let path = format!("target/{name}");
        std::fs::write(&path, &rom).expect("write");
        println!("wrote {path} ({} bytes)", rom.len());
    }
}
