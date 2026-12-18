//! Diagnostics over RAM dumps written by `bios --dump-ram`:
//!   memdis <dump> dis <addr hex> [count]       disassemble
//!   memdis <dump> imm <imm hex>                instructions with that 16-bit immediate
//!   memdis <dump> jal <target hex>             calls of a function
//!   memdis <dump> ref <addr hex>               lui/addiu|ori pairs forming an address
use ps2_core::ee::disasm::disassemble;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mem = std::fs::read(&a[1]).expect("dump");
    let w = |x: u32| -> u32 {
        let i = (x as usize & (mem.len() - 1)) & !3;
        u32::from_le_bytes(mem[i..i + 4].try_into().unwrap())
    };
    let hex = |s: &str| u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap();
    let n = mem.len() as u32;
    match a[2].as_str() {
        "dis" => {
            let s = hex(&a[3]);
            let c: u32 = a.get(4).map(|v| v.parse().unwrap()).unwrap_or(32);
            for k in 0..c {
                let x = s + 4 * k;
                println!("  {x:08x}: {:08x}  {}", w(x), disassemble(w(x), x));
            }
        }
        "imm" => {
            let v = hex(&a[3]);
            for x in (0..n).step_by(4) {
                let op = w(x);
                let o = op >> 26;
                if o >= 0x08 && o != 0x10 && o != 0x11 && o != 0x12 && op & 0xFFFF == v {
                    println!("{x:08x}: {}", disassemble(op, x));
                }
            }
        }
        "jal" => {
            let t = hex(&a[3]);
            let enc = 0x0C00_0000 | ((t >> 2) & 0x03FF_FFFF);
            for x in (0..n).step_by(4) {
                if w(x) == enc {
                    println!("{x:08x}: {}", disassemble(w(x), x));
                }
            }
        }
        "ref" => {
            let t = hex(&a[3]);
            for x in (0..n).step_by(4) {
                let op = w(x);
                if op >> 26 != 0x0F {
                    continue;
                }
                let r = (op >> 16) & 31;
                let hi = op << 16;
                for k in 1..12 {
                    let o2 = w(x + 4 * k);
                    let rs = (o2 >> 21) & 31;
                    let p = o2 >> 26;
                    if rs != r {
                        continue;
                    }
                    let lo = o2 & 0xFFFF;
                    let v = match p {
                        0x0D => hi | lo,
                        0x09 | 0x19 | 0x20..=0x3F => hi.wrapping_add(lo as i16 as i32 as u32),
                        _ => continue,
                    };
                    if v == t {
                        println!("{x:08x}: {} / {:08x}: {}", disassemble(op, x), x + 4 * k, disassemble(o2, x + 4 * k));
                    }
                }
            }
        }
        _ => eprintln!("unknown"),
    }
}
