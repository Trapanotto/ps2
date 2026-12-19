//! Static coverage report for a PS2 disc image (or a bare EE ELF): which instructions, kernel
//! syscalls, VU micro-ops and hardware registers does the software use that this emulator
//! does not implement, only stubs, or only handles on a slow path?
//!
//!   elfscan <disc.iso | file.elf> [--out report.md] [--boot NAME] [--no-space]
//!
//! Everything is read in place (the ISO through the crate's own ISO 9660 reader); nothing is
//! extracted to disk. The report contains names, counts, addresses and single opcode words
//! only. Opcode classification calls the emulator itself:
//!   * the EE interpreter / IOP interpreter are run on one representative word per opcode on
//!     several random machine states (reserved-instruction exception => unimplemented; no
//!     observable effect on any state => stub / no-op),
//!   * the block interpreter and EE JIT decoders are queried through `ps2_core::coverage`,
//!   * the VU interpreter / VU1 JIT are queried the same way,
//!   * hardware addresses are probed on a fresh `Bus` (does `io_unknown` record them?).
use ps2_core::bus::Bus;
use ps2_core::coverage;
use ps2_core::disc::iso::{Entry, Iso};
use ps2_core::disc::{self, FileSource, SectorSource};
use ps2_core::ee::cop0::{CAUSE, COUNT, RANDOM, STATUS};
use ps2_core::ee::disasm::disassemble;
use ps2_core::ee::Ee;
use ps2_core::iop::cpu::IopCpu;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

// ------------------------------------------------------------------------------------------
// small helpers

fn rnd(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 16) as u32
}

fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn mib(n: u64) -> String {
    format!("{:.1} MiB", n as f64 / 1048576.0)
}

// ------------------------------------------------------------------------------------------
// ELF

#[derive(Clone, Debug)]
struct Seg {
    vaddr: u32,
    off: usize,
    filesz: usize,
    memsz: usize,
    flags: u32,
}

#[derive(Clone, Debug)]
struct Sect {
    name: String,
    stype: u32,
    flags: u32,
    addr: u32,
    off: usize,
    size: usize,
}

struct Elf {
    data: Vec<u8>,
    etype: u16,
    entry: u32,
    segs: Vec<Seg>,
    sects: Vec<Sect>,
}

fn parse_elf(data: Vec<u8>) -> Result<Elf, String> {
    if data.len() < 0x34 || &data[0..4] != b"\x7fELF" {
        return Err("not an ELF".into());
    }
    let etype = le16(&data, 0x10);
    let entry = le32(&data, 0x18);
    let phoff = le32(&data, 0x1C) as usize;
    let shoff = le32(&data, 0x20) as usize;
    let phentsize = le16(&data, 0x2A) as usize;
    let phnum = le16(&data, 0x2C) as usize;
    let shentsize = le16(&data, 0x2E) as usize;
    let shnum = le16(&data, 0x30) as usize;
    let shstrndx = le16(&data, 0x32) as usize;
    let mut segs = Vec::new();
    if phentsize >= 0x20 {
        for i in 0..phnum {
            let p = phoff + i * phentsize;
            if p + 0x20 > data.len() {
                break;
            }
            if le32(&data, p) == 1 {
                segs.push(Seg {
                    off: le32(&data, p + 4) as usize,
                    vaddr: le32(&data, p + 8),
                    filesz: le32(&data, p + 16) as usize,
                    memsz: le32(&data, p + 20) as usize,
                    flags: le32(&data, p + 24),
                });
            }
        }
    }
    let mut sects = Vec::new();
    if shentsize >= 0x28 && shoff != 0 && shoff + shnum * shentsize <= data.len() {
        let stroff = if shstrndx < shnum { le32(&data, shoff + shstrndx * shentsize + 16) as usize } else { 0 };
        for i in 0..shnum {
            let h = shoff + i * shentsize;
            let nm = stroff + le32(&data, h) as usize;
            let name = if nm < data.len() { cstr(&data[nm..]) } else { String::new() };
            sects.push(Sect {
                name,
                stype: le32(&data, h + 4),
                flags: le32(&data, h + 8),
                addr: le32(&data, h + 12),
                off: le32(&data, h + 16) as usize,
                size: le32(&data, h + 20) as usize,
            });
        }
    }
    Ok(Elf { data, etype, entry, segs, sects })
}

// ------------------------------------------------------------------------------------------
// opcode canonicalisation and naming

const BC: [&str; 4] = ["x", "y", "z", "w"];

fn cop0_reg(r: u32) -> String {
    match r {
        0 => "Index".into(),
        1 => "Random".into(),
        2 => "EntryLo0".into(),
        3 => "EntryLo1".into(),
        4 => "Context".into(),
        5 => "PageMask".into(),
        6 => "Wired".into(),
        8 => "BadVAddr".into(),
        9 => "Count".into(),
        10 => "EntryHi".into(),
        11 => "Compare".into(),
        12 => "Status".into(),
        13 => "Cause".into(),
        14 => "EPC".into(),
        15 => "PRId".into(),
        16 => "Config".into(),
        23 => "BadPAddr".into(),
        24 => "Debug".into(),
        25 => "Perf".into(),
        28 => "TagLo".into(),
        29 => "TagHi".into(),
        30 => "ErrorEPC".into(),
        n => format!("c0r{n}"),
    }
}

fn vu_ctrl_reg(r: u32) -> String {
    match r {
        0..=15 => format!("VI{r}"),
        16 => "Status".into(),
        17 => "MAC".into(),
        18 => "Clip".into(),
        20 => "R".into(),
        21 => "I".into(),
        22 => "Q".into(),
        23 => "P".into(),
        26 => "TPC".into(),
        27 => "CMSAR0".into(),
        28 => "FBRST".into(),
        29 => "VPU_STAT".into(),
        31 => "CMSAR1".into(),
        n => format!("ctrl{n}"),
    }
}

/// Name of the VU upper-table instruction with funct bits / special index in `op`.
fn vu_upper_name(op: u32) -> String {
    let f = op & 0x3F;
    let bc = BC[(op & 3) as usize];
    let s = |n: &str| n.to_string();
    match f {
        0..=3 => format!("VADD{bc}"),
        4..=7 => format!("VSUB{bc}"),
        8..=0xB => format!("VMADD{bc}"),
        0xC..=0xF => format!("VMSUB{bc}"),
        0x10..=0x13 => format!("VMAX{bc}"),
        0x14..=0x17 => format!("VMINI{bc}"),
        0x18..=0x1B => format!("VMUL{bc}"),
        0x1C => s("VMULq"),
        0x1D => s("VMAXi"),
        0x1E => s("VMULi"),
        0x1F => s("VMINIi"),
        0x20 => s("VADDq"),
        0x21 => s("VMADDq"),
        0x22 => s("VADDi"),
        0x23 => s("VMADDi"),
        0x24 => s("VSUBq"),
        0x25 => s("VMSUBq"),
        0x26 => s("VSUBi"),
        0x27 => s("VMSUBi"),
        0x28 => s("VADD"),
        0x29 => s("VMADD"),
        0x2A => s("VMUL"),
        0x2B => s("VMAX"),
        0x2C => s("VSUB"),
        0x2D => s("VMSUB"),
        0x2E => s("VOPMSUB"),
        0x2F => s("VMINI"),
        0x3C..=0x3F => {
            let idx = ((op >> 4) & 0x7C) | (op & 3);
            match idx {
                0x00..=0x03 => format!("VADDA{bc}"),
                0x04..=0x07 => format!("VSUBA{bc}"),
                0x08..=0x0B => format!("VMADDA{bc}"),
                0x0C..=0x0F => format!("VMSUBA{bc}"),
                0x10..=0x13 => format!("VITOF{}", [0, 4, 12, 15][(op & 3) as usize]),
                0x14..=0x17 => format!("VFTOI{}", [0, 4, 12, 15][(op & 3) as usize]),
                0x18..=0x1B => format!("VMULA{bc}"),
                0x1C => s("VMULAq"),
                0x1D => s("VABS"),
                0x1E => s("VMULAi"),
                0x1F => s("VCLIP"),
                0x20 => s("VADDAq"),
                0x21 => s("VMADDAq"),
                0x22 => s("VADDAi"),
                0x23 => s("VMADDAi"),
                0x24 => s("VSUBAq"),
                0x25 => s("VMSUBAq"),
                0x26 => s("VSUBAi"),
                0x27 => s("VMSUBAi"),
                0x28 => s("VADDA"),
                0x29 => s("VMADDA"),
                0x2A => s("VMULA"),
                0x2C => s("VSUBA"),
                0x2D => s("VMSUBA"),
                0x2E => s("VOPMULA"),
                0x2F => s("VNOP"),
                _ => "UNDEF".into(),
            }
        }
        _ => "UNDEF".into(),
    }
}

/// Name of the VU lower instruction (the 7-bit opcode and, for 0x40, funct/special index).
fn vu_lower_name(op: u32) -> String {
    let s = |n: &str| n.to_string();
    match op >> 25 {
        0x00 => s("LQ"),
        0x01 => s("SQ"),
        0x04 => s("ILW"),
        0x05 => s("ISW"),
        0x08 => s("IADDIU"),
        0x09 => s("ISUBIU"),
        0x10 => s("FCEQ"),
        0x11 => s("FCSET"),
        0x12 => s("FCAND"),
        0x13 => s("FCOR"),
        0x14 => s("FSEQ"),
        0x15 => s("FSSET"),
        0x16 => s("FSAND"),
        0x17 => s("FSOR"),
        0x18 => s("FMEQ"),
        0x1A => s("FMAND"),
        0x1B => s("FMOR"),
        0x1C => s("FCGET"),
        0x20 => s("B"),
        0x21 => s("BAL"),
        0x24 => s("JR"),
        0x25 => s("JALR"),
        0x28 => s("IBEQ"),
        0x29 => s("IBNE"),
        0x2C => s("IBLTZ"),
        0x2D => s("IBGTZ"),
        0x2E => s("IBLEZ"),
        0x2F => s("IBGEZ"),
        0x40 => match op & 0x3F {
            0x30 => s("IADD"),
            0x31 => s("ISUB"),
            0x32 => s("IADDI"),
            0x34 => s("IAND"),
            0x35 => s("IOR"),
            0x3C..=0x3F => {
                let idx = ((op >> 4) & 0x7C) | (op & 3);
                match idx {
                    0x30 => s("MOVE"),
                    0x31 => s("MR32"),
                    0x34 => s("LQI"),
                    0x35 => s("SQI"),
                    0x36 => s("LQD"),
                    0x37 => s("SQD"),
                    0x38 => s("DIV"),
                    0x39 => s("SQRT"),
                    0x3A => s("RSQRT"),
                    0x3B => s("WAITQ"),
                    0x3C => s("MTIR"),
                    0x3D => s("MFIR"),
                    0x3E => s("ILWR"),
                    0x3F => s("ISWR"),
                    0x40 => s("RNEXT"),
                    0x41 => s("RGET"),
                    0x42 => s("RINIT"),
                    0x43 => s("RXOR"),
                    0x64 => s("MFP"),
                    0x68 => s("XTOP"),
                    0x69 => s("XITOP"),
                    0x6C => s("XGKICK"),
                    0x70 => s("ESADD"),
                    0x71 => s("ERSADD"),
                    0x72 => s("ELENG"),
                    0x73 => s("ERLENG"),
                    0x74 => s("EATANxy"),
                    0x75 => s("EATANxz"),
                    0x76 => s("ESUM"),
                    0x78 => s("ESQRT"),
                    0x79 => s("ERSQRT"),
                    0x7A => s("ERCPR"),
                    0x7B => s("WAITP"),
                    0x7C => s("ESIN"),
                    0x7D => s("EATAN"),
                    0x7E => s("EEXP"),
                    _ => "UNDEF".into(),
                }
            }
            _ => "UNDEF".into(),
        },
        _ => "UNDEF".into(),
    }
}

/// True for lower-table names that are EFU (P register) operations.
fn is_efu(name: &str) -> bool {
    matches!(
        name,
        "ESADD" | "ERSADD" | "ELENG" | "ERLENG" | "EATANxy" | "EATANxz" | "ESUM" | "ESQRT" | "ERSQRT" | "ERCPR" | "ESIN" | "EATAN" | "EEXP"
    )
}

fn cop2_name(op: u32) -> String {
    let fmt = (op >> 21) & 31;
    let rt = (op >> 16) & 31;
    let rd = (op >> 11) & 31;
    match fmt {
        1 => format!("QMFC2{}", if op & 1 != 0 { ".I" } else { "" }),
        2 => format!("CFC2 {}", vu_ctrl_reg(rd)),
        5 => format!("QMTC2{}", if op & 1 != 0 { ".I" } else { "" }),
        6 => format!("CTC2 {}", vu_ctrl_reg(rd)),
        8 => ["BC2F", "BC2T", "BC2FL", "BC2TL"].get(rt as usize).unwrap_or(&"BC2?").to_string(),
        0x10..=0x1F => {
            let f = op & 0x3F;
            let macro_lower = (0x40u32 << 25) | (op & 0x7C0) | f;
            match f {
                0x38 => "VCALLMS".into(),
                0x39 => "VCALLMSR".into(),
                0x30 | 0x31 | 0x32 | 0x34 | 0x35 => format!("V{}", vu_lower_name(macro_lower)),
                0x3C..=0x3F if (((op >> 4) & 0x7C) | (op & 3)) >= 0x30 => format!("V{}", vu_lower_name(macro_lower)),
                _ => {
                    let n = vu_upper_name(op);
                    if n == "UNDEF" {
                        "VUNDEF".into()
                    } else {
                        n
                    }
                }
            }
        }
        _ => "COP2?".into(),
    }
}

fn cop1_name(op: u32) -> String {
    let fmt = (op >> 21) & 31;
    let f = op & 0x3F;
    let rt = (op >> 16) & 31;
    let fs = (op >> 11) & 31;
    match fmt {
        0 => "MFC1".into(),
        2 => format!("CFC1 fcr{fs}"),
        4 => "MTC1".into(),
        6 => format!("CTC1 fcr{fs}"),
        8 => ["BC1F", "BC1T", "BC1FL", "BC1TL"].get(rt as usize).unwrap_or(&"BC1?").to_string(),
        0x10 => match f {
            0 => "ADD.S",
            1 => "SUB.S",
            2 => "MUL.S",
            3 => "DIV.S",
            4 => "SQRT.S",
            5 => "ABS.S",
            6 => "MOV.S",
            7 => "NEG.S",
            0x16 => "RSQRT.S",
            0x18 => "ADDA.S",
            0x19 => "SUBA.S",
            0x1A => "MULA.S",
            0x1C => "MADD.S",
            0x1D => "MSUB.S",
            0x1E => "MADDA.S",
            0x1F => "MSUBA.S",
            0x24 => "CVT.W.S",
            0x28 => "MAX.S",
            0x29 => "MIN.S",
            0x30 => "C.F.S",
            0x32 => "C.EQ.S",
            0x34 => "C.LT.S",
            0x36 => "C.LE.S",
            _ => "COP1.S?",
        }
        .into(),
        0x14 => match f {
            0x20 => "CVT.S.W".into(),
            _ => "COP1.W?".into(),
        },
        _ => "COP1?".into(),
    }
}

fn cop0_name(op: u32) -> String {
    let rs = (op >> 21) & 31;
    let rt = (op >> 16) & 31;
    let rd = (op >> 11) & 31;
    match rs {
        0 => format!("MFC0 {}", cop0_reg(rd)),
        4 => format!("MTC0 {}", cop0_reg(rd)),
        8 => ["BC0F", "BC0T", "BC0FL", "BC0TL"].get(rt as usize).unwrap_or(&"BC0?").to_string(),
        0x10..=0x1F => match op & 0x3F {
            1 => "TLBR".into(),
            2 => "TLBWI".into(),
            6 => "TLBWR".into(),
            8 => "TLBP".into(),
            0x10 => "RFE".into(),
            0x18 => "ERET".into(),
            0x38 => "EI".into(),
            0x39 => "DI".into(),
            f => format!("COP0.CO?{f:02x}"),
        },
        _ => "COP0?".into(),
    }
}

/// Canonical representative of the opcode `op` (operand fields replaced by fixed values, only
/// the fields that select the operation kept).
fn canon(op: u32) -> u32 {
    let p = op >> 26;
    let rs = (op >> 21) & 31;
    let rt = (op >> 16) & 31;
    let rd = (op >> 11) & 31;
    let sa = (op >> 6) & 31;
    let f = op & 63;
    let r = |p: u32, rs: u32, rt: u32, rd: u32, sa: u32, f: u32| (p << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | f;
    let i = |p: u32, rs: u32, rt: u32, imm: u32| (p << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF);
    match p {
        0 => {
            if op == 0 {
                0
            } else {
                r(0, 4, 5, 6, 3, f)
            }
        }
        1 => i(1, 4, rt, 4),
        2 | 3 => (p << 26) | 0x100,
        4 | 5 | 0x14 | 0x15 => i(p, 4, 5, 4),
        6 | 7 | 0x16 | 0x17 => i(p, 4, 0, 4),
        8..=0xE | 0x18 | 0x19 => i(p, 4, 5, 0x123),
        0xF => i(p, 0, 5, 0x123),
        0x10 => match rs {
            0 | 4 => r(p, rs, 5, rd, 0, 0),
            8 => i(p, rs, rt, 4),
            0x10..=0x1F => r(p, 0x10, 0, 0, 0, f),
            _ => r(p, rs, 5, 6, 0, 0),
        },
        0x11 => match rs {
            0 | 4 => r(p, rs, 5, 6, 0, 0),
            2 | 6 => r(p, rs, 5, rd, 0, 0),
            8 => i(p, rs, rt, 4),
            0x10 | 0x14 => r(p, rs, 5, 6, 7, f),
            _ => r(p, rs, 5, 6, 7, 0),
        },
        0x12 => match rs {
            1 | 5 => r(p, rs, 5, 6, 0, op & 1),
            2 | 6 => r(p, rs, 5, rd, 0, 0),
            8 => i(p, rs, rt, 4),
            0x10..=0x1F => {
                if f == 0x38 || f == 0x39 {
                    r(p, 0x1F, 0, 0, 0, f)
                } else {
                    let keep_sa = if (0x3C..=0x3F).contains(&f) { sa } else { 5 };
                    r(p, 0x1F, 3, 4, keep_sa, f)
                }
            }
            _ => r(p, rs, 5, 6, 0, 0),
        },
        0x1C => match f {
            0x08 | 0x09 | 0x28 | 0x29 | 0x30 => r(p, 4, 5, 6, sa, f),
            _ => r(p, 4, 5, 6, 3, f),
        },
        0x2F | 0x33 => i(p, 4, rt, 0x20),
        0x13 | 0x1D | 0x30 | 0x32 | 0x34 | 0x35 | 0x38 | 0x3A | 0x3B | 0x3C | 0x3D => p << 26,
        _ => i(p, 4, 5, 0x20),
    }
}

/// Mnemonic for the canonical word `c`.
fn mnemonic(c: u32) -> String {
    match c >> 26 {
        0x10 => cop0_name(c),
        0x11 => cop1_name(c),
        0x12 => cop2_name(c),
        0x1C if c & 63 == 0x30 => match (c >> 6) & 31 {
            0 => "PMFHL.LW".into(),
            1 => "PMFHL.UW".into(),
            2 => "PMFHL.SLW".into(),
            3 => "PMFHL.LH".into(),
            4 => "PMFHL.SH".into(),
            _ => "?pmfhl".into(),
        },
        0x2F => format!("CACHE op{:02x}", (c >> 16) & 31),
        0x33 => format!("PREF hint{}", (c >> 16) & 31),
        _ => {
            let d = disassemble(c, 0x0010_0000);
            if d.starts_with(".word") {
                format!("?{:02x}/{:02x}", c >> 26, c & 63)
            } else {
                d.split_whitespace().next().unwrap_or("?").to_uppercase()
            }
        }
    }
}

fn named(n: &str) -> bool {
    !(n.starts_with('?') || n.ends_with('?') || n.contains("COP2?") || n == "MMI" || n == "RFE" || n == "VUNDEF" || n.starts_with("COP0.CO?"))
}

fn class_of(c: u32) -> &'static str {
    match c >> 26 {
        0 => "SPECIAL",
        1 => "REGIMM",
        0x10 => "COP0",
        0x11 => "COP1",
        0x12 => "COP2",
        0x1C => "MMI",
        0x2F | 0x33 => "CACHE/PREF",
        2..=7 | 0x14..=0x17 => "branch/jump",
        0x1A | 0x1B | 0x22 | 0x26 | 0x2A | 0x2C | 0x2D | 0x2E => "unaligned",
        0x1E | 0x1F | 0x36 | 0x3E => "128-bit/COP2 mem",
        0x20..=0x3F => "load/store",
        _ => "ALU/imm",
    }
}

// ------------------------------------------------------------------------------------------
// probing the interpreters

#[derive(Clone, Debug, Default)]
struct Probe {
    trials: u32,
    ri: u32,
    changed: u32,
    other_exc: u32,
}

impl Probe {
    fn status(&self) -> &'static str {
        if self.trials == 0 {
            "-"
        } else if self.ri == self.trials {
            "RESERVED"
        } else if self.changed == 0 && self.other_exc == 0 {
            "NO-EFFECT"
        } else {
            "ok"
        }
    }
}

const EE_BASE: u32 = 0x8000_1000;

fn ee_snapshot(ee: &Ee, bus: &mut Bus) -> Vec<u128> {
    let mut o = Vec::new();
    o.extend(ee.gpr.iter().copied());
    o.push(ee.hi);
    o.push(ee.lo);
    o.push(ee.sa as u128);
    o.extend(ee.fpr.iter().map(|&x| x as u128));
    o.push(ee.facc as u128);
    o.push(ee.fcr31 as u128);
    for (i, &c) in ee.cop0.iter().enumerate() {
        if i != COUNT && i != RANDOM && i != CAUSE {
            o.push(c as u128);
        }
    }
    {
        let v = &bus.vu0;
        for r in 0..32 {
            for k in 0..4 {
                o.push(v.vf[r][k] as u128);
            }
        }
        o.extend(v.vi.iter().map(|&x| x as u128));
        o.extend(v.acc.iter().map(|&x| x as u128));
        o.extend([v.q, v.p, v.i, v.r, v.mac, v.status, v.clip, v.tpc, v.cmsar as u32, v.fbrst, v.running as u32].map(|x| x as u128));
    }
    for k in 0..64 {
        o.push(bus.read128(0x0010_0000 + k * 16));
    }
    {
        let u = &bus.vu1;
        o.extend([u.cmsar as u128, u.tpc as u128, u.running as u128, u.cycles as u128, u.pc as u128]);
        o.push(bus.vu0.data.iter().fold(0u128, |a, &b| a.wrapping_mul(131).wrapping_add(b as u128)));
    }
    let d = bus.mmu.dump();
    o.push(d.len() as u128);
    o.push(d.bytes().fold(0u128, |a, b| a.wrapping_mul(31).wrapping_add(b as u128)));
    o
}

/// One trial: returns (exception code if the instruction raised one, state changed).
fn ee_trial(op: u32, seed: u64) -> (Option<u32>, bool) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut ee = Ee::new();
    let mut bus = Bus::new();
    bus.mmu.install_flat();
    bus.write32(EE_BASE, op);
    bus.write32(EE_BASE + 4, 0);
    ee.cop0[STATUS] = 0x7000_0000;
    for r in 1..32 {
        let v = ((rnd(&mut s) as u128) << 96) | ((rnd(&mut s) as u128) << 64) | ((rnd(&mut s) as u128) << 32) | rnd(&mut s) as u128;
        ee.gpr[r] = if seed % 3 == 0 { v & 0xFFFF } else { v };
    }
    // Base register of canonical loads/stores: aligned RAM address.
    ee.gpr[4] = 0x8010_0000u128 + 0x40 * (seed as u128 % 4);
    // Trap probes: equal operands, then a signed-less-than pair.
    if seed % 6 == 2 {
        ee.gpr[4] = 4;
        ee.gpr[5] = 4;
    } else if seed % 6 == 5 {
        ee.gpr[4] = 3;
        ee.gpr[5] = 5;
    }
    for r in 0..32 {
        ee.fpr[r] = 0x3F00_0000 | (rnd(&mut s) & 0x00FF_FFFF) | (rnd(&mut s) & 0x8000_0000);
    }
    ee.facc = 0x4000_0000 | (rnd(&mut s) & 0xFFFF);
    // Alternate the FPU condition bit / EIE / a zero rt so compare, DI/EI and conditional moves
    // change state in at least one trial.
    ee.fcr31 = if seed % 2 == 0 { 1 << 23 } else { 0 };
    if seed % 2 == 1 {
        ee.cop0[STATUS] |= 1 << 16;
    }
    if seed % 4 == 1 {
        ee.gpr[5] = 0;
    }
    ee.hi = ((rnd(&mut s) as u128) << 64) | rnd(&mut s) as u128;
    ee.lo = ((rnd(&mut s) as u128) << 64) | rnd(&mut s) as u128;
    ee.sa = rnd(&mut s) & 0x7F;
    ee.cop0[0] = rnd(&mut s) & 0x1F;
    for r in 0..32 {
        for k in 0..4 {
            bus.vu0.vf[r][k] = 0x3F00_0000 | (rnd(&mut s) & 0x00FF_FFFF);
        }
    }
    bus.vu0.vf[0] = [0, 0, 0, 0x3F80_0000];
    for r in 1..16 {
        bus.vu0.vi[r] = (rnd(&mut s) & 0x3F) as u16 + 1;
    }
    bus.vu0.acc = [0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000];
    bus.vu0.q = 0x3F80_0000;
    bus.vu0.i = 0x4000_0000;
    for k in 0..64 {
        bus.write128(0x0010_0000 + k * 16, ((rnd(&mut s) as u128) << 64) | rnd(&mut s) as u128);
    }
    ee.set_pc(EE_BASE);
    let before = ee_snapshot(&ee, &mut bus);
    ee.step(&mut bus);
    let exc = if ee.cop0[STATUS] & 2 != 0 { Some((ee.cop0[CAUSE] >> 2) & 31) } else { None };
    let after = ee_snapshot(&ee, &mut bus);
    let ctl_changed = (ee.pc, ee.next_pc, ee.branch_pending, ee.halted) != (EE_BASE + 4, EE_BASE + 8, false, false);
    (exc, before != after || ctl_changed)
}

fn tally(trial: impl Fn(u64) -> (Option<u32>, bool)) -> Probe {
    let mut p = Probe::default();
    for seed in 1..=8u64 {
        let (exc, ch) = trial(seed);
        p.trials += 1;
        match exc {
            Some(10) => p.ri += 1,
            Some(_) => p.other_exc += 1,
            None => {}
        }
        if ch && exc.is_none() {
            p.changed += 1;
        }
    }
    p
}

fn probe_ee(op: u32) -> Probe {
    tally(|s| ee_trial(op, s))
}

fn iop_trial(op: u32, seed: u64) -> (Option<u32>, bool) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut cpu = IopCpu::new();
    let mut bus = Bus::new();
    bus.iop.ram[0x1000..0x1004].copy_from_slice(&op.to_le_bytes());
    bus.iop.ram[0x1004..0x1008].copy_from_slice(&0u32.to_le_bytes());
    for r in 1..32 {
        cpu.gpr[r] = if seed % 3 == 0 { rnd(&mut s) & 0xFFFF } else { rnd(&mut s) };
    }
    cpu.gpr[4] = 0x2000 + 0x40 * (seed as u32 % 4);
    cpu.hi = rnd(&mut s);
    cpu.lo = rnd(&mut s);
    cpu.cop0[12] = 0;
    cpu.pc = 0x1000;
    cpu.next_pc = 0x1004;
    for b in bus.iop.ram[0x2000..0x2200].iter_mut() {
        *b = rnd(&mut s) as u8;
    }
    let snap = |c: &IopCpu, b: &Bus| -> Vec<u32> {
        let mut o: Vec<u32> = c.gpr.to_vec();
        o.push(c.hi);
        o.push(c.lo);
        o.extend(c.cop0.iter().enumerate().filter(|(i, _)| *i != 13).map(|(_, &x)| x));
        o.extend(b.iop.ram[0x2000..0x2200].chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        o
    };
    let before = snap(&cpu, &bus);
    cpu.step(&mut bus);
    let exc = if cpu.pc == 0x8000_0080 || cpu.pc == 0xBFC0_0180 { Some((cpu.cop0[13] >> 2) & 31) } else { None };
    let after = snap(&cpu, &bus);
    let ctl = (cpu.pc, cpu.next_pc, cpu.delay_slot) != (0x1004, 0x1008, false);
    (exc, before != after || ctl)
}

fn probe_iop(op: u32) -> Probe {
    tally(|s| iop_trial(op, s))
}

/// Instructions that legitimately have no observable effect in this model.
fn legit_noeffect(name: &str) -> bool {
    if name.starts_with("CACHE") || name.starts_with("PREF") {
        return true;
    }
    matches!(name, "SYNC" | "VXGKICK" | "RFE" | "NOP" | "WAITQ" | "WAITP" | "VNOP" | "VWAITQ" | "VWAITP" | "CTC2 VPU_STAT" | "CTC2 TPC" | "CTC2 MAC" | "CTC2 P" | "BC0F" | "BC0FL" | "MTC0 Count" | "MTC0 Cause")
        || name.starts_with("MTC0 PRId")
        || name.starts_with("MTC0 Random")
        || name.starts_with("MTC0 BadVAddr")
        || (name.starts_with("CTC1 fcr") && name != "CTC1 fcr31")
        || name.starts_with("CTC2 VI0")
        || name.starts_with("CTC2 ctrl")
}

// ------------------------------------------------------------------------------------------
// instruction statistics

#[derive(Clone, Default)]
struct KeyStat {
    count: u64,
    first: Vec<u32>,
    sample: u32,
}

#[derive(Clone)]
struct KeyInfo {
    name: String,
    class: &'static str,
    probe: Probe,
    blk: String,
    jit: &'static str,
    jit_translatable: bool,
    blk_exit: bool,
    blk_kind: u8,
}

fn ee_key_info(rep: u32) -> KeyInfo {
    let info = coverage::ee_info(rep, 0x0010_0000);
    KeyInfo {
        class: class_of(rep),
        probe: probe_ee(rep),
        blk: info.handler,
        jit: info.jit,
        jit_translatable: info.jit_translatable,
        blk_exit: info.exits_block,
        blk_kind: info.kind,
        name: mnemonic(rep),
    }
}

fn interp_verdict(k: &KeyInfo) -> String {
    let s = k.probe.status();
    if s == "NO-EFFECT" && legit_noeffect(&k.name) {
        "ok (architectural no-op)".into()
    } else {
        s.to_string()
    }
}

fn is_bad(k: &KeyInfo) -> bool {
    match k.probe.status() {
        "RESERVED" => true,
        "NO-EFFECT" => !legit_noeffect(&k.name),
        _ => false,
    }
}

struct EeScan {
    keys: BTreeMap<u32, KeyStat>,
    total_words: u64,
    exec_ranges: Vec<(u32, u32)>,
    words: Vec<(u32, u32)>, // (addr, op)
}

fn scan_exec(elf: &Elf, flags_mask: u32) -> Vec<(u32, Vec<u8>)> {
    let mut v = Vec::new();
    if flags_mask == 1 {
        // Prefer executable sections (SHF_EXECINSTR): a single RWX PT_LOAD often also holds
        // .data/.rodata, which would be decoded as instructions otherwise.
        for s in &elf.sects {
            if s.flags & 4 != 0 && s.stype == 1 && s.size > 0 && s.off + s.size <= elf.data.len() {
                v.push((s.addr, elf.data[s.off..s.off + s.size].to_vec()));
            }
        }
        if !v.is_empty() {
            return v;
        }
    }
    for s in &elf.segs {
        if s.flags & flags_mask != 0 && s.filesz > 0 && s.off + s.filesz <= elf.data.len() {
            v.push((s.vaddr, elf.data[s.off..s.off + s.filesz].to_vec()));
        }
    }
    v
}

fn collect_words(chunks: &[(u32, Vec<u8>)]) -> EeScan {
    let mut keys: BTreeMap<u32, KeyStat> = BTreeMap::new();
    let mut words = Vec::new();
    let mut total = 0u64;
    let mut ranges = Vec::new();
    for (base, d) in chunks {
        ranges.push((*base, base + d.len() as u32));
        for (i, w) in d.chunks_exact(4).enumerate() {
            let op = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let a = base + 4 * i as u32;
            let k = keys.entry(canon(op)).or_default();
            k.count += 1;
            if k.first.len() < 3 {
                k.first.push(a);
            }
            if k.sample == 0 {
                k.sample = op;
            }
            total += 1;
            words.push((a, op));
        }
    }
    EeScan { keys, total_words: total, exec_ranges: ranges, words }
}

// ------------------------------------------------------------------------------------------
// syscalls

fn syscall_name(n: u32) -> &'static str {
    match n {
        1 => "ResetEE",
        2 => "SetGsCrt",
        4 => "Exit",
        6 => "LoadExecPS2",
        7 => "ExecPS2",
        10 => "AddSbusIntcHandler",
        11 => "RemoveSbusIntcHandler",
        12 => "Interrupt2Iop",
        13 => "SetVTLBRefillHandler",
        14 => "SetVCommonHandler",
        15 => "SetVInterruptHandler",
        16 => "AddIntcHandler",
        17 => "RemoveIntcHandler",
        18 => "AddDmacHandler",
        19 => "RemoveDmacHandler",
        20 => "EnableIntc",
        21 => "DisableIntc",
        22 => "EnableDmac",
        23 => "DisableDmac",
        24 => "SetAlarm",
        25 => "iSetAlarm",
        26 => "ReleaseAlarm",
        27 => "iReleaseAlarm",
        28 => "iEnableIntc",
        29 => "iDisableIntc",
        30 => "iEnableDmac",
        31 => "iDisableDmac",
        32 => "CreateThread",
        33 => "DeleteThread",
        34 => "StartThread",
        35 => "ExitThread",
        36 => "ExitDeleteThread",
        37 => "TerminateThread",
        38 => "iTerminateThread",
        39 => "DisableDispatchThread",
        40 => "EnableDispatchThread",
        41 => "ChangeThreadPriority",
        42 => "iChangeThreadPriority",
        43 => "RotateThreadReadyQueue",
        44 => "iRotateThreadReadyQueue",
        45 => "ReleaseWaitThread",
        46 => "iReleaseWaitThread",
        47 => "GetThreadId",
        48 => "ReferThreadStatus",
        49 => "iReferThreadStatus",
        50 => "SleepThread",
        51 => "WakeupThread",
        52 => "iWakeupThread",
        53 => "CancelWakeupThread",
        54 => "iCancelWakeupThread",
        55 => "SuspendThread",
        56 => "iSuspendThread",
        57 => "ResumeThread",
        58 => "iResumeThread",
        60 => "SetupThread",
        61 => "SetupHeap",
        62 => "EndOfHeap",
        64 => "CreateSema",
        65 => "DeleteSema",
        66 => "SignalSema",
        67 => "iSignalSema",
        68 => "WaitSema",
        69 => "PollSema",
        70 => "iPollSema",
        71 => "ReferSemaStatus",
        72 => "iReferSemaStatus",
        100 => "FlushCache",
        112 => "GsGetIMR",
        113 => "GsPutIMR",
        115 => "SetVSyncFlag",
        116 => "SetSyscall",
        118 => "SifDmaStat",
        119 => "SifSetDma",
        120 => "SifSetDChain",
        121 => "SifSetReg",
        122 => "SifGetReg",
        124 => "Deci2Call",
        125 => "PSMode",
        126 => "MachineType",
        127 => "GetMemorySize",
        _ => "(name unknown to this tool)",
    }
}

/// Syscall numbers `src/hle.rs` implements (parsed from the source: arms of `do_syscall`).
fn hle_numbers() -> BTreeSet<u32> {
    let src = include_str!("../src/hle.rs");
    let mut set = BTreeSet::new();
    let mut inside = false;
    for line in src.lines() {
        if line.contains("fn do_syscall") {
            inside = true;
            continue;
        }
        if inside && line.contains("fn sys_create_thread") {
            break;
        }
        if !inside || !line.starts_with("            ") || line.starts_with("             ") || !line.contains("=>") {
            continue;
        }
        let arm = line.trim().split("=>").next().unwrap_or("");
        let arm = arm.split(" if ").next().unwrap_or("");
        for t in arm.split('|') {
            if let Ok(n) = t.trim().parse::<u32>() {
                set.insert(n);
            }
        }
    }
    set
}

struct SysScan {
    counts: BTreeMap<i32, (u64, Vec<u32>)>,
    unresolved: (u64, Vec<u32>),
    total: u64,
    all: Vec<(u32, i32)>,
}

fn scan_syscalls(words: &[(u32, u32)]) -> SysScan {
    let mut r = SysScan { counts: BTreeMap::new(), unresolved: (0, Vec::new()), total: 0, all: Vec::new() };
    for (i, &(a, w)) in words.iter().enumerate() {
        if w != 0x0000_000C {
            continue;
        }
        r.total += 1;
        let mut found: Option<i32> = None;
        for back in 1..=6usize {
            if i < back {
                break;
            }
            let (pa, pw) = words[i - back];
            if pa + 4 * back as u32 != a {
                break;
            }
            let (opc, rs, rt) = (pw >> 26, (pw >> 21) & 31, (pw >> 16) & 31);
            if (opc == 9 || opc == 0xD) && rs == 0 && rt == 3 {
                found = Some(if opc == 9 { pw as i16 as i32 } else { (pw & 0xFFFF) as i32 });
                break;
            }
            // Another write to v1 ends the search.
            if rt == 3 && (8..=0xF).contains(&opc) {
                break;
            }
            if opc == 0 && (pw >> 11) & 31 == 3 && pw & 63 != 8 {
                break;
            }
        }
        match found {
            Some(n) => {
                r.all.push((a, n));
                let e = r.counts.entry(n).or_insert((0, Vec::new()));
                e.0 += 1;
                if e.1.len() < 3 {
                    e.1.push(a);
                }
            }
            None => {
                r.unresolved.0 += 1;
                if r.unresolved.1.len() < 8 {
                    r.unresolved.1.push(a);
                }
            }
        }
    }
    r
}

// ------------------------------------------------------------------------------------------
// hardware registers

fn hw_phys(a: u32) -> Option<u32> {
    let p = if a >= 0x8000_0000 { a & 0x1FFF_FFFF } else { a };
    (0x1000_0000..=0x1200_FFFF).contains(&p).then_some(p)
}

fn device(p: u32) -> &'static str {
    match p {
        0x1000_0000..=0x1000_1FFF => "Timers",
        0x1000_2000..=0x1000_2FFF => "IPU",
        0x1000_3000..=0x1000_37FF => "GIF",
        0x1000_3800..=0x1000_3BFF => "VIF0",
        0x1000_3C00..=0x1000_3FFF => "VIF1",
        0x1000_4000..=0x1000_4FFF => "VIF0 FIFO",
        0x1000_5000..=0x1000_5FFF => "VIF1 FIFO",
        0x1000_6000..=0x1000_6FFF => "GIF FIFO",
        0x1000_7000..=0x1000_7FFF => "IPU FIFO",
        0x1000_8000..=0x1000_DFFF => "DMAC channels",
        0x1000_E000..=0x1000_EFFF => "DMAC global",
        0x1000_F000..=0x1000_F0FF => "INTC",
        0x1000_F100..=0x1000_F1FF => "SIO",
        0x1000_F200..=0x1000_F2FF => "SIF/SBUS",
        0x1000_F300..=0x1000_F3FF => "misc 0xF300",
        0x1000_F400..=0x1000_F5FF => "DMAC ext / MCH",
        0x1000_F600..=0x1000_FFFF => "misc 0xF600+",
        0x1100_0000..=0x1100_3FFF => "VU0 code",
        0x1100_4000..=0x1100_7FFF => "VU0 data",
        0x1100_8000..=0x1100_BFFF => "VU1 code",
        0x1100_C000..=0x1100_FFFF => "VU1 data",
        0x1200_0000..=0x1200_FFFF => "GS privileged",
        _ => "other",
    }
}

fn reg_name(p: u32) -> String {
    let off = p & 0xFFF;
    match p {
        0x1000_0000..=0x1000_1FFF => {
            let t = (p - 0x1000_0000) / 0x800;
            let r = match p & 0x7FF {
                0 => "COUNT",
                0x10 => "MODE",
                0x20 => "COMP",
                0x30 => "HOLD",
                _ => "?",
            };
            format!("T{t}_{r}")
        }
        0x1000_2000 => "IPU_CMD".into(),
        0x1000_2010 => "IPU_CTRL".into(),
        0x1000_2020 => "IPU_BP".into(),
        0x1000_2030 => "IPU_TOP".into(),
        0x1000_3000 => "GIF_CTRL".into(),
        0x1000_3010 => "GIF_MODE".into(),
        0x1000_3020 => "GIF_STAT".into(),
        0x1000_3040 => "GIF_TAG0".into(),
        0x1000_3050 => "GIF_TAG1".into(),
        0x1000_3060 => "GIF_TAG2".into(),
        0x1000_3070 => "GIF_TAG3".into(),
        0x1000_3080 => "GIF_CNT".into(),
        0x1000_3090 => "GIF_P3CNT".into(),
        0x1000_30A0 => "GIF_P3TAG".into(),
        0x1000_3800..=0x1000_3FFF => {
            let v = if p < 0x1000_3C00 { 0 } else { 1 };
            let r = match p & 0x3FF {
                0x000 => "STAT",
                0x010 => "FBRST",
                0x020 => "ERR",
                0x030 => "MARK",
                0x040 => "CYCLE",
                0x050 => "MODE",
                0x060 => "NUM",
                0x070 => "MASK",
                0x080 => "CODE",
                0x090 => "ITOPS",
                0x0A0 => "BASE",
                0x0B0 => "OFST",
                0x0C0 => "TOPS",
                0x0D0 => "ITOP",
                0x0E0 => "TOP",
                0x100..=0x130 => "R0-3",
                0x200..=0x230 => "C0-3",
                _ => "?",
            };
            format!("VIF{v}_{r}")
        }
        0x1000_4000 => "VIF0_FIFO".into(),
        0x1000_5000 => "VIF1_FIFO".into(),
        0x1000_6000 => "GIF_FIFO".into(),
        0x1000_7000 => "IPU_OUT_FIFO".into(),
        0x1000_7010 => "IPU_IN_FIFO".into(),
        0x1000_8000..=0x1000_DFFF => {
            let chs: [(u32, &str); 10] = [
                (0x1000_8000, "VIF0"),
                (0x1000_9000, "VIF1"),
                (0x1000_A000, "GIF"),
                (0x1000_B000, "fromIPU"),
                (0x1000_B400, "toIPU"),
                (0x1000_C000, "SIF0"),
                (0x1000_C400, "SIF1"),
                (0x1000_C800, "SIF2"),
                (0x1000_D000, "fromSPR"),
                (0x1000_D400, "toSPR"),
            ];
            for (b, n) in chs {
                if p >= b && p < b + 0x400 {
                    let r = match p - b {
                        0 => "CHCR",
                        0x10 => "MADR",
                        0x20 => "QWC",
                        0x30 => "TADR",
                        0x40 => "ASR0",
                        0x50 => "ASR1",
                        0x80 => "SADR",
                        _ => "?",
                    };
                    return format!("D_{n}_{r}");
                }
            }
            format!("DMAC+0x{off:03x}")
        }
        0x1000_E000 => "D_CTRL".into(),
        0x1000_E010 => "D_STAT".into(),
        0x1000_E020 => "D_PCR".into(),
        0x1000_E030 => "D_SQWC".into(),
        0x1000_E040 => "D_RBSR".into(),
        0x1000_E050 => "D_RBOR".into(),
        0x1000_E060 => "D_STADR".into(),
        0x1000_F000 => "I_STAT".into(),
        0x1000_F010 => "I_MASK".into(),
        0x1000_F100 => "SIO_LCR".into(),
        0x1000_F110 => "SIO_LSR".into(),
        0x1000_F120 => "SIO_IER".into(),
        0x1000_F130 => "SIO_ISR".into(),
        0x1000_F140 => "SIO_FCR".into(),
        0x1000_F150 => "SIO_BGR".into(),
        0x1000_F180 => "SIO_TXFIFO".into(),
        0x1000_F1C0 => "SIO_RXFIFO".into(),
        0x1000_F200 => "SB_MSCOM".into(),
        0x1000_F210 => "SB_SMCOM".into(),
        0x1000_F220 => "SB_MSFLG".into(),
        0x1000_F230 => "SB_SMFLG".into(),
        0x1000_F240 => "SB_F240".into(),
        0x1000_F250 => "SB_F250".into(),
        0x1000_F260 => "SB_F260".into(),
        0x1000_F400 => "D_F400".into(),
        0x1000_F410 => "D_F410".into(),
        0x1000_F420 => "D_F420".into(),
        0x1000_F430 => "MCH_RICM".into(),
        0x1000_F440 => "MCH_DRD".into(),
        0x1000_F450 => "MCH_F450".into(),
        0x1000_F460 => "MCH_F460".into(),
        0x1000_F480 => "D_F480".into(),
        0x1000_F490 => "D_F490".into(),
        0x1000_F500 => "D_F500".into(),
        0x1000_F520 => "D_ENABLER".into(),
        0x1000_F590 => "D_ENABLEW".into(),
        0x1100_0000..=0x1100_FFFF => format!("{}+0x{:04x}", device(p), p & 0x3FFF),
        0x1200_0000 => "PMODE".into(),
        0x1200_0010 => "SMODE1".into(),
        0x1200_0020 => "SMODE2".into(),
        0x1200_0030 => "SRFSH".into(),
        0x1200_0040 => "SYNCH1".into(),
        0x1200_0050 => "SYNCH2".into(),
        0x1200_0060 => "SYNCV".into(),
        0x1200_0070 => "DISPFB1".into(),
        0x1200_0080 => "DISPLAY1".into(),
        0x1200_0090 => "DISPFB2".into(),
        0x1200_00A0 => "DISPLAY2".into(),
        0x1200_00B0 => "EXTBUF".into(),
        0x1200_00C0 => "EXTDATA".into(),
        0x1200_00D0 => "EXTWRITE".into(),
        0x1200_00E0 => "BGCOLOR".into(),
        0x1200_1000 => "GS_CSR".into(),
        0x1200_1010 => "GS_IMR".into(),
        0x1200_1040 => "GS_BUSDIR".into(),
        0x1200_1080 => "GS_SIGLBLID".into(),
        _ => String::new(),
    }
}

#[derive(Default, Clone)]
struct HwUse {
    loads: u64,
    stores: u64,
    consts: u64,
    first: u32,
}

fn dest_reg(op: u32) -> Option<usize> {
    let p = op >> 26;
    let rt = ((op >> 16) & 31) as usize;
    let rd = ((op >> 11) & 31) as usize;
    match p {
        0 => match op & 63 {
            8 | 0xC | 0xD | 0xF | 0x11 | 0x13 | 0x18..=0x1B => None,
            _ => Some(rd),
        },
        8..=0xF | 0x18 | 0x19 | 0x1A | 0x1B | 0x1E | 0x20..=0x27 | 0x37 => Some(rt),
        0x10..=0x12 => {
            let rs = (op >> 21) & 31;
            if rs <= 2 {
                Some(rt)
            } else {
                None
            }
        }
        0x1C => Some(rd),
        3 => Some(31),
        _ => None,
    }
}

fn scan_hw(words: &[(u32, u32)]) -> BTreeMap<u32, HwUse> {
    let mut out: BTreeMap<u32, HwUse> = BTreeMap::new();
    let mut known: [Option<u32>; 32] = [None; 32];
    known[0] = Some(0);
    let mut clear_after: i32 = -1;
    let mut prev_addr = 0u32;
    for &(a, op) in words {
        if a != prev_addr.wrapping_add(4) {
            known = [None; 32];
            known[0] = Some(0);
            clear_after = -1;
        }
        prev_addr = a;
        if clear_after == 0 {
            known = [None; 32];
            known[0] = Some(0);
        }
        let p = op >> 26;
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let simm = op as i16 as i32 as u32;
        let record = |ea: u32, load: bool, konst: bool, out: &mut BTreeMap<u32, HwUse>| {
            if let Some(ph) = hw_phys(ea) {
                if (konst && (ph & 0xF != 0 || device(ph) == "other")) || ph & 3 != 0 {
                    return;
                }
                let e = out.entry(ph).or_default();
                if e.first == 0 {
                    e.first = a;
                }
                if konst {
                    e.consts += 1;
                } else if load {
                    e.loads += 1;
                } else {
                    e.stores += 1;
                }
            }
        };
        let mut set: Option<(usize, Option<u32>)> = None;
        match p {
            0x0F => set = Some((rt, Some(op << 16))),
            0x0D => {
                let v = known[rs].map(|x| x | (op & 0xFFFF));
                set = Some((rt, v));
                if let Some(v) = v {
                    if rs != 0 {
                        record(v, false, true, &mut out);
                    }
                }
            }
            0x09 | 0x08 | 0x19 | 0x18 => {
                let v = known[rs].map(|x| x.wrapping_add(simm));
                set = Some((rt, v));
                if let Some(v) = v {
                    if rs != 0 {
                        record(v, false, true, &mut out);
                    }
                }
            }
            0x20..=0x2E | 0x31 | 0x39 | 0x37 | 0x3F | 0x1E | 0x1F | 0x36 | 0x3E | 0x1A | 0x1B => {
                if let Some(b) = known[rs] {
                    let load = matches!(p, 0x20..=0x27 | 0x31 | 0x37 | 0x1E | 0x36 | 0x1A | 0x1B);
                    record(b.wrapping_add(simm), load, false, &mut out);
                }
                if let Some(d) = dest_reg(op) {
                    set = Some((d, None));
                }
            }
            0 if (op & 63 == 0x25 || op & 63 == 0x21) && rt == 0 => set = Some((rd, known[rs])), // move
            _ => {
                if let Some(d) = dest_reg(op) {
                    set = Some((d, None));
                }
            }
        }
        if let Some((d, v)) = set {
            if d != 0 {
                known[d] = v;
            }
        }
        // Branches / jumps: forget everything once the delay slot has been processed.
        if clear_after >= 0 {
            clear_after -= 1;
        }
        let is_branch = matches!(p, 1..=7 | 0x14..=0x17) || (p == 0 && matches!(op & 63, 8 | 9));
        if is_branch {
            clear_after = 1;
        }
    }
    out
}

fn unclaimed(p: u32) -> (bool, bool) {
    let mut bus = Bus::new();
    bus.mmu.install_flat();
    // The FIFOs are only claimed for quadword accesses.
    let fifo = (0x1000_4000..0x1000_8000).contains(&p);
    let a = if fifo { p & !15 } else { p & !3 };
    if fifo {
        let _ = bus.read128(a);
    } else {
        let _ = bus.read32(a);
    }
    let r = bus.io_unknown.contains_key(&a) || bus.io_unknown.contains_key(&(a + 8));
    let mut bus = Bus::new();
    bus.mmu.install_flat();
    if fifo {
        bus.write128(a, 0);
    } else {
        bus.write32(a, 0);
    }
    let w = bus.io_unknown.contains_key(&a) || bus.io_unknown.contains_key(&(a + 8));
    (r, w)
}

// ------------------------------------------------------------------------------------------
// VU micro programs

struct VuCand {
    file_off: usize,
    vaddr: u32,
    load: u32,
    num: usize,
    frac: f32,
    has_e: bool,
    pairs: Vec<(u32, u32)>, // (lower, upper)
}

fn scan_vu(elf: &Elf) -> Vec<VuCand> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for s in &elf.segs {
        if s.filesz == 0 || s.off + s.filesz > elf.data.len() {
            continue;
        }
        let d = &elf.data[s.off..s.off + s.filesz];
        let mut i = 0;
        while i + 4 <= d.len() {
            let w = le32(d, i);
            if (w >> 24) & 0x7F == 0x4A {
                let num = match (w >> 16) & 0xFF {
                    0 => 256,
                    n => n as usize,
                };
                let start = i + 4;
                let end = start + num * 8;
                if num >= 2 && end <= d.len() {
                    let mut pairs = Vec::new();
                    let (mut def, mut tot) = (0usize, 0usize);
                    let mut has_e = false;
                    for k in 0..num {
                        let lo = le32(d, start + k * 8);
                        let hi = le32(d, start + k * 8 + 4);
                        pairs.push((lo, hi));
                        if hi & 0x4000_0000 != 0 {
                            has_e = true;
                        }
                        if hi & 0x8000_0000 == 0 {
                            tot += 1;
                            if vu_lower_name(lo) != "UNDEF" {
                                def += 1;
                            }
                        }
                    }
                    let frac = if tot == 0 { 0.0 } else { def as f32 / tot as f32 };
                    if tot >= 2 && frac >= 0.97 && seen.insert(s.off + start) {
                        out.push(VuCand { file_off: s.off + start, vaddr: s.vaddr + start as u32, load: w & 0xFFFF, num, frac, has_e, pairs });
                    }
                }
            }
            i += 4;
        }
    }
    // Drop candidates fully inside another one.
    let spans: Vec<(usize, usize)> = out.iter().map(|c| (c.file_off, c.file_off + c.num * 8)).collect();
    let keep: Vec<bool> = spans
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| !spans.iter().enumerate().any(|(j, &(x, y))| j != i && x <= a && b <= y && (x, y) != (a, b)))
        .collect();
    let mut k = keep.into_iter();
    out.retain(|_| k.next().unwrap());
    out
}

fn vu_upper_rep(op: u32) -> u32 {
    let f = op & 0x3F;
    let base = (0xFu32 << 21) | (3 << 16) | (4 << 11);
    if f >= 0x3C {
        base | (op & 0x7C0) | f
    } else {
        base | (5 << 6) | f
    }
}

fn vu_lower_rep(op: u32) -> u32 {
    let p = op >> 25;
    let fields = (0xFu32 << 21) | (3 << 16) | (4 << 11) | (5 << 6);
    if p == 0x40 {
        let f = op & 0x3F;
        if f >= 0x3C {
            (p << 25) | (fields & !(0x1F << 6)) | (op & 0x7C0) | f
        } else {
            (p << 25) | fields | f
        }
    } else if (0x20..=0x2F).contains(&p) {
        (p << 25) | (fields & !0x7FF) | 2
    } else {
        (p << 25) | (fields & !0x7FF) | 0x24
    }
}

#[derive(Default, Clone)]
struct VuOp {
    count: u64,
    interp: bool,
    jit_nop: bool,
    first: u32,
}

// ------------------------------------------------------------------------------------------
// IOP modules

struct IopMod {
    path: String,
    size: usize,
    name: String,
    version: u16,
    text: usize,
    imports: Vec<(String, u16, Vec<u16>)>,
    exports: Vec<(String, u16)>,
}

fn cstr(b: &[u8]) -> String {
    b.iter().take_while(|&&c| c != 0).map(|&c| if c.is_ascii_graphic() { c as char } else { '?' }).collect()
}

/// Parses one IOP module; returns it with the executable section contents (import/export
/// tables zeroed so they are not counted as instructions).
fn parse_irx(path: &str, data: Vec<u8>) -> Option<(IopMod, Vec<(u32, Vec<u8>)>)> {
    let elf = parse_elf(data).ok()?;
    let mut m = IopMod { path: path.to_string(), size: elf.data.len(), name: String::new(), version: 0, text: 0, imports: vec![], exports: vec![] };
    let mut code = Vec::new();
    for s in &elf.sects {
        if s.stype == 0x7000_0080 && s.off + 0x1C <= elf.data.len() {
            // .iopmod: moduleinfo, entry, gp, text, data, bss (u32 each), version (u16), name
            m.version = le16(&elf.data, s.off + 0x18);
            m.name = cstr(&elf.data[s.off + 0x1A..]);
        }
        if s.flags & 4 != 0 && s.stype == 1 && s.off + s.size <= elf.data.len() {
            m.text += s.size;
            let d = elf.data[s.off..s.off + s.size].to_vec();
            let mut mask = d.clone();
            let n = d.len() / 4;
            let mut i = 0;
            while i + 6 <= n {
                let w = le32(&d, i * 4);
                if w == 0x41E0_0000 && le32(&d, i * 4 + 4) == 0 {
                    let ver = le32(&d, i * 4 + 8);
                    let name = cstr(&d[i * 4 + 12..i * 4 + 20]);
                    let mut ords = Vec::new();
                    let mut j = i + 5;
                    while j + 2 <= n {
                        let (a, b) = (le32(&d, j * 4), le32(&d, j * 4 + 4));
                        if a == 0x03E0_0008 && b >> 16 == 0x2400 {
                            ords.push((b & 0xFFFF) as u16);
                            j += 2;
                        } else {
                            break;
                        }
                    }
                    for k in i..j.min(n) {
                        mask[k * 4..k * 4 + 4].copy_from_slice(&0u32.to_le_bytes());
                    }
                    m.imports.push((name, (ver & 0xFFFF) as u16, ords));
                    i = j;
                    continue;
                }
                if w == 0x41C0_0000 && le32(&d, i * 4 + 4) == 0 {
                    let ver = le32(&d, i * 4 + 8);
                    let name = cstr(&d[i * 4 + 12..i * 4 + 20]);
                    let mut j = i + 5;
                    while j < n && le32(&d, j * 4) != 0 {
                        j += 1;
                    }
                    for k in i..j.min(n) {
                        mask[k * 4..k * 4 + 4].copy_from_slice(&0u32.to_le_bytes());
                    }
                    m.exports.push((name, (ver & 0xFFFF) as u16));
                    i = j;
                    continue;
                }
                i += 1;
            }
            code.push((s.addr, mask));
        }
    }
    Some((m, code))
}

// ------------------------------------------------------------------------------------------
// disc access

struct Disc {
    src: FileSource,
    iso: Iso,
}

#[derive(Clone)]
struct FileEnt {
    path: String,
    size: u64,
    lba: u64,
}

fn walk(d: &mut Disc, dir: &Entry, prefix: &str, out: &mut Vec<FileEnt>, ndirs: &mut usize) {
    let list = d.iso.list(&mut d.src as &mut dyn SectorSource, dir);
    for e in list {
        let p = format!("{prefix}/{}", e.name);
        if e.dir {
            *ndirs += 1;
            walk(d, &e, &p, out, ndirs);
        } else {
            out.push(FileEnt { path: p, size: e.size, lba: e.lba });
        }
    }
}

fn magic_label(h: &[u8], ext: &str) -> &'static str {
    if h.starts_with(b"\x7fELF") {
        return if h.len() >= 0x12 && h[0x10] == 0x80 && h[0x11] == 0xFF { "IOP module (ELF 0xFF80)" } else { "ELF" };
    }
    if h.starts_with(&[0, 0, 1, 0xBA]) {
        return "MPEG program stream (PSS movie)";
    }
    if h.starts_with(b"VAGp") {
        return "VAG (PS ADPCM)";
    }
    if h.starts_with(b"IOPRP") {
        return "IOP replacement image";
    }
    if h.starts_with(b"RIFF") {
        return "RIFF";
    }
    if h.starts_with(b"SShd") || h.starts_with(b"SSbd") {
        return "SS2 audio";
    }
    if h.starts_with(b"TIM2") {
        return "TIM2 image";
    }
    if h.starts_with(b"AFS\0") {
        return "AFS archive";
    }
    if h.starts_with(b"GIF8") {
        return "GIF image";
    }
    if h.len() >= 4 && h.iter().take(4).all(|&c| c == 0) {
        return "zero-start";
    }
    match ext {
        "TXT" | "CNF" | "INI" | "CFG" => "text",
        "IMG" | "DIR" => "archive/directory (extension)",
        "PSS" | "PSM" => "movie (extension)",
        _ => "binary",
    }
}

// ------------------------------------------------------------------------------------------
// main

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: elfscan <disc.iso | file.elf> [--out report.md] [--boot NAME] [--no-space]");
        std::process::exit(2);
    }
    let input = &args[1];
    let mut out_path = None;
    let mut boot_override = None;
    let mut no_space = false;
    let mut dis: Option<u32> = None;
    let mut dis_n = 24u32;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                out_path = args.get(i + 1).cloned();
                i += 1;
            }
            "--boot" => {
                boot_override = args.get(i + 1).cloned();
                i += 1;
            }
            "--no-space" => no_space = true,
            "--dis" => {
                dis = args.get(i + 1).and_then(|a| u32::from_str_radix(a.trim_start_matches("0x"), 16).ok());
                dis_n = args.get(i + 2).and_then(|a| a.parse().ok()).unwrap_or(24);
                i += 2;
            }
            _ => {}
        }
        i += 1;
    }
    let mut rep = String::new();
    let mut disc: Option<Disc> = None;
    let mut files: Vec<FileEnt> = Vec::new();
    let mut ndirs = 0usize;
    let ee_elf: Elf;

    let head = {
        use std::io::Read;
        let mut b = [0u8; 4];
        std::fs::File::open(input).and_then(|mut f| f.read_exact(&mut b)).expect("open input");
        b
    };
    writeln!(rep, "# Static coverage report\n").unwrap();
    if &head == b"\x7fELF" {
        let name = Path::new(input).file_name().unwrap().to_string_lossy().into_owned();
        ee_elf = parse_elf(std::fs::read(input).expect("read elf")).expect("elf");
        writeln!(rep, "Input: bare ELF `{name}` ({} bytes)\n", ee_elf.data.len()).unwrap();
    } else {
        let (src, layout) = FileSource::open(Path::new(input)).expect("open image");
        let mut src = src;
        let iso = Iso::open(&mut src as &mut dyn SectorSource).expect("not an ISO 9660 image");
        let mut d = Disc { src, iso };
        writeln!(
            rep,
            "Input: disc image, volume `{}`, {} sectors ({}), layout block {} / offset {}\n",
            d.iso.volume_id,
            d.iso.volume_sectors,
            mib(d.iso.volume_sectors * 2048),
            layout.block,
            layout.data_off
        )
        .unwrap();
        let root = d.iso.root.clone();
        walk(&mut d, &root, "", &mut files, &mut ndirs);
        let cnf = d
            .iso
            .lookup(&mut d.src as &mut dyn SectorSource, "SYSTEM.CNF")
            .and_then(|e| d.iso.read_file(&mut d.src as &mut dyn SectorSource, &e, 65536).ok())
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        let boot = boot_override
            .clone()
            .or_else(|| disc::cnf_value(&cnf, "BOOT2"))
            .or_else(|| disc::cnf_value(&cnf, "BOOT"))
            .expect("no BOOT2 in SYSTEM.CNF (use --boot)");
        writeln!(rep, "SYSTEM.CNF boot entry: `{boot}`").unwrap();
        for l in cnf.lines() {
            let l = l.trim();
            if !l.is_empty() {
                writeln!(rep, "  - `{l}`").unwrap();
            }
        }
        let e = d.iso.lookup(&mut d.src as &mut dyn SectorSource, &boot).expect("boot file not found");
        let bytes = d.iso.read_file(&mut d.src as &mut dyn SectorSource, &e, 64 << 20).expect("read boot");
        ee_elf = parse_elf(bytes).expect("boot elf");
        writeln!(rep, "\nBoot ELF `{}`: {} bytes (type {}, entry 0x{:08x}), {} PT_LOAD segments, {} sections\n", e.name, e.size, ee_elf.etype, ee_elf.entry, ee_elf.segs.len(), ee_elf.sects.len()).unwrap();
        disc = Some(d);
    }
    if let Some(a0) = dis {
        // Debug aid: print a few disassembled instructions of the boot ELF and exit.
        for k in 0..dis_n {
            let a = a0 + 4 * k;
            if let Some(b) = vbytes(&ee_elf, a, a + 4) {
                let w = le32(&b, 0);
                println!("{a:08x}: {w:08x}  {}", disassemble(w, a));
            }
        }
        return;
    }
    for s in &ee_elf.sects {
        writeln!(rep, "- section `{}` type 0x{:x} flags 0x{:x} addr 0x{:08x} size 0x{:x}", s.name, s.stype, s.flags, s.addr, s.size).unwrap();
    }
    for s in &ee_elf.segs {
        writeln!(rep, "- segment vaddr 0x{:08x} filesz 0x{:x} memsz 0x{:x} flags {}{}{}", s.vaddr, s.filesz, s.memsz, if s.flags & 4 != 0 { "R" } else { "-" }, if s.flags & 2 != 0 { "W" } else { "-" }, if s.flags & 1 != 0 { "X" } else { "-" }).unwrap();
    }

    // ---------------------------------------------------------------- 1. EE instructions
    eprintln!("[1/6] EE instructions");
    let mut chunks = scan_exec(&ee_elf, 1);
    let funcs = func_ranges(&ee_elf);
    let sect_bytes: u64 = chunks.iter().map(|c| c.1.len() as u64).sum();
    let func_bytes: u64 = funcs.iter().map(|r| (r.1 - r.0) as u64).sum();
    let mut remainder_note = String::new();
    if !funcs.is_empty() && func_bytes * 3 >= sect_bytes.max(1) {
        // Code = bytes inside function symbols; everything else in the section is data or
        // unsymbolised code (reported separately).
        let fc: Vec<(u32, Vec<u8>)> = funcs.iter().filter_map(|&(a, b)| vbytes(&ee_elf, a, b).map(|d| (a, d))).collect();
        let rem = collect_words(&chunks);
        let in_func = |a: u32| funcs.binary_search_by(|r| if a < r.0 { std::cmp::Ordering::Greater } else if a >= r.1 { std::cmp::Ordering::Less } else { std::cmp::Ordering::Equal }).is_ok();
        let (mut n, mut jrs) = (0u64, 0u64);
        let mut jr_ex: Vec<u32> = Vec::new();
        for &(a, op) in &rem.words {
            if !in_func(a) {
                n += 1;
                if op == 0x03E0_0008 {
                    jrs += 1;
                    if jr_ex.len() < 15 {
                        jr_ex.push(a);
                    }
                }
            }
        }
        remainder_note = format!("Code ranges restricted to {} function symbols (STT_FUNC with size) covering {} bytes ({:.1}% of the {} bytes of executable section). The remaining {} words of the section are data or unsymbolised code; they contain {} `jr ra` words (a hint at missed code; addresses: {}).", funcs.len(), func_bytes, 100.0 * func_bytes as f64 / sect_bytes.max(1) as f64, sect_bytes, n, jrs, jr_ex.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "));
        chunks = fc;
    }
    if chunks.is_empty() {
        chunks = scan_exec(&ee_elf, 7);
    }
    let scan = collect_words(&chunks);
    let mut infos: BTreeMap<u32, KeyInfo> = BTreeMap::new();
    for &c in scan.keys.keys() {
        infos.insert(c, ee_key_info(c));
    }
    writeln!(rep, "\n## 1. EE instructions\n").unwrap();
    if !remainder_note.is_empty() {
        writeln!(rep, "{remainder_note}\n").unwrap();
    }
    writeln!(rep, "Executable ranges (SHF_EXECINSTR sections, else X segments) swept linearly: {} ({} words, {} distinct opcode kinds). Data embedded in code (jump tables, constants, alignment padding) is decoded as instructions too: words whose kind the interpreter rejects with a reserved-instruction exception are a data-in-code indicator and are clustered below.\n", { let r = &scan.exec_ranges; format!("{} ranges, first 0x{:08x}-0x{:08x}, last 0x{:08x}-0x{:08x}", r.len(), r[0].0, r[0].1, r[r.len() - 1].0, r[r.len() - 1].1) }, scan.total_words, scan.keys.len()).unwrap();

    let mut reserved_words = 0u64;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut cur: Option<(u32, u32)> = None;
    for &(a, op) in &scan.words {
        let bad = infos.get(&canon(op)).map_or(false, |k| k.probe.status() == "RESERVED");
        if bad {
            reserved_words += 1;
        }
        match (&mut cur, bad) {
            (Some((s, l)), true) if *s + 4 * *l == a => *l += 1,
            (_, true) => {
                if let Some(r) = cur.take() {
                    runs.push(r);
                }
                cur = Some((a, 1));
            }
            (_, false) => {
                if let Some(r) = cur.take() {
                    runs.push(r);
                }
            }
        }
    }
    if let Some(r) = cur.take() {
        runs.push(r);
    }
    let run_ge4 = runs.iter().filter(|r| r.1 >= 4).count();
    writeln!(rep, "Reserved-instruction words total: {} ({:.3}% of swept words); runs of >=4 consecutive such words: {} (likely data); shorter runs: {}.", reserved_words, 100.0 * reserved_words as f64 / scan.total_words.max(1) as f64, run_ge4, runs.len() - run_ge4).unwrap();
    let mut top = runs.clone();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    writeln!(rep, "Longest reserved runs (addr+words): {}\n", top.iter().take(8).map(|r| format!("0x{:08x}+{}", r.0, r.1)).collect::<Vec<_>>().join(", ")).unwrap();

    writeln!(rep, "### 1a. All opcode kinds used (by class, then count)\n").unwrap();
    writeln!(rep, "Columns: interp = EE interpreter probe (ok / RESERVED = raises RI / NO-EFFECT = changes no state on 8 random machine states); block = block-interpreter handler (`generic` = slow path via `execute_generic`; `cop1/mmi/cop2` = dispatch into the interpreter function; `X` = ends the block; `br` = branch); JIT = inline wasm / helper call (fpu, mmi, generic call; `!NOT-TRANSLATABLE` = blocks containing it are never compiled).\n").unwrap();
    writeln!(rep, "| class | op | count | first addrs | sample word | interp | block | JIT |").unwrap();
    writeln!(rep, "|---|---|---:|---|---|---|---|---|").unwrap();
    let mut rows: Vec<(&'static str, u64, u32)> = scan.keys.iter().map(|(&c, k)| (infos[&c].class, k.count, c)).collect();
    rows.sort_by(|a, b| a.0.cmp(b.0).then(b.1.cmp(&a.1)));
    for (_, _, c) in &rows {
        let k = &infos[c];
        let st = &scan.keys[c];
        let blk = format!("{}{}{}", k.blk.trim_start_matches("h_"), if k.blk_exit || k.blk_kind == 2 { " X" } else { "" }, if k.blk_kind == 1 { " br" } else { "" });
        let jit = format!("{}{}", k.jit, if k.jit_translatable { "" } else { " !NOT-TRANSLATABLE" });
        writeln!(rep, "| {} | {} | {} | {} | {:08x} | {} | {} | {} |", k.class, k.name, st.count, st.first.iter().map(|a| format!("{a:08x}")).collect::<Vec<_>>().join(" "), st.sample, interp_verdict(k), blk, jit).unwrap();
    }

    writeln!(rep, "\n### 1b. Problems, ordered by likely impact\n").unwrap();
    let mut prob: Vec<(&u32, &KeyInfo)> = infos.iter().filter(|(_, k)| is_bad(k)).collect();
    prob.sort_by(|a, b| scan.keys[b.0].count.cmp(&scan.keys[a.0].count));
    writeln!(rep, "**Interpreter: reserved / no-effect kinds used** (reserved kinds with few hits inside the clusters above are almost certainly data):\n").unwrap();
    if prob.is_empty() {
        writeln!(rep, "- none").unwrap();
    }
    for (c, k) in &prob {
        let st = &scan.keys[c];
        writeln!(rep, "- {} `{}` x{} (e.g. 0x{:08x}: {:08x}) — {}", k.class, k.name, st.count, st.first[0], st.sample, k.probe.status()).unwrap();
    }
    writeln!(rep, "\n**Block interpreter generic path (not a fast op) — kinds used:**\n").unwrap();
    let mut gen: Vec<_> = infos.iter().filter(|(_, k)| k.blk == "h_generic" && k.probe.status() == "ok").collect();
    gen.sort_by(|a, b| scan.keys[b.0].count.cmp(&scan.keys[a.0].count));
    for (c, k) in &gen {
        let st = &scan.keys[c];
        writeln!(rep, "- `{}` x{} (e.g. 0x{:08x}){}{}", k.name, st.count, st.first[0], if k.blk_exit { " [ends block]" } else { "" }, if k.jit_translatable { "" } else { " [JIT: region NOT translatable]" }).unwrap();
    }
    writeln!(rep, "\n**JIT translation summary (instructions / kinds):**\n").unwrap();
    let mut by_jit: BTreeMap<&str, (u64, usize)> = BTreeMap::new();
    for (c, k) in &infos {
        let e = by_jit.entry(k.jit).or_default();
        e.0 += scan.keys[c].count;
        e.1 += 1;
    }
    for (j, (n, kinds)) in &by_jit {
        writeln!(rep, "- {j}: {n} instructions in {kinds} kinds").unwrap();
    }
    writeln!(rep, "\n**Instructions that prevent JIT translation of the whole block/region:**\n").unwrap();
    let nontrans: Vec<_> = infos.iter().filter(|(_, k)| !k.jit_translatable).collect();
    for (c, k) in &nontrans {
        let st = &scan.keys[c];
        writeln!(rep, "- `{}` x{} (e.g. 0x{:08x})", k.name, st.count, st.first[0]).unwrap();
    }
    if nontrans.is_empty() {
        writeln!(rep, "- none").unwrap();
    }

    writeln!(rep, "\n### 1c. Watchlist\n").unwrap();
    type Pred = Box<dyn Fn(&KeyInfo) -> bool>;
    let watch: Vec<(&str, Pred)> = vec![
        ("MMI (all sub-tables + top level)", Box::new(|k| k.class == "MMI")),
        ("COP1 beyond ADD/SUB/MUL/MOV/ABS/NEG/MFC1/MTC1", Box::new(|k| k.class == "COP1" && !matches!(k.name.as_str(), "MFC1" | "MTC1" | "ADD.S" | "SUB.S" | "MUL.S" | "MOV.S" | "ABS.S" | "NEG.S"))),
        ("COP2 macro mode (VU0 ops, CFC2/CTC2/QMFC2/QMTC2, VCALLMS/R, BC2x)", Box::new(|k| k.class == "COP2")),
        ("CACHE / PREF / SYNC", Box::new(|k| matches!(k.name.as_str(), "SYNC") || k.name.starts_with("CACHE") || k.name.starts_with("PREF"))),
        ("COP0: TLB ops, EI/DI, ERET, MFC0/MTC0, BC0x", Box::new(|k| k.class == "COP0")),
        ("MTSAB/MTSAH/MFSA/MTSA", Box::new(|k| matches!(k.name.as_str(), "MTSAB" | "MTSAH" | "MFSA" | "MTSA"))),
        ("LQ/SQ/LQC2/SQC2", Box::new(|k| matches!(k.name.as_str(), "LQ" | "SQ" | "LQC2" | "SQC2"))),
        ("unaligned LDL/LDR/SDL/SDR/LWL/LWR/SWL/SWR", Box::new(|k| k.class == "unaligned")),
        ("traps / BREAK / SYSCALL", Box::new(|k| matches!(k.name.as_str(), "TGE" | "TGEU" | "TLT" | "TLTU" | "TEQ" | "TNE" | "TGEI" | "TGEIU" | "TLTI" | "TLTIU" | "TEQI" | "TNEI" | "BREAK" | "SYSCALL"))),
        ("MULT/DIV families incl. 1-pipe", Box::new(|k| matches!(k.name.as_str(), "DIV" | "DIVU" | "MULT" | "MULTU" | "DIV1" | "DIVU1" | "MULT1" | "MULTU1" | "MADD" | "MADDU" | "MADD1" | "MADDU1"))),
        ("branch-likely", Box::new(|k| matches!(k.name.as_str(), "BEQL" | "BNEL" | "BLEZL" | "BGTZL" | "BLTZL" | "BGEZL" | "BLTZALL" | "BGEZALL" | "BC1FL" | "BC1TL" | "BC2FL" | "BC2TL" | "BC0FL" | "BC0TL"))),
    ];
    for (label, f) in &watch {
        let mut used: Vec<_> = infos.iter().filter(|(_, k)| f(k)).collect();
        used.sort_by(|a, b| scan.keys[b.0].count.cmp(&scan.keys[a.0].count));
        let total: u64 = used.iter().map(|(c, _)| scan.keys[c].count).sum();
        writeln!(rep, "- **{label}**: {} kinds, {} instructions", used.len(), total).unwrap();
        let txt: Vec<String> = used.iter().map(|(c, k)| format!("{}x{}[{}|{}|{}]", k.name.replace(' ', "_"), scan.keys[c].count, interp_verdict(k).replace(" (architectural no-op)", ""), k.blk.trim_start_matches("h_"), k.jit)).collect();
        writeln!(rep, "  {}", txt.join(", ")).unwrap();
    }

    // ---------------------------------------------------------------- 2. syscalls
    eprintln!("[2/6] syscalls");
    let sys = scan_syscalls(&scan.words);
    let hle = hle_numbers();
    writeln!(rep, "\n## 2. Kernel syscalls\n").unwrap();
    writeln!(rep, "{} `syscall` instructions; the call number is taken from the preceding `addiu/ori v1,zero,N`. Negative N = the kernel's interrupt-context entry (HLE and the BIOS dispatch |N|). **Booting through the real BIOS, every one of these is executed by BIOS kernel code**, not by `src/hle.rs`; the HLE column only says whether the HLE kernel (bare-ELF boots) implements the call. Names are best-effort from public PS2 SDK naming.\n", sys.total).unwrap();
    writeln!(rep, "| N | name | count | e.g. addr | in HLE |").unwrap();
    writeln!(rep, "|---:|---|---:|---|---|").unwrap();
    for (n, (c, ex)) in &sys.counts {
        let a = n.unsigned_abs();
        writeln!(rep, "| {n} (0x{a:02x}) | {} | {c} | {} | {} |", syscall_name(a), ex.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "), if hle.contains(&a) { "yes" } else { "NO" }).unwrap();
    }
    writeln!(rep, "\nUnresolved (v1 not set by a nearby immediate): {} (e.g. {})", sys.unresolved.0, sys.unresolved.1.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ")).unwrap();
    {
        // Library stub tables: syscalls sitting 0x10 bytes from another one.
        let set: BTreeSet<u32> = sys.all.iter().map(|x| x.0).collect();
        let in_table = |a: u32| set.contains(&a.wrapping_sub(0x10)) || set.contains(&(a + 0x10)) || set.contains(&a.wrapping_sub(0x20)) || set.contains(&(a + 0x20));
        let (tab, lone): (Vec<&(u32, i32)>, Vec<&(u32, i32)>) = sys.all.iter().partition(|(a, _)| in_table(*a));
        if let (Some(lo), Some(hi)) = (tab.iter().map(|x| x.0).min(), tab.iter().map(|x| x.0).max()) {
            writeln!(rep, "\n{} of the syscalls sit in a contiguous 16-byte stub table (0x{lo:08x}-0x{hi:08x}: the linked kernel stub library, so the table lists every call the game *could* make, not only those it makes); {} stand alone (inline use): {}.", tab.len(), lone.len(), lone.iter().map(|(a, n)| format!("{n}@{a:08x}")).collect::<Vec<_>>().join(" ")).unwrap();
        }
    }
    let missing: Vec<String> = sys.counts.keys().map(|n| n.unsigned_abs()).collect::<BTreeSet<_>>().into_iter().filter(|a| !hle.contains(a)).map(|a| format!("{a}({})", syscall_name(a))).collect();
    writeln!(rep, "\nUsed but not in HLE (matters only for HLE/bare-ELF boots): {}\n", if missing.is_empty() { "none".into() } else { missing.join(", ") }).unwrap();

    // ---------------------------------------------------------------- 3. VU microcode
    eprintln!("[3/6] VU microcode");
    let cands = scan_vu(&ee_elf);
    writeln!(rep, "\n## 3. VU micro programs (heuristic)\n").unwrap();
    writeln!(rep, "Method: every 4-byte-aligned word in every PT_LOAD segment (code and data) with VIFcode command 0x4A (MPG), NUM >= 2, whose following NUM doublewords decode, in >= 97% of the non-I-bit pairs, to a *defined* VU lower opcode, and which fit in the segment. Random data passes the defined-lower-opcode test with probability ~0.28 per pair, so false positives are negligible for NUM >= 8; short fragments, programs not stored in the ELF (loaded from disc at runtime) and compressed programs are not found. Programs split into several MPG packets show up as several candidates; candidates fully inside others were dropped.\n").unwrap();
    let total_pairs: usize = cands.iter().map(|c| c.num).sum();
    writeln!(rep, "Candidates: {} ({} instruction pairs total, {} with an E bit somewhere).\n", cands.len(), total_pairs, cands.iter().filter(|c| c.has_e).count()).unwrap();
    let mut upper: BTreeMap<String, VuOp> = BTreeMap::new();
    let mut lower: BTreeMap<String, VuOp> = BTreeMap::new();
    let (mut ib, mut eb, mut mb, mut db, mut tb, mut dsb) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut first_flags: BTreeMap<&str, u32> = BTreeMap::new();
    for c in &cands {
        for (k, &(lo, hi)) in c.pairs.iter().enumerate() {
            let addr = c.vaddr + 8 * k as u32;
            let nm = vu_upper_name(hi);
            let e = upper.entry(nm).or_default();
            e.count += 1;
            if e.first == 0 {
                e.first = addr;
                let rep_op = vu_upper_rep(hi);
                e.interp = coverage::vu_upper_effect(rep_op);
                e.jit_nop = coverage::vu_jit_upper_nop(rep_op);
            }
            for (bit, name) in [(0x8000_0000u32, "I"), (0x4000_0000, "E"), (0x2000_0000, "M"), (0x1000_0000, "D"), (0x0800_0000, "T")] {
                if hi & bit != 0 {
                    match name {
                        "I" => ib += 1,
                        "E" => eb += 1,
                        "M" => mb += 1,
                        "D" => db += 1,
                        _ => tb += 1,
                    }
                    first_flags.entry(name).or_insert(addr);
                }
            }
            if hi & 0x8000_0000 == 0 {
                let ln = vu_lower_name(lo);
                let e = lower.entry(ln).or_default();
                e.count += 1;
                if e.first == 0 {
                    e.first = addr;
                    e.interp = coverage::vu_lower_effect(vu_lower_rep(lo));
                }
                let isbr = |l: u32| (0x20..=0x2F).contains(&(l >> 25));
                if isbr(lo) {
                    if let Some(&(nl, nh)) = c.pairs.get(k + 1) {
                        if nh & 0x8000_0000 == 0 && isbr(nl) {
                            dsb += 1;
                            first_flags.entry("branch-in-delay-slot").or_insert(addr);
                        }
                    }
                }
            }
        }
    }
    writeln!(rep, "Pair flags: I-bit (LOI constant) {ib}, E-bit {eb}, M-bit {mb}, D-bit {db}, T-bit {tb}; branch directly followed by a branch (delay-slot branch): {dsb}. First seen: {}\n", first_flags.iter().map(|(k, v)| format!("{k}@0x{v:08x}")).collect::<Vec<_>>().join(", ")).unwrap();
    writeln!(rep, "VU1 JIT status: it mirrors the interpreter's op set (upper decode `U::Nop` verdicts are compared below; the lower/special arms in `src/vu/jit/emit.rs` were read by hand). Pairs with D/T bits while FBRST enables them, pairs after a branch whose delay slot holds a branch or has a mismatching E bit, and region edges drop to the interpreter. EFU ops go through the `efu` import, DIV/SQRT/RSQRT/XGKICK through helper calls.\n").unwrap();
    writeln!(rep, "| unit | op | count | e.g. pair addr | VU interp | VU1 JIT | note |\n|---|---|---:|---|---|---|---|").unwrap();
    let mut vu_bad = Vec::new();
    for (n, v) in &upper {
        let jit = if v.jit_nop { "no-op" } else { "compiled" };
        let mut note = String::new();
        if n == "UNDEF" {
            note = "undefined encoding (or data)".into();
        } else if !v.interp && n != "VNOP" {
            note = "interp: no effect".into();
            vu_bad.push(format!("upper {n} x{}", v.count));
        }
        if v.interp == v.jit_nop && n != "UNDEF" && n != "VNOP" {
            note.push_str(" interp/JIT DISAGREE");
        }
        writeln!(rep, "| upper | {n} | {} | {:08x} | {} | {jit} | {note} |", v.count, v.first, if v.interp { "ok" } else { "no-op" }).unwrap();
    }
    for (n, v) in &lower {
        let mut note = String::new();
        if n == "UNDEF" {
            note = "undefined encoding (or data)".into();
        } else if !v.interp && !matches!(n.as_str(), "WAITQ" | "WAITP") {
            note = "interp: no state change (stall op or stub)".into();
            vu_bad.push(format!("lower {n} x{}", v.count));
        }
        if is_efu(n) {
            note.push_str(" EFU (P reg, latency modelled)");
        }
        if n == "XGKICK" {
            note.push_str(" PATH1 kick");
        }
        writeln!(rep, "| lower | {n} | {} | {:08x} | {} | compiled | {note} |", v.count, v.first, if v.interp { "ok" } else { "no-op" }).unwrap();
    }
    writeln!(rep, "\nVU ops flagged: {}\n", if vu_bad.is_empty() { "none".into() } else { vu_bad.join(", ") }).unwrap();
    let mut cl: Vec<String> = cands.iter().map(|c| format!("0x{:08x} (file+0x{:x}, load 0x{:04x}x8, {} pairs, {:.0}%{})", c.vaddr, c.file_off, c.load, c.num, c.frac * 100.0, if c.has_e { ", E" } else { "" })).collect();
    cl.truncate(60);
    writeln!(rep, "Candidate list (first 60): {}\n", cl.join("; ")).unwrap();

    // ---------------------------------------------------------------- 4. hardware registers
    eprintln!("[4/6] hardware registers");
    let hw = scan_hw(&scan.words);
    writeln!(rep, "\n## 4. Hardware registers (0x1000_0000-0x1200_FFFF)\n").unwrap();
    writeln!(rep, "Found by tracking `lui` / `ori` / `addiu` constants through straight-line code (state dropped at branches) and the effective addresses of loads/stores through such registers; `const` = the value was materialised (passed as a pointer / used later through another register). Literal-pool and gp-relative accesses are not followed. Unclaimed R/W = probed on a fresh `Bus`: the access lands in `io_unknown` (no device claims the address; reads return 0 / the last written value).\n").unwrap();
    let mut by_dev: BTreeMap<&str, Vec<(u32, &HwUse)>> = BTreeMap::new();
    for (p, u) in &hw {
        by_dev.entry(device(*p)).or_default().push((*p, u));
    }
    let mut unclaimed_list = Vec::new();
    for (dev, list) in &by_dev {
        writeln!(rep, "### {dev}\n").unwrap();
        writeln!(rep, "| address | register | loads | stores | const | first use | unclaimed R/W |\n|---|---|---:|---:|---:|---|---|").unwrap();
        for (p, u) in list {
            let (ur, uw) = unclaimed(*p);
            let flag = format!("{}{}", if ur { "R" } else { "" }, if uw { "W" } else { "" });
            if ur || uw {
                unclaimed_list.push(format!("0x{p:08x} {} [{flag}] loads {} stores {} const {} (e.g. {:08x})", reg_name(*p), u.loads, u.stores, u.consts, u.first));
            }
            writeln!(rep, "| 0x{p:08x} | {} | {} | {} | {} | {:08x} | {flag} |", reg_name(*p), u.loads, u.stores, u.consts, u.first).unwrap();
        }
        writeln!(rep).unwrap();
    }
    writeln!(rep, "**Unclaimed I/O (bus.rs backs these with a plain map):** {}\n", if unclaimed_list.is_empty() { "none" } else { "" }).unwrap();
    for l in &unclaimed_list {
        writeln!(rep, "- {l}").unwrap();
    }

    // ---------------------------------------------------------------- 5. IOP modules
    eprintln!("[5/6] IOP modules");
    writeln!(rep, "\n## 5. IOP modules\n").unwrap();
    let mut iop_keys: BTreeMap<u32, KeyStat> = BTreeMap::new();
    let mut iop_infos: BTreeMap<u32, (String, Probe)> = BTreeMap::new();
    let mut mods: Vec<IopMod> = Vec::new();
    let mut iop_words = 0u64;
    if let Some(d) = disc.as_mut() {
        for f in files.clone() {
            let ext = f.path.rsplit('.').next().unwrap_or("").to_ascii_uppercase();
            if ext != "IRX" {
                continue;
            }
            let e = Entry { lba: f.lba, size: f.size, dir: false, name: f.path.clone() };
            let Ok(bytes) = d.iso.read_file(&mut d.src as &mut dyn SectorSource, &e, 8 << 20) else { continue };
            let Some((m, code)) = parse_irx(&f.path, bytes) else { continue };
            for (base, c) in &code {
                for (i, w) in c.chunks_exact(4).enumerate() {
                    let op = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                    if op == 0 {
                        continue;
                    }
                    let k = iop_keys.entry(canon(op)).or_default();
                    k.count += 1;
                    if k.first.len() < 3 {
                        k.first.push(*base + 4 * i as u32);
                    }
                    if k.sample == 0 {
                        k.sample = op;
                    }
                    iop_words += 1;
                }
            }
            mods.push(m);
        }
        for &c in iop_keys.keys() {
            iop_infos.insert(c, (mnemonic(c), probe_iop(c)));
        }
    }
    writeln!(rep, "{} IOP module files parsed (ELF `.iopmod`); {} non-zero words in executable sections (import/export tables excluded; relocations are not applied, so `jal`/`lui`/`addiu` immediates are placeholders — classification uses opcodes only; addresses are section-relative).\n", mods.len(), iop_words).unwrap();
    writeln!(rep, "| file | size | module | ver | text | imports (library:functions) | exports |\n|---|---:|---|---|---:|---|---|").unwrap();
    let mut libs: BTreeMap<String, BTreeSet<u16>> = BTreeMap::new();
    let mut provided: BTreeSet<String> = BTreeSet::new();
    for m in &mods {
        let imp: Vec<String> = m
            .imports
            .iter()
            .map(|(n, _, o)| {
                libs.entry(n.clone()).or_default().extend(o.iter().copied());
                format!("{n}:{}", o.len())
            })
            .collect();
        for (e, _) in &m.exports {
            provided.insert(e.clone());
        }
        let exp: Vec<String> = m.exports.iter().map(|(n, v)| format!("{n} v{}.{:02}", v >> 8, v & 0xFF)).collect();
        writeln!(rep, "| {} | {} | {} | {}.{:02} | {} | {} | {} |", m.path, m.size, m.name, m.version >> 8, m.version & 0xFF, m.text, imp.join(" "), exp.join(" ")).unwrap();
    }
    writeln!(rep, "\nImported libraries with the union of function ordinals used:\n").unwrap();
    for (l, o) in &libs {
        let src = if provided.contains(l) { "provided by a module on the disc" } else { "BIOS/ROM or another loaded image" };
        writeln!(rep, "- `{l}` ({src}): {}", o.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap();
    }
    writeln!(rep, "\n### 5a. R3000 instruction coverage (IOP interpreter, `src/iop/cpu.rs`)\n").unwrap();
    writeln!(rep, "| op | count | first addr | sample | IOP interp |\n|---|---:|---|---|---|").unwrap();
    let mut irows: Vec<_> = iop_keys.iter().collect();
    irows.sort_by(|a, b| b.1.count.cmp(&a.1.count));
    let mut iop_bad = Vec::new();
    for (c, st) in irows {
        let (n, p) = &iop_infos[c];
        let verdict = match p.status() {
            "NO-EFFECT" if legit_noeffect(n) => "ok (no-op)",
            s => s,
        };
        if verdict == "RESERVED" || verdict == "NO-EFFECT" {
            iop_bad.push(format!("{n} x{} (e.g. 0x{:08x}: {:08x})", st.count, st.first[0], st.sample));
        }
        writeln!(rep, "| {n} | {} | {:08x} | {:08x} | {verdict} |", st.count, st.first[0], st.sample).unwrap();
    }
    writeln!(rep, "\nIOP kinds reserved/no-effect (64-bit and EE-only opcodes are reserved on the R3000; occurrences in IRX code are data/tables or unapplied-relocation words): {}\n", if iop_bad.is_empty() { "none".into() } else { iop_bad.join("; ") }).unwrap();

    // ---------------------------------------------------------------- 6. inventory
    eprintln!("[6/6] file inventory");
    if let Some(d) = disc.as_mut() {
        writeln!(rep, "\n## 6. File inventory\n").unwrap();
        let total: u64 = files.iter().map(|f| f.size).sum();
        writeln!(rep, "{} files in {} directories; total {} bytes ({}).\n", files.len(), ndirs, total, mib(total)).unwrap();
        let root = d.iso.root.clone();
        let top = d.iso.list(&mut d.src as &mut dyn SectorSource, &root);
        writeln!(rep, "### Top level\n\n| entry | kind | bytes | files |\n|---|---|---:|---:|").unwrap();
        for e in &top {
            if e.dir {
                let pre = format!("/{}/", e.name);
                let (n, sz) = files.iter().filter(|f| f.path.starts_with(&pre)).fold((0, 0u64), |a, f| (a.0 + 1, a.1 + f.size));
                writeln!(rep, "| {}/ | dir | {} | {} |", e.name, sz, n).unwrap();
            } else {
                writeln!(rep, "| {} | file | {} | |", e.name, e.size).unwrap();
            }
        }
        let mut ext_sum: BTreeMap<String, (u64, u64, BTreeSet<&'static str>)> = BTreeMap::new();
        for f in &files {
            let ext = f.path.rsplit_once('.').map(|x| x.1.to_ascii_uppercase()).unwrap_or_default();
            let mut h = vec![0u8; 2048];
            let magic = if d.src.read(f.lba, &mut h).is_ok() { magic_label(&h[..(f.size as usize).clamp(4, 16)], &ext) } else { "unreadable" };
            let e = ext_sum.entry(ext).or_default();
            e.0 += 1;
            e.1 += f.size;
            e.2.insert(magic);
        }
        writeln!(rep, "\n### By extension (format inferred from the first 4 bytes + extension)\n\n| ext | files | bytes | formats |\n|---|---:|---:|---|").unwrap();
        for (e, (n, b, f)) in &ext_sum {
            writeln!(rep, "| .{e} | {n} | {b} | {} |", f.iter().cloned().collect::<Vec<_>>().join(", ")).unwrap();
        }
        let mut big = files.clone();
        big.sort_by(|a, b| b.size.cmp(&a.size));
        writeln!(rep, "\n### Files (largest first, up to 150)\n").unwrap();
        for f in big.iter().take(150) {
            writeln!(rep, "- {} ({} bytes)", f.path, f.size).unwrap();
        }
    }

    // ---------------------------------------------------------------- 7. opcode-space holes
    if !no_space {
        eprintln!("[7] emulator-wide opcode space");
        writeln!(rep, "\n## 7. Emulator-wide EE opcode-space holes (independent of the game)\n").unwrap();
        writeln!(rep, "Every named EE instruction kind (this tool's naming tables + `ee::disasm`) probed on the interpreter; listed when it raises RI or has no effect (architectural no-ops excluded). Use it to judge whether an unexpected failure in another game is a known gap.\n").unwrap();
        let mut space: BTreeSet<u32> = BTreeSet::new();
        let r = |p: u32, rs: u32, rt: u32, rd: u32, sa: u32, f: u32| (p << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | f;
        for f in 0..64 {
            space.insert(canon(r(0, 4, 5, 6, 3, f)));
            for sa in 0..32 {
                space.insert(canon(r(0x1C, 4, 5, 6, sa, f)));
                space.insert(canon(r(0x12, 0x10, 3, 4, sa, f)));
            }
            for fmt in [0x10, 0x14] {
                space.insert(canon(r(0x11, fmt, 5, 6, 7, f)));
            }
            space.insert(canon(r(0x10, 0x10, 0, 0, 0, f)));
        }
        for rt in 0..32 {
            space.insert(canon(r(1, 4, rt, 0, 0, 4)));
            space.insert(canon(r(0x2F, 4, rt, 0, 0, 0)));
            for p in [0x10, 0x11, 0x12] {
                space.insert(canon(r(p, 8, rt, 0, 0, 4)));
            }
        }
        for p in 2..64 {
            space.insert(canon(r(p, 4, 5, 6, 3, 0)));
        }
        for rs in 0..32 {
            for rd in 0..32 {
                space.insert(canon(r(0x10, rs, 5, rd, 0, 0)));
                space.insert(canon(r(0x12, rs, 5, rd, 0, 0)));
            }
            space.insert(canon(r(0x11, rs, 5, 6, 0, 0)));
            space.insert(canon(r(0x11, rs, 5, 31, 0, 0)));
        }
        let mut holes = Vec::new();
        let mut n_named = 0;
        for &c in &space {
            let name = mnemonic(c);
            if !named(&name) {
                continue;
            }
            n_named += 1;
            let p = infos.get(&c).map(|k| k.probe.clone()).unwrap_or_else(|| probe_ee(c));
            let bad = match p.status() {
                "RESERVED" => true,
                "NO-EFFECT" => !legit_noeffect(&name),
                _ => false,
            };
            if bad {
                holes.push(format!("`{name}` ({c:08x}) {}", p.status()));
            }
        }
        writeln!(rep, "{n_named} named kinds probed; {} flagged:\n", holes.len()).unwrap();
        for h in &holes {
            writeln!(rep, "- {h}").unwrap();
        }
    }

    match out_path {
        Some(p) => {
            std::fs::write(&p, &rep).expect("write report");
            eprintln!("report written to {p} ({} bytes)", rep.len());
        }
        None => print!("{rep}"),
    }
}

/// Address ranges of function symbols (STT_FUNC with a size) from `.symtab`, merged. Used to
/// separate code from data inside single-section ELFs (e.g. Metrowerks' `main`).
fn func_ranges(elf: &Elf) -> Vec<(u32, u32)> {
    let mut v = Vec::new();
    for s in &elf.sects {
        if s.stype != 2 || s.off + s.size > elf.data.len() {
            continue;
        }
        for e in elf.data[s.off..s.off + s.size].chunks_exact(16) {
            let (val, size, info) = (le32(e, 4), le32(e, 8), e[12]);
            if info & 0xF == 2 && size > 0 {
                v.push((val, val + size));
            }
        }
    }
    v.sort();
    let mut m: Vec<(u32, u32)> = Vec::new();
    for (a, b) in v {
        match m.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => m.push((a, b)),
        }
    }
    m
}

/// Bytes of the PT_LOAD data at virtual range `a..b`.
fn vbytes(elf: &Elf, a: u32, b: u32) -> Option<Vec<u8>> {
    for s in &elf.segs {
        if a >= s.vaddr && (b as usize) <= s.vaddr as usize + s.filesz && s.off + s.filesz <= elf.data.len() {
            let o = s.off + (a - s.vaddr) as usize;
            return Some(elf.data[o..o + (b - a) as usize].to_vec());
        }
    }
    None
}
