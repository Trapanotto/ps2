//! R5900 (PS2 Emotion Engine) disassembler for debugging output.

use Form::*;

const GPR: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp",
    "fp", "ra",
];

/// Operand layout of the MMI sub-table entries.
#[derive(Clone, Copy)]
enum Form {
    R3,
    RdRt,
    RdRs,
    RdRtRs,
    RdRtSa,
    Rd,
    Rs,
    RsRt,
}

// MMI top-level functions (funct field, opcode 0x1C) that are not sub-tables.
const MMI_TOP: &[(u32, &str, Form)] = &[
    (0x00, "madd", R3),
    (0x01, "maddu", R3),
    (0x04, "plzcw", RdRs),
    (0x10, "mfhi1", Rd),
    (0x11, "mthi1", Rs),
    (0x12, "mflo1", Rd),
    (0x13, "mtlo1", Rs),
    (0x18, "mult1", RsRt),
    (0x19, "multu1", RsRt),
    (0x1A, "div1", RsRt),
    (0x1B, "divu1", RsRt),
    (0x20, "madd1", R3),
    (0x21, "maddu1", R3),
    (0x30, "pmfhl", Rd),
    (0x31, "pmthl", Rs),
    (0x34, "psllh", RdRtSa),
    (0x36, "psrlh", RdRtSa),
    (0x37, "psrah", RdRtSa),
    (0x3C, "psllw", RdRtSa),
    (0x3E, "psrlw", RdRtSa),
    (0x3F, "psraw", RdRtSa),
];

// MMI0 (funct 0x08), sub-op in the sa field.
const MMI0: &[(u32, &str, Form)] = &[
    (0x00, "paddw", R3),
    (0x01, "psubw", R3),
    (0x02, "pcgtw", R3),
    (0x03, "pmaxw", R3),
    (0x04, "paddh", R3),
    (0x05, "psubh", R3),
    (0x06, "pcgth", R3),
    (0x07, "pmaxh", R3),
    (0x08, "paddb", R3),
    (0x09, "psubb", R3),
    (0x0A, "pcgtb", R3),
    (0x10, "paddsw", R3),
    (0x11, "psubsw", R3),
    (0x12, "pextlw", R3),
    (0x13, "ppacw", R3),
    (0x14, "paddsh", R3),
    (0x15, "psubsh", R3),
    (0x16, "pextlh", R3),
    (0x17, "ppach", R3),
    (0x18, "paddsb", R3),
    (0x19, "psubsb", R3),
    (0x1A, "pextlb", R3),
    (0x1B, "ppacb", R3),
    (0x1E, "pext5", RdRt),
    (0x1F, "ppac5", RdRt),
];

// MMI1 (funct 0x28).
const MMI1: &[(u32, &str, Form)] = &[
    (0x01, "pabsw", RdRt),
    (0x02, "pceqw", R3),
    (0x03, "pminw", R3),
    (0x04, "padsbh", R3),
    (0x05, "pabsh", RdRt),
    (0x06, "pceqh", R3),
    (0x07, "pminh", R3),
    (0x0A, "pceqb", R3),
    (0x10, "padduw", R3),
    (0x11, "psubuw", R3),
    (0x12, "pextuw", R3),
    (0x14, "padduh", R3),
    (0x15, "psubuh", R3),
    (0x16, "pextuh", R3),
    (0x18, "paddub", R3),
    (0x19, "psubub", R3),
    (0x1A, "pextub", R3),
    (0x1B, "qfsrv", R3),
];

// MMI2 (funct 0x09).
const MMI2: &[(u32, &str, Form)] = &[
    (0x00, "pmaddw", R3),
    (0x02, "psllvw", RdRtRs),
    (0x03, "psrlvw", RdRtRs),
    (0x04, "pmsubw", R3),
    (0x08, "pmfhi", Rd),
    (0x09, "pmflo", Rd),
    (0x0A, "pinth", R3),
    (0x0C, "pmultw", R3),
    (0x0D, "pdivw", RsRt),
    (0x0E, "pcpyld", R3),
    (0x10, "pmaddh", R3),
    (0x11, "phmadh", R3),
    (0x12, "pand", R3),
    (0x13, "pxor", R3),
    (0x14, "pmsubh", R3),
    (0x15, "phmsbh", R3),
    (0x1A, "pexeh", RdRt),
    (0x1B, "prevh", RdRt),
    (0x1C, "pmulth", R3),
    (0x1D, "pdivbw", RsRt),
    (0x1E, "pexew", RdRt),
    (0x1F, "prot3w", RdRt),
];

// MMI3 (funct 0x29).
const MMI3: &[(u32, &str, Form)] = &[
    (0x00, "pmadduw", R3),
    (0x03, "psravw", RdRtRs),
    (0x08, "pmthi", Rs),
    (0x09, "pmtlo", Rs),
    (0x0A, "pinteh", R3),
    (0x0C, "pmultuw", R3),
    (0x0D, "pdivuw", RsRt),
    (0x0E, "pcpyud", R3),
    (0x12, "por", R3),
    (0x13, "pnor", R3),
    (0x1A, "pexch", RdRt),
    (0x1B, "pcpyh", RdRt),
    (0x1E, "pexcw", RdRt),
];

#[inline]
fn g(n: u32) -> &'static str {
    GPR[(n & 31) as usize]
}

fn fp(n: u32) -> String {
    format!("f{}", n & 31)
}

fn hex8(v: u32) -> String {
    format!("0x{v:08x}")
}

fn asm(mnemonic: &str, args: &[&str]) -> String {
    if args.is_empty() {
        mnemonic.to_string()
    } else {
        format!("{mnemonic} {}", args.join(", "))
    }
}

/// Returns (rs, rt, rd, sa) fields.
fn fields(op: u32) -> (u32, u32, u32, u32) {
    ((op >> 21) & 31, (op >> 16) & 31, (op >> 11) & 31, (op >> 6) & 31)
}

fn simm(op: u32) -> i32 {
    (op & 0xFFFF) as u16 as i16 as i32
}

fn branch_target(op: u32, pc: u32) -> u32 {
    pc.wrapping_add(4).wrapping_add((simm(op) << 2) as u32)
}

fn jump_target(op: u32, pc: u32) -> u32 {
    (pc.wrapping_add(4) & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2)
}

/// Memory operand `off(base)`.
fn mem(op: u32) -> String {
    let (rs, _, _, _) = fields(op);
    format!("{}({})", simm(op), g(rs))
}

/// Load/store: `name rt, off(base)`.
fn ls(name: &str, op: u32) -> String {
    let (_, rt, _, _) = fields(op);
    asm(name, &[g(rt), &mem(op)])
}

/// Immediate arithmetic with signed decimal immediate: `name rt, rs, imm`.
fn i_signed(name: &str, op: u32) -> String {
    let (rs, rt, _, _) = fields(op);
    asm(name, &[g(rt), g(rs), &simm(op).to_string()])
}

/// Logical immediate: `name rt, rs, 0ximm`.
fn i_logic(name: &str, op: u32) -> String {
    let (rs, rt, _, _) = fields(op);
    asm(name, &[g(rt), g(rs), &format!("0x{:x}", op & 0xFFFF)])
}

/// Two-register branch: `name rs, rt, target`.
fn br2(name: &str, op: u32, pc: u32) -> String {
    let (rs, rt, _, _) = fields(op);
    asm(name, &[g(rs), g(rt), &hex8(branch_target(op, pc))])
}

/// One-register branch: `name rs, target`.
fn br1(name: &str, op: u32, pc: u32) -> String {
    let (rs, _, _, _) = fields(op);
    asm(name, &[g(rs), &hex8(branch_target(op, pc))])
}

/// Disassemble one instruction word located at `pc`.
pub fn disassemble(op: u32, pc: u32) -> String {
    decode(op, pc).unwrap_or_else(|| format!(".word 0x{op:08x}"))
}

fn decode(op: u32, pc: u32) -> Option<String> {
    let (_, rt, _, _) = fields(op);
    let s = match op >> 26 {
        0x00 => return special(op),
        0x01 => return regimm(op, pc),
        0x02 => asm("j", &[&hex8(jump_target(op, pc))]),
        0x03 => asm("jal", &[&hex8(jump_target(op, pc))]),
        0x04 => br2("beq", op, pc),
        0x05 => br2("bne", op, pc),
        0x06 => br1("blez", op, pc),
        0x07 => br1("bgtz", op, pc),
        0x08 => i_signed("addi", op),
        0x09 => i_signed("addiu", op),
        0x0A => i_signed("slti", op),
        0x0B => i_signed("sltiu", op),
        0x0C => i_logic("andi", op),
        0x0D => i_logic("ori", op),
        0x0E => i_logic("xori", op),
        0x0F => asm("lui", &[g(rt), &format!("0x{:x}", op & 0xFFFF)]),
        0x10 => return cop0(op, pc),
        0x11 => return cop1(op, pc),
        0x12 => format!("cop2 0x{:07x}", op & 0x01FF_FFFF),
        0x14 => br2("beql", op, pc),
        0x15 => br2("bnel", op, pc),
        0x16 => br1("blezl", op, pc),
        0x17 => br1("bgtzl", op, pc),
        0x18 => i_signed("daddi", op),
        0x19 => i_signed("daddiu", op),
        0x1A => ls("ldl", op),
        0x1B => ls("ldr", op),
        0x1C => return mmi(op),
        0x1E => ls("lq", op),
        0x1F => ls("sq", op),
        0x20 => ls("lb", op),
        0x21 => ls("lh", op),
        0x22 => ls("lwl", op),
        0x23 => ls("lw", op),
        0x24 => ls("lbu", op),
        0x25 => ls("lhu", op),
        0x26 => ls("lwr", op),
        0x27 => ls("lwu", op),
        0x28 => ls("sb", op),
        0x29 => ls("sh", op),
        0x2A => ls("swl", op),
        0x2B => ls("sw", op),
        0x2C => ls("sdl", op),
        0x2D => ls("sdr", op),
        0x2E => ls("swr", op),
        0x2F => asm("cache", &[&format!("0x{rt:x}"), &mem(op)]),
        0x31 => asm("lwc1", &[&fp(rt), &mem(op)]),
        0x33 => asm("pref", &[&format!("0x{rt:x}"), &mem(op)]),
        0x36 => asm("lqc2", &[&format!("vf{rt}"), &mem(op)]),
        0x37 => ls("ld", op),
        0x39 => asm("swc1", &[&fp(rt), &mem(op)]),
        0x3E => asm("sqc2", &[&format!("vf{rt}"), &mem(op)]),
        0x3F => ls("sd", op),
        _ => return None,
    };
    Some(s)
}

fn special(op: u32) -> Option<String> {
    let (rs, rt, rd, sa) = fields(op);
    let (d, s, t) = (g(rd), g(rs), g(rt));
    let shamt = sa.to_string();
    let code = (op >> 6) & 0xF_FFFF;
    let r3 = |name: &str| asm(name, &[d, s, t]);
    let shift = |name: &str| asm(name, &[d, t, &shamt]);
    let two = |name: &str| asm(name, &[s, t]);
    let out = match op & 63 {
        0x00 => {
            if op == 0 {
                "nop".to_string()
            } else {
                shift("sll")
            }
        }
        0x02 => shift("srl"),
        0x03 => shift("sra"),
        0x04 => asm("sllv", &[d, t, s]),
        0x06 => asm("srlv", &[d, t, s]),
        0x07 => asm("srav", &[d, t, s]),
        0x08 => asm("jr", &[s]),
        0x09 => asm("jalr", &[d, s]),
        0x0A => r3("movz"),
        0x0B => r3("movn"),
        0x0C => with_code("syscall", code),
        0x0D => with_code("break", code),
        0x0F => "sync".to_string(),
        0x10 => asm("mfhi", &[d]),
        0x11 => asm("mthi", &[s]),
        0x12 => asm("mflo", &[d]),
        0x13 => asm("mtlo", &[s]),
        0x14 => asm("dsllv", &[d, t, s]),
        0x16 => asm("dsrlv", &[d, t, s]),
        0x17 => asm("dsrav", &[d, t, s]),
        0x18 => two("mult"),
        0x19 => two("multu"),
        0x1A => two("div"),
        0x1B => two("divu"),
        0x20 => r3("add"),
        0x21 => r3("addu"),
        0x22 => r3("sub"),
        0x23 => r3("subu"),
        0x24 => r3("and"),
        0x25 => r3("or"),
        0x26 => r3("xor"),
        0x27 => r3("nor"),
        0x28 => asm("mfsa", &[d]),
        0x29 => asm("mtsa", &[s]),
        0x2A => r3("slt"),
        0x2B => r3("sltu"),
        0x2C => r3("dadd"),
        0x2D => r3("daddu"),
        0x2E => r3("dsub"),
        0x2F => r3("dsubu"),
        0x30 => two("tge"),
        0x31 => two("tgeu"),
        0x32 => two("tlt"),
        0x33 => two("tltu"),
        0x34 => two("teq"),
        0x36 => two("tne"),
        0x38 => shift("dsll"),
        0x3A => shift("dsrl"),
        0x3B => shift("dsra"),
        0x3C => shift("dsll32"),
        0x3E => shift("dsrl32"),
        0x3F => shift("dsra32"),
        _ => return None,
    };
    Some(out)
}

fn with_code(name: &str, code: u32) -> String {
    if code == 0 {
        name.to_string()
    } else {
        format!("{name} 0x{code:x}")
    }
}

fn regimm(op: u32, pc: u32) -> Option<String> {
    let (rs, rt, _, _) = fields(op);
    let s = match rt {
        0x00 => br1("bltz", op, pc),
        0x01 => br1("bgez", op, pc),
        0x02 => br1("bltzl", op, pc),
        0x03 => br1("bgezl", op, pc),
        0x08 => asm("tgei", &[g(rs), &simm(op).to_string()]),
        0x09 => asm("tgeiu", &[g(rs), &simm(op).to_string()]),
        0x0A => asm("tlti", &[g(rs), &simm(op).to_string()]),
        0x0B => asm("tltiu", &[g(rs), &simm(op).to_string()]),
        0x0C => asm("teqi", &[g(rs), &simm(op).to_string()]),
        0x0E => asm("tnei", &[g(rs), &simm(op).to_string()]),
        0x10 => br1("bltzal", op, pc),
        0x11 => br1("bgezal", op, pc),
        0x12 => br1("bltzall", op, pc),
        0x13 => br1("bgezall", op, pc),
        0x18 => asm("mtsab", &[g(rs), &format!("0x{:x}", op & 0xFFFF)]),
        0x19 => asm("mtsah", &[g(rs), &format!("0x{:x}", op & 0xFFFF)]),
        _ => return None,
    };
    Some(s)
}

fn cop0(op: u32, pc: u32) -> Option<String> {
    let (_, rt, rd, _) = fields(op);
    let s = match fields(op).0 {
        0x00 => asm("mfc0", &[g(rt), &format!("${rd}")]),
        0x04 => asm("mtc0", &[g(rt), &format!("${rd}")]),
        0x08 => {
            let name = match rt {
                0x00 => "bc0f",
                0x01 => "bc0t",
                0x02 => "bc0fl",
                0x03 => "bc0tl",
                _ => return None,
            };
            asm(name, &[&hex8(branch_target(op, pc))])
        }
        0x10 => {
            let name = match op & 63 {
                0x01 => "tlbr",
                0x02 => "tlbwi",
                0x06 => "tlbwr",
                0x08 => "tlbp",
                0x18 => "eret",
                0x38 => "ei",
                0x39 => "di",
                _ => return None,
            };
            name.to_string()
        }
        _ => return None,
    };
    Some(s)
}

fn cop1(op: u32, pc: u32) -> Option<String> {
    let (rs, rt, rd, _) = fields(op);
    let s = match rs {
        0x00 => asm("mfc1", &[g(rt), &fp(rd)]),
        0x02 => asm("cfc1", &[g(rt), &format!("${rd}")]),
        0x04 => asm("mtc1", &[g(rt), &fp(rd)]),
        0x06 => asm("ctc1", &[g(rt), &format!("${rd}")]),
        0x08 => {
            let name = match rt {
                0x00 => "bc1f",
                0x01 => "bc1t",
                0x02 => "bc1fl",
                0x03 => "bc1tl",
                _ => return None,
            };
            asm(name, &[&hex8(branch_target(op, pc))])
        }
        0x10 => return cop1_s(op),
        0x14 if op & 63 == 0x20 => {
            let (_, _, _, sa) = fields(op);
            asm("cvt.s.w", &[&fp(sa), &fp(rd)])
        }
        _ => return None,
    };
    Some(s)
}

/// Single-precision COP1 operations (fmt = S).
fn cop1_s(op: u32) -> Option<String> {
    let (_, rt, rd, sa) = fields(op);
    let fd = fp(sa); // destination
    let fs = fp(rd); // source
    let ft = fp(rt); // second source / sqrt operand
    let s = match op & 63 {
        0x00 => asm("add.s", &[&fd, &fs, &ft]),
        0x01 => asm("sub.s", &[&fd, &fs, &ft]),
        0x02 => asm("mul.s", &[&fd, &fs, &ft]),
        0x03 => asm("div.s", &[&fd, &fs, &ft]),
        0x04 => asm("sqrt.s", &[&fd, &ft]),
        0x05 => asm("abs.s", &[&fd, &fs]),
        0x06 => asm("mov.s", &[&fd, &fs]),
        0x07 => asm("neg.s", &[&fd, &fs]),
        0x16 => asm("rsqrt.s", &[&fd, &fs, &ft]),
        0x18 => asm("adda.s", &[&fs, &ft]),
        0x19 => asm("suba.s", &[&fs, &ft]),
        0x1A => asm("mula.s", &[&fs, &ft]),
        0x1C => asm("madd.s", &[&fd, &fs, &ft]),
        0x1D => asm("msub.s", &[&fd, &fs, &ft]),
        0x1E => asm("madda.s", &[&fs, &ft]),
        0x1F => asm("msuba.s", &[&fs, &ft]),
        0x24 => asm("cvt.w.s", &[&fd, &fs]),
        0x28 => asm("max.s", &[&fd, &fs, &ft]),
        0x29 => asm("min.s", &[&fd, &fs, &ft]),
        0x30 => asm("c.f.s", &[&fs, &ft]),
        0x32 => asm("c.eq.s", &[&fs, &ft]),
        0x34 => asm("c.lt.s", &[&fs, &ft]),
        0x36 => asm("c.le.s", &[&fs, &ft]),
        _ => return None,
    };
    Some(s)
}

fn mmi_asm(name: &str, form: Form, op: u32) -> String {
    let (rs, rt, rd, sa) = fields(op);
    let (d, s, t) = (g(rd), g(rs), g(rt));
    match form {
        R3 => asm(name, &[d, s, t]),
        RdRt => asm(name, &[d, t]),
        RdRs => asm(name, &[d, s]),
        RdRtRs => asm(name, &[d, t, s]),
        RdRtSa => asm(name, &[d, t, &sa.to_string()]),
        Rd => asm(name, &[d]),
        Rs => asm(name, &[s]),
        RsRt => asm(name, &[s, t]),
    }
}

fn find(table: &[(u32, &'static str, Form)], key: u32) -> Option<(&'static str, Form)> {
    table.iter().find(|e| e.0 == key).map(|e| (e.1, e.2))
}

fn mmi(op: u32) -> Option<String> {
    let funct = op & 63;
    let sub_table = match funct {
        0x08 => Some(MMI0),
        0x09 => Some(MMI2),
        0x28 => Some(MMI1),
        0x29 => Some(MMI3),
        _ => None,
    };
    if let Some(table) = sub_table {
        let sub = (op >> 6) & 31;
        return Some(match find(table, sub) {
            Some((name, form)) => mmi_asm(name, form, op),
            None => format!("mmi 0x{funct:02x}.{sub:02x}"),
        });
    }
    let (name, form) = find(MMI_TOP, funct)?;
    Some(mmi_asm(name, form, op))
}

#[cfg(test)]
mod tests {
    use super::disassemble;

    #[test]
    fn special_group() {
        assert_eq!(disassemble(0x0000_0000, 0), "nop");
        assert_eq!(disassemble(0x0000_000C, 0), "syscall");
        assert_eq!(disassemble(0x03E0_0008, 0), "jr ra");
        assert_eq!(disassemble(0x0003_1100, 0), "sll v0, v1, 4");
        assert_eq!(disassemble(0x0085_1020, 0), "add v0, a0, a1");
        assert_eq!(disassemble(0x0000_003D, 0), ".word 0x0000003d");
    }

    #[test]
    fn immediate_group() {
        assert_eq!(disassemble(0x27BD_FFE0, 0), "addiu sp, sp, -32");
        assert_eq!(disassemble(0x3C02_1234, 0), "lui v0, 0x1234");
        assert_eq!(disassemble(0x8FBF_0010, 0), "lw ra, 16(sp)");
        assert_eq!(disassemble(0xAFA4_FFFC, 0), "sw a0, -4(sp)");
    }

    #[test]
    fn branch_and_jump_group() {
        assert_eq!(disassemble(0x1080_000F, 0x0010_0000), "beq a0, zero, 0x00100040");
        assert_eq!(disassemble(0x0481_000F, 0x0010_0000), "bgez a0, 0x00100040");
        assert_eq!(disassemble(0x0804_0000, 0x0000_0000), "j 0x00100000");
    }

    #[test]
    fn cop_group() {
        assert_eq!(disassemble(0x4002_6000, 0), "mfc0 v0, $12");
        assert_eq!(disassemble(0x4200_0018, 0), "eret");
        assert_eq!(disassemble(0x4200_0038, 0), "ei");
        assert_eq!(disassemble(0x4602_0800, 0), "add.s f0, f1, f2");
        assert_eq!(disassemble(0x4484_0800, 0), "mtc1 a0, f1");
    }

    #[test]
    fn mmi_group() {
        assert_eq!(disassemble(0x7085_1008, 0), "paddw v0, a0, a1");
        assert_eq!(disassemble(0x7085_1389, 0), "pcpyld v0, a0, a1");
        assert_eq!(disassemble(0x7085_13A9, 0), "pcpyud v0, a0, a1");
        assert_eq!(disassemble(0x7000_0000 | (0x0E << 6) | 0x30, 0), "pmfhl zero");
    }
}
