//! Hand-assembled EE TLB self-test, packaged as a boot ROM image (diagnostics and tests).
//!
//! `rom()` returns a 4 KiB+ image that `System::boot_bios` can boot: the IOP (PRId < 0x100)
//! parks in a loop, the EE clears BEV/ERL, copies its exception handlers to 0x8000_0000 (TLB
//! refill) and 0x8000_0180 (common), seeds RAM and then runs `ITERS` iterations of:
//!
//! * re-writing a set of TLB entries (TLBWI) and the checks below, each failure setting a
//!   bit in `s7`;
//! * stores / loads through a 4 KiB page pair at 0x0001_0000 (even dirty, odd read-only:
//!   TLB modified exception, the handler sets D and the store is re-executed);
//! * TLB refill on a load from unmapped 0x4000_0000 (the handler maps the page through
//!   EntryHi as set by the hardware; BadVAddr, Context, EntryHi and EPC are checked);
//! * remapping a page and reading through the new mapping;
//! * a 16 MiB page pair at 0xC000_0000 (ksseg);
//! * code executed through a mapped page (0x0070_0000), the page remapped to other code
//!   while hot (decoded-code / JIT invalidation);
//! * non-global entries and ASID switches (a refill for the other ASID);
//! * TLBP / TLBR round trips;
//! * TLB invalid on a page with V clear (handler sets V);
//! * a refill in a branch delay slot (Cause.BD, EPC = branch);
//! * an instruction fetch refill (BadVAddr = EPC = target);
//! * user mode: a load from kseg0 raises AdEL (skipped by the handler), SYSCALL returns to
//!   kernel mode;
//! * the scratchpad entry (16 KiB at 0x7000_0000).
//!
//! Finally the exception counters are checked and "tlbtest: OK" or "tlbtest: FAIL <mask>"
//! is written to the EE SIO TTY. `cargo run --example gen_tlbtest` writes the image to
//! target/tlbtest.bin (boot it with the `bios` example or `tools/wasm-bench.mjs verify`).

use std::collections::HashMap;

/// Test loop iterations (enough for the JIT to compile the loop and the mapped routines).
pub const ITERS: u32 = 60;
/// Counters and logs written by the handlers (kseg0 view of physical 0x000F_0000).
const DATA: u32 = 0x800F_0000;
const VAL3: u32 = 0x3333_3333;
const VAL5: u32 = 0x5555_5555;
const VAL6: u32 = 0x6666_6666;
const FALLBACK: u32 = 0xCAFE_BABE;
const FALLBACK2: u32 = 0x0BAD_F00D;

// Registers.
const ZERO: u32 = 0;
const V0: u32 = 2;
const A0: u32 = 4;
const A1: u32 = 5;
const A2: u32 = 6;
const T0: u32 = 8;
const T1: u32 = 9;
const T2: u32 = 10;
const T3: u32 = 11;
const T4: u32 = 12;
const T5: u32 = 13;
const T6: u32 = 14;
const S0: u32 = 16;
const S1: u32 = 17;
const S2: u32 = 18;
const S3: u32 = 19;
const S4: u32 = 20;
const S6: u32 = 22;
const S7: u32 = 23;
const T9: u32 = 25;
const K0: u32 = 26;
const K1: u32 = 27;
const RA: u32 = 31;

// COP0 registers.
const C_INDEX: u32 = 0;
const C_LO0: u32 = 2;
const C_LO1: u32 = 3;
const C_CONTEXT: u32 = 4;
const C_PAGEMASK: u32 = 5;
const C_WIRED: u32 = 6;
const C_BADVADDR: u32 = 8;
const C_ENTRYHI: u32 = 10;
const C_STATUS: u32 = 12;
const C_CAUSE: u32 = 13;
const C_EPC: u32 = 14;
const C_PRID: u32 = 15;

const TLBR: u32 = 0x4200_0001;
const TLBWI: u32 = 0x4200_0002;
const TLBP: u32 = 0x4200_0008;
const ERET: u32 = 0x4200_0018;
const SYNC: u32 = 0x0000_000F;
const SYSCALL: u32 = 0x0000_000C;
const NOP: u32 = 0;

fn i(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn r(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
fn mfc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (rt << 16) | (rd << 11)
}
fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}

#[derive(Clone, Copy)]
enum Fix {
    Branch,
    Jump,
    /// lui + ori pair loading the label's address.
    Addr,
}

/// Minimal assembler with labels, for code that runs at `base`.
struct Asm {
    base: u32,
    w: Vec<u32>,
    labels: HashMap<String, usize>,
    fixups: Vec<(usize, String, Fix)>,
    uniq: u32,
}

impl Asm {
    fn new(base: u32) -> Self {
        Asm { base, w: Vec::new(), labels: HashMap::new(), fixups: Vec::new(), uniq: 0 }
    }
    fn e(&mut self, w: u32) -> &mut Self {
        self.w.push(w);
        self
    }
    fn label(&mut self, l: &str) -> &mut Self {
        self.labels.insert(l.to_string(), self.w.len());
        self
    }
    fn fresh(&mut self) -> String {
        self.uniq += 1;
        format!("_l{}", self.uniq)
    }
    fn li(&mut self, rt: u32, v: u32) -> &mut Self {
        self.e(i(0x0F, 0, rt, v >> 16)).e(i(0x0D, rt, rt, v & 0xFFFF))
    }
    fn la(&mut self, rt: u32, l: &str) -> &mut Self {
        self.fixups.push((self.w.len(), l.to_string(), Fix::Addr));
        self.e(i(0x0F, 0, rt, 0)).e(i(0x0D, rt, rt, 0))
    }
    fn lw(&mut self, rt: u32, off: u32, base: u32) -> &mut Self {
        self.e(i(0x23, base, rt, off))
    }
    fn sw(&mut self, rt: u32, off: u32, base: u32) -> &mut Self {
        self.e(i(0x2B, base, rt, off))
    }
    fn addiu(&mut self, rt: u32, rs: u32, imm: u32) -> &mut Self {
        self.e(i(0x09, rs, rt, imm))
    }
    fn br(&mut self, op: u32, rs: u32, rt: u32, l: &str) -> &mut Self {
        self.fixups.push((self.w.len(), l.to_string(), Fix::Branch));
        self.e(i(op, rs, rt, 0))
    }
    fn beq(&mut self, rs: u32, rt: u32, l: &str) -> &mut Self {
        self.br(0x04, rs, rt, l)
    }
    fn bne(&mut self, rs: u32, rt: u32, l: &str) -> &mut Self {
        self.br(0x05, rs, rt, l)
    }
    fn j(&mut self, l: &str) -> &mut Self {
        self.fixups.push((self.w.len(), l.to_string(), Fix::Jump));
        self.e(2 << 26)
    }
    fn jal(&mut self, l: &str) -> &mut Self {
        self.fixups.push((self.w.len(), l.to_string(), Fix::Jump));
        self.e(3 << 26)
    }
    fn jr(&mut self, rs: u32) -> &mut Self {
        self.e(r(0x08, rs, 0, 0, 0))
    }
    fn jalr(&mut self, rs: u32) -> &mut Self {
        self.e(r(0x09, rs, 0, RA, 0))
    }
    /// `if a != b { s7 |= bit }`.
    fn check(&mut self, a: u32, b: u32, bit: u32) -> &mut Self {
        let l = self.fresh();
        self.beq(a, b, &l).e(NOP).li(T9, bit).e(r(0x25, S7, T9, S7, 0)).label(&l)
    }
    /// TLBWI of entry `idx` (EntryHi also sets the current ASID).
    fn tlbw(&mut self, idx: u32, mask: u32, hi: u32, lo0: u32, lo1: u32) -> &mut Self {
        self.li(T0, idx).e(mtc0(T0, C_INDEX));
        self.li(T0, mask).e(mtc0(T0, C_PAGEMASK));
        self.li(T0, hi).e(mtc0(T0, C_ENTRYHI));
        self.li(T0, lo0).e(mtc0(T0, C_LO0));
        self.li(T0, lo1).e(mtc0(T0, C_LO1));
        self.e(SYNC).e(TLBWI).e(SYNC)
    }
    fn addr(&self, l: &str) -> u32 {
        self.base + 4 * *self.labels.get(l).unwrap_or_else(|| panic!("label {l}")) as u32
    }
    fn finish(mut self) -> Vec<u32> {
        for (k, l, f) in std::mem::take(&mut self.fixups) {
            let t = self.addr(&l);
            let pc = self.base + 4 * k as u32;
            match f {
                Fix::Branch => {
                    let off = (t.wrapping_sub(pc + 4) as i32) >> 2;
                    self.w[k] |= off as u32 & 0xFFFF;
                }
                Fix::Jump => self.w[k] |= (t >> 2) & 0x03FF_FFFF,
                Fix::Addr => {
                    self.w[k] |= t >> 16;
                    self.w[k + 1] |= t & 0xFFFF;
                }
            }
        }
        self.w
    }
}

/// TLB refill handler (0x8000_0000): count, log, map the faulting page pair (EntryHi as
/// the hardware set it) to physical 0x0040_0000 (V | D): in entry 20 not global, except the
/// fetch-test page 0x5000_0000, which goes to entry 21 as global (it stays mapped until a
/// remap iteration resets entry 21, across the ASID switches).
fn refill_handler() -> Vec<u32> {
    let mut a = Asm::new(0x8000_0000);
    a.e(i(0x0F, 0, K0, DATA >> 16));
    a.lw(K1, 0, K0).addiu(K1, K1, 1).sw(K1, 0, K0);
    for (reg, off) in [(C_BADVADDR, 0x20), (C_CONTEXT, 0x24), (C_ENTRYHI, 0x28), (C_EPC, 0x2C), (C_CAUSE, 0x30)] {
        a.e(mfc0(K1, reg)).sw(K1, off, K0);
    }
    a.e(mtc0(ZERO, C_PAGEMASK));
    a.e(mfc0(K1, C_BADVADDR)).e(r(0x02, 0, K1, K1, 28)).addiu(K1, K1, 0xFFFB);
    a.beq(K1, ZERO, "r21").e(NOP);
    a.addiu(K1, ZERO, 20).e(mtc0(K1, C_INDEX)).li(K1, (0x400 << 6) | 6);
    a.beq(ZERO, ZERO, "rset").e(NOP);
    a.label("r21").addiu(K1, ZERO, 21).e(mtc0(K1, C_INDEX)).li(K1, (0x400 << 6) | 7);
    a.label("rset").e(mtc0(K1, C_LO0)).e(mtc0(K1, C_LO1));
    a.e(SYNC).e(TLBWI).e(SYNC).e(ERET);
    a.finish()
}

/// Common exception handler (0x8000_0180): Mod -> set D, TLBL/TLBS (invalid) -> set V,
/// AdEL -> skip the instruction, Syscall -> skip it and return to kernel mode.
fn general_handler() -> Vec<u32> {
    let mut a = Asm::new(0x8000_0180);
    a.e(i(0x0F, 0, K0, DATA >> 16));
    a.sw(T0, 0x60, K0).sw(T1, 0x64, K0);
    for (reg, off) in [(C_BADVADDR, 0x40), (C_CAUSE, 0x44), (C_EPC, 0x48), (C_ENTRYHI, 0x4C)] {
        a.e(mfc0(K1, reg)).sw(K1, off, K0);
    }
    a.e(mfc0(K1, C_CAUSE)).e(i(0x0C, K1, K1, 0x7C));
    for (code, l) in [(4, "mod"), (8, "inv"), (0xC, "inv"), (0x10, "adel"), (0x20, "sys")] {
        a.addiu(T0, ZERO, code).beq(K1, T0, l).e(NOP);
    }
    a.label("hang").j("hang").e(NOP);
    // Count in `off`, then `body`, then out.
    let count = |a: &mut Asm, off: u32| {
        a.lw(T1, off, K0).addiu(T1, T1, 1).sw(T1, off, K0);
    };
    a.label("mod");
    count(&mut a, 4);
    a.e(TLBP).e(TLBR);
    a.e(mfc0(T1, C_LO0)).e(i(0x0D, T1, T1, 4)).e(mtc0(T1, C_LO0));
    a.e(mfc0(T1, C_LO1)).e(i(0x0D, T1, T1, 4)).e(mtc0(T1, C_LO1));
    a.e(TLBWI).beq(ZERO, ZERO, "out").e(NOP);
    a.label("inv");
    count(&mut a, 8);
    a.e(TLBP).e(TLBR);
    a.e(mfc0(T1, C_LO0)).e(i(0x0D, T1, T1, 2)).e(mtc0(T1, C_LO0));
    a.e(mfc0(T1, C_LO1)).e(i(0x0D, T1, T1, 2)).e(mtc0(T1, C_LO1));
    a.e(TLBWI).beq(ZERO, ZERO, "out").e(NOP);
    a.label("adel");
    count(&mut a, 0xC);
    a.e(mfc0(T1, C_EPC)).addiu(T1, T1, 4).e(mtc0(T1, C_EPC));
    a.beq(ZERO, ZERO, "out").e(NOP);
    a.label("sys");
    count(&mut a, 0x10);
    a.e(mfc0(T1, C_EPC)).addiu(T1, T1, 4).e(mtc0(T1, C_EPC));
    a.e(mfc0(T1, C_STATUS)).addiu(T0, ZERO, 0xFFE7).e(r(0x24, T1, T0, T1, 0)).e(mtc0(T1, C_STATUS));
    a.label("out").lw(T0, 0x60, K0).lw(T1, 0x64, K0).e(ERET);
    a.finish()
}

/// `jr ra; addiu v0, zero, v`.
fn ret_const(v: u32) -> Vec<u32> {
    vec![r(0x08, RA, 0, 0, 0), i(0x09, ZERO, V0, v)]
}

/// User-mode code (virtual 0x0060_0000): load through a mapped page, AdEL on a kseg0 load,
/// SYSCALL back to kernel mode, return.
fn user_code() -> Vec<u32> {
    vec![i(0x23, S3, T5, 0), i(0x23, S4, T6, 0), SYSCALL, r(0x08, RA, 0, 0, 0), NOP]
}

/// The ROM image (`ITERS` iterations, hot code remapped in every one).
pub fn rom() -> Vec<u8> {
    rom_opts(ITERS, 1)
}

/// The ROM image with `iters` loop iterations; the hot routine page is remapped only when
/// the remaining-iteration counter is a multiple of `remap_every` (a power of two). Each
/// remap drops all decoded and compiled code, so long runs with a large `remap_every` let
/// the JIT compile the loop and take the TLB exceptions inside compiled regions.
pub fn rom_opts(iters: u32, remap_every: u32) -> Vec<u8> {
    assert!(remap_every.is_power_of_two() && remap_every <= 0x8000 && iters > 0);
    const BASE: u32 = 0xBFC0_0000;
    let blobs: Vec<(Vec<u32>, u32)> = vec![
        (refill_handler(), 0x8000_0000),
        (general_handler(), 0x8000_0180),
        (ret_const(0x1234), 0x8021_0000),
        (ret_const(0x5678), 0x8021_1000),
        (user_code(), 0x8021_2000),
        (ret_const(77), 0x8040_0100),
    ];
    let mut a = Asm::new(BASE);
    // Both CPUs start here: the IOP (PRId 0x1F) parks.
    a.e(mfc0(T0, C_PRID)).e(i(0x0A, T0, T1, 0x100)).bne(T1, ZERO, "iop_park").e(NOP);
    a.e(mtc0(ZERO, C_STATUS)).e(SYNC);
    a.e(mtc0(ZERO, C_CONTEXT)).e(mtc0(ZERO, C_ENTRYHI)).e(mtc0(ZERO, C_WIRED));
    for (k, (b, dst)) in blobs.iter().enumerate() {
        a.la(A0, &format!("blob{k}")).li(A1, *dst).li(A2, b.len() as u32).jal("copy").e(NOP);
    }
    // Seed RAM.
    for (v, at) in [(FALLBACK, 0x8040_0000), (FALLBACK2, 0x8040_0004), (VAL3, 0x8020_8000), (VAL5, 0x8022_0000), (VAL6, 0x8023_0000)] {
        a.li(T0, v).li(T1, at).sw(T0, 0, T1);
    }
    a.tlbw(21, 0, 0x8002_A000, 0, 0); // fetch-test refill slot: unused
    a.e(r(0x25, ZERO, ZERO, S7, 0)).li(S6, iters);
    a.label("loop");
    // -- TLB set-up (every iteration: the handlers change entries) --
    a.tlbw(10, 0, 0x0001_0000, 0x801F, 0xC01B); // even 0x200000 DV G, odd 0x300000 V G (read-only)
    a.tlbw(11, 0, 0x0070_0000, 0x841B, 0x1); // code page -> 0x210000
    a.tlbw(12, 0, 0x0080_0005, 0x8816, 0x0); // ASID 5 only -> 0x220000
    a.tlbw(13, 0x01FF_E000, 0xC000_0000, 0x1F, 0x4001F); // 16 MiB pages: 0 / 16 MiB
    a.tlbw(14, 0, 0x0090_0000, 0x8C1D, 0x1); // V clear -> 0x230000
    a.tlbw(15, 0, 0x0060_0000, 0x849B, 0x1); // user code -> 0x212000
    a.tlbw(16, 0, 0x7000_0000, 0x8000_0007, 0x7); // scratchpad
    a.tlbw(20, 0, 0x8002_8000, 0, 0); // refill slot: unused
    a.e(mtc0(ZERO, C_ENTRYHI));
    // T1 (bit 0): store through the dirty even page, read through kseg0.
    a.li(T0, 0x1111_1111).li(T1, 0x0001_0000).sw(T0, 0, T1).li(T2, 0x8020_0000).lw(T3, 0, T2).check(T3, T0, 1);
    // T2 (bit 1): store to the read-only odd page: TLB modified, re-executed.
    a.li(T0, 0x2222_2222).li(T1, 0x0001_1004).sw(T0, 0, T1).li(T2, 0x8030_0004).lw(T3, 0, T2).check(T3, T0, 2);
    // T3 (bit 2): refill on a load; logged state.
    a.li(T1, 0x4000_0000).label("t3pc").lw(T3, 0, T1).li(T0, FALLBACK).check(T3, T0, 4);
    a.li(S0, DATA).lw(T4, 0x20, S0).check(T4, T1, 4).lw(T4, 0x28, S0).check(T4, T1, 4);
    a.lw(T4, 0x24, S0).li(T5, 0x0020_0000).check(T4, T5, 4).lw(T4, 0x2C, S0).la(T5, "t3pc").check(T4, T5, 4);
    // T4 (bit 3): remap the even page.
    a.tlbw(10, 0, 0x0001_0000, 0x821F, 0xC01F).e(mtc0(ZERO, C_ENTRYHI));
    a.li(T1, 0x0001_0000).lw(T3, 0, T1).li(T0, VAL3).check(T3, T0, 8);
    // T5 (bit 4): 16 MiB pages.
    a.li(T1, 0xC020_0000).lw(T3, 0, T1).li(T2, 0x8020_0000).lw(T4, 0, T2).check(T3, T4, 0x10);
    a.li(T0, 0x4444_4444).li(T1, 0xC100_0020).sw(T0, 0, T1).li(T2, 0x8100_0020).lw(T3, 0, T2).check(T3, T0, 0x10);
    // T6 (bit 5): code through a mapped page, remapped while hot.
    a.e(r(0x25, ZERO, ZERO, S0, 0)).li(S1, 40).li(S2, 0x0070_0000);
    a.label("t6a").jalr(S2).e(NOP).e(r(0x21, S0, V0, S0, 0)).addiu(S1, S1, 0xFFFF).bne(S1, ZERO, "t6a").e(NOP);
    a.li(T4, 80 * 0x1234).e(i(0x0C, S6, T1, remap_every - 1)).bne(T1, ZERO, "t6keep").e(NOP);
    a.tlbw(11, 0, 0x0070_0000, 0x845B, 0x1).tlbw(21, 0, 0x8002_A000, 0, 0).e(mtc0(ZERO, C_ENTRYHI));
    a.li(T4, 40 * (0x1234 + 0x5678));
    a.label("t6keep").li(S1, 40);
    a.label("t6b").jalr(S2).e(NOP).e(r(0x21, S0, V0, S0, 0)).addiu(S1, S1, 0xFFFF).bne(S1, ZERO, "t6b").e(NOP);
    a.check(S0, T4, 0x20);
    // T7 (bit 6): ASIDs.
    a.li(T1, 5).e(mtc0(T1, C_ENTRYHI)).li(T1, 0x0080_0000).lw(T3, 0, T1).li(T0, VAL5).check(T3, T0, 0x40);
    a.li(T2, 6).e(mtc0(T2, C_ENTRYHI)).lw(T3, 0, T1).li(T0, FALLBACK).check(T3, T0, 0x40);
    a.li(T2, 5).e(mtc0(T2, C_ENTRYHI)).lw(T3, 0, T1).li(T0, VAL5).check(T3, T0, 0x40);
    a.e(mtc0(ZERO, C_ENTRYHI));
    // T8 (bit 7): TLBP / TLBR.
    a.li(T1, 0x0001_0000).e(mtc0(T1, C_ENTRYHI)).e(TLBP).e(mfc0(T3, C_INDEX)).li(T0, 10).check(T3, T0, 0x80);
    a.li(T1, 0x0ABC_D000).e(mtc0(T1, C_ENTRYHI)).e(TLBP).e(mfc0(T3, C_INDEX)).e(r(0x02, 0, T3, T3, 31)).li(T0, 1).check(T3, T0, 0x80);
    a.li(T1, 13).e(mtc0(T1, C_INDEX)).e(TLBR);
    a.e(mfc0(T3, C_PAGEMASK)).li(T0, 0x01FF_E000).check(T3, T0, 0x80);
    a.e(mfc0(T3, C_LO0)).li(T0, 0x1F).check(T3, T0, 0x80);
    a.e(mfc0(T3, C_LO1)).li(T0, 0x4001F).check(T3, T0, 0x80);
    a.e(mfc0(T3, C_ENTRYHI)).li(T0, 0xC000_0000).check(T3, T0, 0x80);
    a.e(mtc0(ZERO, C_ENTRYHI));
    // T9 (bit 8): TLB invalid.
    a.li(T1, 0x0090_0000).lw(T3, 0, T1).li(T0, VAL6).check(T3, T0, 0x100);
    // T10 (bit 9): refill in a branch delay slot.
    a.li(T3, 0x4000_2000).li(T4, 0);
    a.label("dsb").beq(ZERO, ZERO, "dst").lw(T4, 4, T3).li(T9, 0x200).e(r(0x25, S7, T9, S7, 0));
    a.label("dst").li(T0, FALLBACK2).check(T4, T0, 0x200);
    a.li(S0, DATA).lw(T5, 0x30, S0).e(r(0x02, 0, T5, T5, 31)).li(T0, 1).check(T5, T0, 0x200);
    a.lw(T5, 0x2C, S0).la(T0, "dsb").check(T5, T0, 0x200);
    // T11 (bit 10): instruction fetch refill.
    a.li(T3, 0x5000_0100).li(V0, 0).jalr(T3).e(NOP).li(T0, 77).check(V0, T0, 0x400);
    // The page stays mapped (entry 21) until the next remap iteration resets entry 21.
    a.e(i(0x0C, S6, T1, remap_every - 1)).bne(T1, ZERO, "t11skip").e(NOP);
    a.lw(T5, 0x20, S0).check(T5, T3, 0x400).lw(T5, 0x2C, S0).check(T5, T3, 0x400);
    a.lw(T5, 0x30, S0).e(r(0x02, 0, T5, T5, 31)).check(T5, ZERO, 0x400);
    a.label("t11skip");
    // T12 (bit 11): user mode, AdEL, SYSCALL.
    a.li(T6, 0x77).li(T5, 0).li(S3, 0x0001_0000).li(S4, 0x8000_0000).la(RA, "t12back");
    a.li(T1, 0x0060_0000).e(mtc0(T1, C_EPC)).e(mfc0(T2, C_STATUS)).e(i(0x0D, T2, T2, 0x12)).e(mtc0(T2, C_STATUS)).e(ERET);
    a.label("t12back").li(T0, VAL3).check(T5, T0, 0x800).li(T0, 0x77).check(T6, T0, 0x800);
    a.li(S0, DATA).lw(T5, 0x40, S0).check(T5, S4, 0x800);
    a.e(mfc0(T5, C_STATUS)).e(i(0x0C, T5, T5, 0x1E)).check(T5, ZERO, 0x800);
    // T13 (bit 12): scratchpad entry, all 16 KiB.
    a.li(T0, 0x7777_7777).li(T1, 0x7000_3000).sw(T0, 0, T1).lw(T3, 0, T1).check(T3, T0, 0x1000);
    a.li(T1, 0x7000_0010).sw(S6, 0, T1).lw(T3, 0, T1).check(T3, S6, 0x1000);
    a.addiu(S6, S6, 0xFFFF).bne(S6, ZERO, "loop").e(NOP);
    // Exception counts (the fetch page is refilled in the first and every remap iteration).
    let fetch_refills = iters / remap_every + (iters % remap_every != 0) as u32;
    a.li(S0, DATA);
    for (off, n, bit) in [(0, 3 * iters + fetch_refills, 0x2000), (4, iters, 0x4000), (8, iters, 0x4000), (0xC, iters, 0x8000), (0x10, iters, 0x8000)] {
        a.lw(T3, off, S0).li(T0, n).check(T3, T0, bit);
    }
    // Report.
    a.bne(S7, ZERO, "fail").e(NOP);
    a.la(A0, "s_ok").jal("puts").e(NOP).j("done").e(NOP);
    a.label("fail").la(A0, "s_fail").jal("puts").e(NOP);
    a.li(S1, 8).label("hex").e(r(0x02, 0, S7, T1, 28)).la(T2, "s_hex").e(r(0x21, T2, T1, T2, 0)).e(i(0x24, T2, A0, 0));
    a.li(T3, 0xB000_F180).e(i(0x28, T3, A0, 0)).e(r(0x00, 0, S7, S7, 4)).addiu(S1, S1, 0xFFFF).bne(S1, ZERO, "hex").e(NOP);
    a.li(T3, 0xB000_F180).addiu(T1, ZERO, 10).e(i(0x28, T3, T1, 0));
    a.label("done").j("done").e(NOP);
    a.label("iop_park").j("iop_park").e(NOP);
    // copy(a0 = src, a1 = dst, a2 = words)
    a.label("copy").lw(T0, 0, A0).sw(T0, 0, A1).addiu(A0, A0, 4).addiu(A1, A1, 4).addiu(A2, A2, 0xFFFF);
    a.bne(A2, ZERO, "copy").e(NOP).jr(RA).e(NOP);
    // puts(a0): NUL-terminated string to the EE SIO.
    a.label("puts").li(T3, 0xB000_F180);
    a.label("puts1").e(i(0x24, A0, T1, 0)).beq(T1, ZERO, "puts2").e(NOP).e(i(0x28, T3, T1, 0));
    a.addiu(A0, A0, 1).beq(ZERO, ZERO, "puts1").e(NOP);
    a.label("puts2").jr(RA).e(NOP);
    for (k, (b, _)) in blobs.iter().enumerate() {
        a.label(&format!("blob{k}"));
        for &w in b {
            a.e(w);
        }
    }
    let strings: [(&str, &[u8]); 3] = [("s_ok", b"tlbtest: OK\n\0\0\0\0"), ("s_fail", b"tlbtest: FAIL \0\0"), ("s_hex", b"0123456789abcdef")];
    for (l, s) in strings {
        a.label(l);
        for c in s.chunks(4) {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            a.e(u32::from_le_bytes(b));
        }
    }
    let words = a.finish();
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::{EeMode, System};

    fn run(mode: EeMode) -> (u64, String, crate::ee::tlb::TlbStats) {
        let mut sys = System::new();
        sys.boot_bios(&rom());
        sys.ee_mode = mode;
        for _ in 0..6 {
            sys.run_frame();
        }
        (sys.state_hash(), String::from_utf8_lossy(&sys.bus.tty).into_owned(), sys.bus.mmu.stats)
    }

    /// The self-test passes, and the reference interpreter, the exact block engine and the
    /// default block engine end in the same state.
    #[test]
    fn tlb_selftest_rom_all_modes() {
        let (h0, tty0, st) = run(EeMode::Step);
        assert_eq!(tty0, "tlbtest: OK\n", "{st:?}");
        assert_eq!(st.refills, 4 * ITERS as u64);
        assert_eq!(st.modified, ITERS as u64);
        assert_eq!(st.invalid, ITERS as u64);
        assert_eq!(st.addr_errors, ITERS as u64);
        for mode in [EeMode::BlockExact, EeMode::Block] {
            let (h, tty, s) = run(mode);
            assert_eq!(tty, tty0, "{mode:?}");
            assert_eq!(h, h0, "{mode:?}: state hash");
            assert_eq!((s.refills, s.modified, s.invalid, s.addr_errors), (st.refills, st.modified, st.invalid, st.addr_errors), "{mode:?}");
            // Remapping the hot routine page drops decoded code (twice per iteration).
            assert!(s.code_flushes >= ITERS as u64, "{mode:?}: {s:?}");
        }
    }
}
