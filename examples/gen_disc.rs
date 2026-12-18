//! Test discs for the CDVD emulation (no commercial content):
//!
//!   cargo run --release --example gen_disc [-- <out dir> [--no-dvd]]
//!
//! Writes into `<out dir>` (default `target/discs`):
//! * `disctest.elf`  - EE program that talks to the BIOS IOP modules through SIF RPC (the
//!   cdvdfsv servers of CDVDMAN/CDVDFSV): sceCdInit, sceCdSearchFile("\DATA.BIN;1") and
//!   sceCdRead in 16-sector chunks, then checks the pseudo-random content (xorshift32). Result
//!   on the EE TTY ("disctest: OK ..." / "disctest: FAIL ...") and on screen: one bar per chunk
//!   (green = chunk correct, red = wrong) and a large green or red field at the end.
//! * `disctest-cd.iso`  - CD image: SYSTEM.CNF, the program as SLPS_990.01, DATA.BIN (512 KiB).
//! * `demo-cd.iso`      - CD image that boots `web/demo.elf` (the moving triangle).
//! * `disctest-dvd.iso` - DVD-5 size (2,295,104 sectors, sparse), UDF recognition sequence,
//!   DATA.BIN at LBA 2,200,000 (byte offset 4.5 GB, above 4 GiB).
//! * `disctest-dvd9.iso`- DVD-9 size (4,000,000 sectors, sparse), layer 1 from LBA 2,000,000,
//!   DATA.BIN at LBA 3,500,000 (on layer 1).
//!
//! The program is assembled here (no MIPS toolchain needed) and uses only kernel syscalls
//! (FlushCache, sceSifSetDma, sceSifDmaStat, sceSifSetDChain, sceSifGetReg, sceSifSetReg) and
//! the SIF command / RPC protocol as the BIOS libraries speak it. The command buffer is polled
//! instead of using a DMAC interrupt handler.

use ps2_core::disc::mkiso::{build, Options};
use std::collections::HashMap;
use std::path::Path;

const CODE_BASE: u32 = 0x0010_0000;
const DATA: u32 = 0x0011_0000;
const STRS: u32 = DATA; // strings 0x000..0x3FF
const PKT: u32 = DATA + 0x400; // outgoing command packet
const RECV: u32 = DATA + 0x480; // incoming command packets (IOP -> EE)
const DMAT: u32 = DATA + 0x500; // sceSifSetDma descriptors (2 x 16 bytes)
const CL_INIT: u32 = DATA + 0x540; // RPC clients: server, buff, cbuff
const CL_SEARCH: u32 = DATA + 0x550;
const CL_NCMD: u32 = DATA + 0x560;
const VARS: u32 = DATA + 0x580; // +0 iopbuf, +4 dma id
const RESULT: u32 = DATA + 0x5C0; // RPC receive buffer
const SENDBUF: u32 = DATA + 0x600; // RPC send buffer (0x130 bytes)
const FILEENT: u32 = DATA + 0x780; // sceCdlFILE written by the IOP
const EEADDR1: u32 = DATA + 0x800; // sceCdRead unaligned head/tail buffers
const EEADDR2: u32 = DATA + 0x840;
const GIFSETUP: u32 = DATA + 0x900;
const GIFRECT: u32 = DATA + 0xA00;
const DATA_END: u32 = DATA + 0xB00;
const BUF: u32 = 0x0012_0000; // 32 KiB read buffer
const MEM_END: u32 = BUF + 0x8000;
const UNCACHED: u32 = 0x2000_0000;

const CHUNK: u32 = 16; // sectors per sceCdRead
const DATA_SIZE: usize = 512 * 1024;
const SEED: u32 = 0x2545_F491;

// Registers.
const ZERO: u32 = 0;
const V0: u32 = 2;
const V1: u32 = 3;
const A0: u32 = 4;
const A1: u32 = 5;
const A2: u32 = 6;
const A3: u32 = 7;
const T0: u32 = 8;
const T1: u32 = 9;
const T2: u32 = 10;
const T3: u32 = 11;
const T4: u32 = 12;
const T5: u32 = 13;
const T6: u32 = 14;
const T7: u32 = 15;
const S0: u32 = 16;
const S1: u32 = 17;
const S2: u32 = 18;
const S3: u32 = 19;
const S4: u32 = 20;
const S5: u32 = 21;
const S6: u32 = 22;
const S7: u32 = 23;
const T8: u32 = 24;
const SP: u32 = 29;
const RA: u32 = 31;

// Kernel syscalls.
const SYS_FLUSH_CACHE: u32 = 0x64;
const SYS_SIF_DMA_STAT: u32 = 0x76;
const SYS_SIF_SET_DMA: u32 = 0x77;
const SYS_SIF_SET_DCHAIN: u32 = 0x78;
const SYS_SIF_SET_REG: u32 = 0x79;
const SYS_SIF_GET_REG: u32 = 0x7A;

// SIF commands.
const CMD_CHANGE_SADDR: u32 = 0x8000_0000;
const CMD_INIT: u32 = 0x8000_0002;
const CMD_RPC_END: u32 = 0x8000_0008;
const CMD_RPC_BIND: u32 = 0x8000_0009;
const CMD_RPC_CALL: u32 = 0x8000_000A;
const SIF_DMA_INT_O: u32 = 0x04;
const SIF_DMA_ERT: u32 = 0x40;

#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    labels: HashMap<String, usize>,
    fixups: Vec<(usize, String, u8)>, // 0 branch, 1 j/jal
}

fn itype(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn rtype(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}

impl Asm {
    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }
    fn label(&mut self, name: &str) {
        assert!(self.labels.insert(name.to_string(), self.words.len()).is_none(), "duplicate label {name}");
    }
    fn nop(&mut self) {
        self.emit(0);
    }
    fn lui(&mut self, rt: u32, imm: u32) {
        self.emit(itype(0x0F, 0, rt, imm));
    }
    fn ori(&mut self, rt: u32, rs: u32, imm: u32) {
        self.emit(itype(0x0D, rs, rt, imm));
    }
    fn andi(&mut self, rt: u32, rs: u32, imm: u32) {
        self.emit(itype(0x0C, rs, rt, imm));
    }
    fn addiu(&mut self, rt: u32, rs: u32, imm: i32) {
        self.emit(itype(0x09, rs, rt, imm as u32));
    }
    fn addu(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit(rtype(0x21, rs, rt, rd, 0));
    }
    fn subu(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit(rtype(0x23, rs, rt, rd, 0));
    }
    fn or(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit(rtype(0x25, rs, rt, rd, 0));
    }
    fn xor(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit(rtype(0x26, rs, rt, rd, 0));
    }
    fn and(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit(rtype(0x24, rs, rt, rd, 0));
    }
    fn sltu(&mut self, rd: u32, rs: u32, rt: u32) {
        self.emit(rtype(0x2B, rs, rt, rd, 0));
    }
    fn sll(&mut self, rd: u32, rt: u32, sa: u32) {
        self.emit(rtype(0x00, 0, rt, rd, sa));
    }
    fn srl(&mut self, rd: u32, rt: u32, sa: u32) {
        self.emit(rtype(0x02, 0, rt, rd, sa));
    }
    fn dsll(&mut self, rd: u32, rt: u32, sa: u32) {
        self.emit(rtype(0x38, 0, rt, rd, sa));
    }
    fn lbu(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x24, base, rt, off as u32));
    }
    fn sb(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x28, base, rt, off as u32));
    }
    fn lw(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x23, base, rt, off as u32));
    }
    fn sw(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x2B, base, rt, off as u32));
    }
    fn sd(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x3F, base, rt, off as u32));
    }
    fn branch(&mut self, op: u32, rs: u32, rt: u32, label: &str) {
        self.fixups.push((self.words.len(), label.to_string(), 0));
        self.emit(itype(op, rs, rt, 0));
        self.nop(); // delay slot
    }
    fn beq(&mut self, rs: u32, rt: u32, label: &str) {
        self.branch(0x04, rs, rt, label);
    }
    fn bne(&mut self, rs: u32, rt: u32, label: &str) {
        self.branch(0x05, rs, rt, label);
    }
    /// bltz rs, label (REGIMM).
    fn bltz(&mut self, rs: u32, label: &str) {
        self.branch(0x01, rs, 0, label);
    }
    fn j(&mut self, label: &str) {
        self.fixups.push((self.words.len(), label.to_string(), 1));
        self.emit(0x0800_0000);
        self.nop();
    }
    fn jal(&mut self, label: &str) {
        self.fixups.push((self.words.len(), label.to_string(), 1));
        self.emit(0x0C00_0000);
        self.nop();
    }
    fn jr(&mut self, rs: u32) {
        self.emit(rtype(0x08, rs, 0, 0, 0));
        self.nop();
    }
    fn syscall(&mut self, n: u32) {
        self.addiu(V1, ZERO, n as i32);
        self.emit(0x0000_000C);
    }
    fn li32(&mut self, rt: u32, v: u32) {
        if v <= 0xFFFF {
            self.ori(rt, ZERO, v);
        } else {
            self.lui(rt, v >> 16);
            if v & 0xFFFF != 0 {
                self.ori(rt, rt, v & 0xFFFF);
            }
        }
    }
    fn li64(&mut self, rt: u32, v: u64) {
        let hi = (v >> 32) as u32;
        if hi == 0 && (v as u32) < 0x8000_0000 {
            self.li32(rt, v as u32);
            return;
        }
        self.li32(rt, hi);
        self.dsll(rt, rt, 16);
        self.ori(rt, rt, ((v >> 16) & 0xFFFF) as u32);
        self.dsll(rt, rt, 16);
        self.ori(rt, rt, (v & 0xFFFF) as u32);
    }
    /// Function prologue / epilogue keeping RA on the stack.
    fn enter(&mut self) {
        self.addiu(SP, SP, -16);
        self.sw(RA, 0, SP);
    }
    fn leave(&mut self) {
        self.lw(RA, 0, SP);
        self.addiu(SP, SP, 16);
        self.jr(RA);
    }
    fn finish(mut self) -> Vec<u8> {
        for (i, name, kind) in std::mem::take(&mut self.fixups) {
            let t = *self.labels.get(&name).unwrap_or_else(|| panic!("undefined label {name}"));
            if kind == 1 {
                let addr = CODE_BASE + 4 * t as u32;
                self.words[i] |= (addr >> 2) & 0x03FF_FFFF;
            } else {
                let off = t as i32 - (i as i32 + 1);
                assert!((-32768..32768).contains(&off));
                self.words[i] |= (off as u32) & 0xFFFF;
            }
        }
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// Strings in the data area: returns their addresses.
struct Strings {
    bytes: Vec<u8>,
}
impl Strings {
    fn add(&mut self, s: &str) -> u32 {
        let a = STRS + self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        a
    }
}

fn xorshift_words(n: usize) -> Vec<u32> {
    let mut x = SEED;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect()
}

fn data_bin() -> Vec<u8> {
    xorshift_words(DATA_SIZE / 4).iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn ad(buf: &mut Vec<u8>, data: u64, addr: u8) {
    buf.extend_from_slice(&data.to_le_bytes());
    buf.extend_from_slice(&(addr as u64).to_le_bytes());
}

/// GIF packets: drawing environment, and a sprite whose colour and corners the program
/// fills in (RGBAQ low word at +0x20, XYZ2 at +0x30 and +0x40).
fn gif_packets() -> (Vec<u8>, Vec<u8>) {
    let tag = |n: u64| {
        let mut t = Vec::new();
        t.extend_from_slice(&(n | (1 << 15) | (1u64 << 60)).to_le_bytes());
        t.extend_from_slice(&0xEu64.to_le_bytes());
        t
    };
    let mut setup = tag(6);
    ad(&mut setup, 10 << 16, 0x4C); // FRAME_1: fbp 0, fbw 10, PSMCT32
    ad(&mut setup, 0x8C | (1 << 32), 0x4E); // ZBUF_1: ZMSK
    ad(&mut setup, (1728u64 * 16) | ((1824u64 * 16) << 32), 0x18); // XYOFFSET_1
    ad(&mut setup, (639u64 << 16) | (447u64 << 48), 0x40); // SCISSOR_1
    ad(&mut setup, (1 << 16) | (1 << 17), 0x47); // TEST_1: ZTE, ZTST ALWAYS
    ad(&mut setup, 1, 0x1A); // PRMODECONT
    let mut rect = tag(4);
    ad(&mut rect, 6, 0x00); // PRIM: sprite
    ad(&mut rect, 0x3F80_0000u64 << 32, 0x01); // RGBAQ (colour patched)
    ad(&mut rect, 0, 0x05); // XYZ2
    ad(&mut rect, 0, 0x05); // XYZ2
    (setup, rect)
}

const DARK_BLUE: u32 = 0x8030_1010;
const GREEN: u32 = 0x8000_C020;
const RED: u32 = 0x8010_10E0;
const GREY: u32 = 0x8040_4040;

fn build_program(st: &mut Strings) -> Vec<u8> {
    let s_start = st.add("disctest: start (SIF RPC to CDVDFSV)\n");
    let s_sif = st.add("disctest: SIF command buffer at IOP 0x");
    let s_init = st.add("disctest: sceCdInit done\n");
    let s_found = st.add("disctest: \\DATA.BIN;1 at LSN 0x");
    let s_size = st.add(" size 0x");
    let s_nl = st.add("\n");
    let s_notfound = st.add("disctest: FAIL - \\DATA.BIN;1 not found\n");
    let s_timeout = st.add("disctest: FAIL - no answer from the IOP\n");
    let s_ok = st.add("disctest: OK - checksum 0x");
    let s_fail = st.add("disctest: FAIL - wrong words: 0x");
    let s_bytes = st.add(" bytes verified: 0x");
    let s_name = st.add("\\DATA.BIN;1");
    let s_hex = st.add("0123456789abcdef");

    let mut a = Asm::default();
    a.li32(SP, 0x01F0_0000);
    a.li32(A0, s_start);
    a.jal("print");

    // GS: reset, display 640x448 interlaced, framebuffer 0.
    a.li32(S2, 0x1200_0000);
    a.li32(T0, 0x200);
    a.sd(T0, 0x1000, S2);
    a.li64(T0, 0xFF25);
    a.sd(T0, 0x0000, S2);
    a.li32(T0, 1);
    a.sd(T0, 0x0020, S2);
    a.li32(T0, 10 << 9);
    a.sd(T0, 0x0070, S2);
    a.sd(T0, 0x0090, S2);
    let display: u64 = 636 | (50 << 12) | (3 << 23) | (2559u64 << 32) | (447u64 << 44);
    a.li64(T0, display);
    a.sd(T0, 0x0080, S2);
    a.sd(T0, 0x00A0, S2);
    a.li32(A0, GIFSETUP);
    a.li32(A1, 7);
    a.jal("gif_send");
    a.li32(A0, 0);
    a.li32(A1, 0);
    a.li32(A2, 640);
    a.li32(A3, 448);
    a.li32(T0, DARK_BLUE);
    a.jal("rect");
    a.li32(A0, 32);
    a.li32(A1, 300);
    a.li32(A2, 608);
    a.li32(A3, 400);
    a.li32(T0, GREY);
    a.jal("rect");

    // SIF command layer.
    a.jal("sif_init");
    a.li32(A0, s_sif);
    a.jal("print");
    a.li32(T0, VARS);
    a.lw(A0, 0, T0);
    a.jal("print_hex");
    a.li32(A0, s_nl);
    a.jal("print");

    // sceCdInit(SCECdINoD): server 0x80000592, function 0, int mode.
    a.li32(A0, 0x8000_0592);
    a.li32(A1, CL_INIT);
    a.jal("bind");
    a.li32(T0, SENDBUF);
    a.li32(T1, 1);
    a.sw(T1, 0, T0);
    a.li32(A0, CL_INIT);
    a.li32(A1, 0);
    a.li32(A2, SENDBUF);
    a.li32(A3, 4);
    a.li32(T0, RESULT);
    a.li32(T1, 16);
    a.jal("call");
    a.li32(A0, s_init);
    a.jal("print");

    // sceCdSearchFile: server 0x80000597, function 0, { sceCdlFILE; char name[256]; void *dest }.
    a.li32(A0, 0x8000_0597);
    a.li32(A1, CL_SEARCH);
    a.jal("bind");
    a.li32(T0, SENDBUF);
    a.li32(T1, SENDBUF + 0x130);
    a.label("zero_send");
    a.sw(ZERO, 0, T0);
    a.addiu(T0, T0, 4);
    a.bne(T0, T1, "zero_send");
    a.li32(T0, s_name);
    a.li32(T1, SENDBUF + 0x20);
    a.label("copy_name");
    a.lbu(T2, 0, T0);
    a.sb(T2, 0, T1);
    a.addiu(T0, T0, 1);
    a.addiu(T1, T1, 1);
    a.bne(T2, ZERO, "copy_name");
    a.li32(T0, SENDBUF);
    a.li32(T1, FILEENT);
    a.sw(T1, 0x120, T0);
    a.li32(T0, RESULT | UNCACHED);
    a.sw(ZERO, 0, T0);
    a.li32(A0, CL_SEARCH);
    a.li32(A1, 0);
    a.li32(A2, SENDBUF);
    a.li32(A3, 0x124);
    a.li32(T0, RESULT);
    a.li32(T1, 4);
    a.jal("call");
    a.li32(T0, RESULT | UNCACHED);
    a.lw(T1, 0, T0);
    a.bne(T1, ZERO, "found");
    a.li32(A0, s_notfound);
    a.jal("print");
    a.j("fail_screen");
    a.label("found");
    a.li32(T0, FILEENT | UNCACHED);
    a.lw(S0, 0, T0); // LSN
    a.lw(S6, 4, T0); // size
    a.li32(A0, s_found);
    a.jal("print");
    a.addu(A0, S0, ZERO);
    a.jal("print_hex");
    a.li32(A0, s_size);
    a.jal("print");
    a.addu(A0, S6, ZERO);
    a.jal("print_hex");
    a.li32(A0, s_nl);
    a.jal("print");

    // sceCdRead in chunks: server 0x80000595, function 1,
    // { lsn, sectors, buf, mode (trycount 16, spindle 4, 2048 bytes), eeaddr1, eeaddr2 }.
    a.li32(A0, 0x8000_0595);
    a.li32(A1, CL_NCMD);
    a.jal("bind");
    a.srl(S1, S6, 11); // sectors left
    a.li32(S2, SEED); // xorshift state
    a.li32(S3, 0); // wrong words
    a.li32(S4, 0); // chunk index
    a.li32(S5, 0); // checksum (sum of words)
    a.label("chunk");
    a.beq(S1, ZERO, "done");
    a.li32(S7, CHUNK); // n = min(16, left)
    a.sltu(T0, S1, S7);
    a.beq(T0, ZERO, "n_ok");
    a.addu(S7, S1, ZERO);
    a.label("n_ok");
    a.li32(T0, SENDBUF);
    a.sw(S0, 0, T0);
    a.sw(S7, 4, T0);
    a.li32(T1, BUF);
    a.sw(T1, 8, T0);
    a.li32(T1, 0x0000_0410);
    a.sw(T1, 12, T0);
    a.li32(T1, EEADDR1);
    a.sw(T1, 16, T0);
    a.li32(T1, EEADDR2);
    a.sw(T1, 20, T0);
    a.li32(A0, CL_NCMD);
    a.li32(A1, 1);
    a.li32(A2, SENDBUF);
    a.li32(A3, 24);
    a.li32(T0, 0);
    a.li32(T1, 0);
    a.jal("call");
    // Verify n * 512 words.
    a.sll(T3, S7, 9);
    a.li32(T4, BUF | UNCACHED);
    a.li32(T8, 0); // wrong words in this chunk
    a.label("word");
    a.sll(T1, S2, 13);
    a.xor(S2, S2, T1);
    a.srl(T1, S2, 17);
    a.xor(S2, S2, T1);
    a.sll(T1, S2, 5);
    a.xor(S2, S2, T1);
    a.lw(T2, 0, T4);
    a.addu(S5, S5, T2);
    a.beq(T2, S2, "word_ok");
    a.addiu(T8, T8, 1);
    a.label("word_ok");
    a.addiu(T4, T4, 4);
    a.addiu(T3, T3, -1);
    a.bne(T3, ZERO, "word");
    a.addu(S3, S3, T8);
    // Bar for this chunk: x = 32 + 36 * i (16 per row), rows of height 40 from y 96.
    a.andi(T0, S4, 15);
    a.sll(T1, T0, 5);
    a.sll(T0, T0, 2);
    a.addu(T0, T0, T1); // 36 * (i % 16)
    a.addiu(A0, T0, 32);
    a.addiu(A2, T0, 64);
    a.srl(T0, S4, 4);
    a.sll(T1, T0, 6);
    a.sll(T0, T0, 3);
    a.subu(T0, T1, T0); // 56 * (i / 16)
    a.addiu(A1, T0, 96);
    a.addiu(A3, T0, 136);
    a.li32(T0, GREEN);
    a.beq(T8, ZERO, "bar_col");
    a.li32(T0, RED);
    a.label("bar_col");
    a.jal("rect");
    a.addu(S0, S0, S7);
    a.subu(S1, S1, S7);
    a.addiu(S4, S4, 1);
    a.j("chunk");

    a.label("done");
    a.bne(S3, ZERO, "bad");
    a.li32(A0, s_ok);
    a.jal("print");
    a.addu(A0, S5, ZERO);
    a.jal("print_hex");
    a.li32(A0, s_bytes);
    a.jal("print");
    a.addu(A0, S6, ZERO);
    a.jal("print_hex");
    a.li32(A0, s_nl);
    a.jal("print");
    a.li32(A0, 32);
    a.li32(A1, 300);
    a.li32(A2, 608);
    a.li32(A3, 400);
    a.li32(T0, GREEN);
    a.jal("rect");
    a.j("halt");
    a.label("bad");
    a.li32(A0, s_fail);
    a.jal("print");
    a.addu(A0, S3, ZERO);
    a.jal("print_hex");
    a.li32(A0, s_nl);
    a.jal("print");
    a.label("fail_screen");
    a.li32(A0, 32);
    a.li32(A1, 300);
    a.li32(A2, 608);
    a.li32(A3, 400);
    a.li32(T0, RED);
    a.jal("rect");
    a.label("halt");
    a.j("halt");

    // ---- print(a0 = string) ------------------------------------------------------------
    a.label("print");
    a.li32(T1, 0x1000_F180);
    a.label("print_loop");
    a.lbu(T0, 0, A0);
    a.beq(T0, ZERO, "print_end");
    a.sb(T0, 0, T1);
    a.addiu(A0, A0, 1);
    a.j("print_loop");
    a.label("print_end");
    a.jr(RA);

    // ---- print_hex(a0): eight hex digits --------------------------------------------------
    a.label("print_hex");
    a.li32(T1, 0x1000_F180);
    a.li32(T2, 8);
    a.li32(T3, s_hex);
    a.label("hex_loop");
    a.srl(T0, A0, 28);
    a.addu(T0, T0, T3);
    a.lbu(T0, 0, T0);
    a.sb(T0, 0, T1);
    a.sll(A0, A0, 4);
    a.addiu(T2, T2, -1);
    a.bne(T2, ZERO, "hex_loop");
    a.jr(RA);

    // ---- gif_send(a0 = packet, a1 = qwords): DMA channel 2, normal mode -------------------
    // Syscalls may clobber the temporaries: values needed after one live in s registers
    // (saved on the stack here) or in memory.
    a.label("gif_send");
    a.enter();
    a.sw(S6, 4, SP);
    a.sw(S7, 8, SP);
    a.addu(S7, A0, ZERO);
    a.addu(S6, A1, ZERO);
    a.li32(A0, 0);
    a.syscall(SYS_FLUSH_CACHE);
    a.li32(T6, 0x1000_E000);
    a.li32(T7, 1);
    a.sw(T7, 0, T6); // D_CTRL.DMAE
    a.li32(T6, 0x1000_A000);
    a.sw(S7, 0x10, T6);
    a.sw(S6, 0x20, T6);
    a.li32(T7, 0x101);
    a.sw(T7, 0x00, T6);
    a.label("gif_wait");
    a.lw(T7, 0, T6);
    a.andi(T7, T7, 0x100);
    a.bne(T7, ZERO, "gif_wait");
    a.lw(S6, 4, SP);
    a.lw(S7, 8, SP);
    a.leave();

    // ---- rect(a0 x0, a1 y0, a2 x1, a3 y1, t0 colour) -----------------------------------
    a.label("rect");
    a.enter();
    a.sw(S7, 4, SP);
    a.sw(T8, 8, SP);
    a.li32(T5, GIFRECT);
    a.sw(T0, 0x20, T5);
    for (x, y, off) in [(A0, A1, 0x30), (A2, A3, 0x40)] {
        a.addiu(T1, x, 1728);
        a.sll(T1, T1, 4);
        a.addiu(T2, y, 1824);
        a.sll(T2, T2, 20);
        a.or(T1, T1, T2);
        a.sw(T1, off, T5);
        a.sw(ZERO, off + 4, T5);
    }
    a.addu(A0, T5, ZERO);
    a.li32(A1, 5);
    a.jal("gif_send");
    a.lw(S7, 4, SP);
    a.lw(T8, 8, SP);
    a.leave();

    // ---- sif_send(a0 = descriptors): sceSifSetDma, wait for the transfer ------------------
    a.label("sif_send");
    a.enter();
    a.sw(S7, 4, SP);
    a.addu(S7, A0, ZERO);
    a.li32(A0, 0);
    a.syscall(SYS_FLUSH_CACHE);
    a.label("sif_retry");
    a.li32(A0, DMAT);
    a.addu(A1, S7, ZERO);
    a.syscall(SYS_SIF_SET_DMA);
    a.beq(V0, ZERO, "sif_retry");
    a.addu(S7, V0, ZERO);
    a.label("sif_wait");
    a.addu(A0, S7, ZERO);
    a.syscall(SYS_SIF_DMA_STAT);
    a.bltz(V0, "sif_sent");
    a.j("sif_wait");
    a.label("sif_sent");
    a.lw(S7, 4, SP);
    a.leave();

    // ---- packet(a0 = cid, a1 = psize | dsize << 8, a2 = data dest): header at PKT,
    //      descriptor for it as the last of a1 descriptors (t0 = index) ----------------------
    // (inlined below in the users)

    // ---- wait_end(): wait for an RPC_END packet in RECV ----------------------------------
    a.label("wait_end");
    a.enter();
    a.sw(S6, 4, SP);
    a.li32(S6, 0x0400_0000); // timeout
    a.label("wait_loop");
    a.li32(T4, RECV | UNCACHED);
    a.lw(T0, 8, T4);
    a.li32(T1, CMD_RPC_END);
    a.beq(T0, T1, "wait_done");
    a.beq(T0, ZERO, "wait_empty");
    // Another command (e.g. SET_SREG): drop it and re-arm the receive channel.
    a.sw(ZERO, 8, T4);
    a.syscall(SYS_SIF_SET_DCHAIN);
    a.label("wait_empty");
    a.addiu(S6, S6, -1);
    a.bne(S6, ZERO, "wait_loop");
    a.li32(A0, s_timeout);
    a.jal("print");
    a.j("fail_screen");
    a.label("wait_done");
    a.lw(S6, 4, SP);
    a.leave();

    // ---- sif_init: SIF command buffer handshake --------------------------------------------
    a.label("sif_init");
    a.enter();
    a.syscall(SYS_SIF_SET_DCHAIN);
    a.li32(A0, 0x8000_0000); // SIF_SYSREG_SUBADDR: IOP command buffer, if already known
    a.syscall(SYS_SIF_GET_REG);
    a.li32(S7, CMD_CHANGE_SADDR);
    a.bne(V0, ZERO, "have_iopbuf");
    a.label("wait_sifinit");
    a.li32(A0, 4); // SMFLAG
    a.syscall(SYS_SIF_GET_REG);
    a.lui(T0, 1); // SIF_STAT_SIFINIT
    a.and(T0, V0, T0);
    a.beq(T0, ZERO, "wait_sifinit");
    a.li32(A0, 2); // SUBADDR
    a.syscall(SYS_SIF_GET_REG);
    a.addu(A1, V0, ZERO);
    a.li32(T0, VARS);
    a.sw(V0, 0, T0);
    a.li32(A0, 0x8000_0000);
    a.syscall(SYS_SIF_SET_REG);
    a.li32(T0, VARS);
    a.lw(V0, 0, T0);
    a.li32(S7, CMD_INIT);
    a.label("have_iopbuf");
    a.li32(T0, VARS);
    a.sw(V0, 0, T0);
    // Packet { header, buff = RECV } (0x14 bytes).
    a.li32(T0, PKT);
    a.li32(T1, 0x14);
    a.sw(T1, 0, T0);
    a.sw(ZERO, 4, T0);
    a.sw(S7, 8, T0);
    a.sw(ZERO, 12, T0);
    a.li32(T1, RECV);
    a.sw(T1, 16, T0);
    a.li32(T2, DMAT);
    a.sw(T0, 0, T2);
    a.sw(V0, 4, T2);
    a.li32(T1, 0x14);
    a.sw(T1, 8, T2);
    a.li32(T1, SIF_DMA_ERT | SIF_DMA_INT_O);
    a.sw(T1, 12, T2);
    a.li32(A0, 1);
    a.jal("sif_send");
    a.li32(T0, CMD_INIT);
    a.bne(S7, T0, "sif_init_done");
    a.label("wait_cmdinit");
    a.li32(A0, 4);
    a.syscall(SYS_SIF_GET_REG);
    a.lui(T0, 2); // SIF_STAT_CMDINIT
    a.and(T0, V0, T0);
    a.beq(T0, ZERO, "wait_cmdinit");
    a.label("sif_init_done");
    a.leave();

    // ---- bind(a0 = server id, a1 = client) -----------------------------------------------
    a.label("bind");
    a.enter();
    a.sw(S6, 4, SP);
    a.sw(S7, 8, SP);
    a.addu(S6, A0, ZERO);
    a.addu(S7, A1, ZERO);
    a.label("bind_retry");
    a.li32(T0, RECV | UNCACHED);
    a.sw(ZERO, 8, T0);
    a.syscall(SYS_SIF_SET_DCHAIN);
    a.li32(T0, PKT);
    a.li32(T1, 0x24);
    a.sw(T1, 0, T0);
    a.sw(ZERO, 4, T0);
    a.li32(T1, CMD_RPC_BIND);
    a.sw(T1, 8, T0);
    a.sw(ZERO, 12, T0);
    a.sw(ZERO, 16, T0); // rec_id
    a.sw(T0, 20, T0); // pkt_addr
    a.sw(ZERO, 24, T0); // rpc_id
    a.sw(S7, 28, T0); // client
    a.sw(S6, 32, T0); // sid
    a.li32(T2, DMAT);
    a.sw(T0, 0, T2);
    a.li32(T1, VARS);
    a.lw(T1, 0, T1);
    a.sw(T1, 4, T2);
    a.li32(T1, 0x24);
    a.sw(T1, 8, T2);
    a.li32(T1, SIF_DMA_ERT | SIF_DMA_INT_O);
    a.sw(T1, 12, T2);
    a.li32(A0, 1);
    a.jal("sif_send");
    a.jal("wait_end");
    a.li32(T0, RECV | UNCACHED);
    a.lw(T1, 36, T0); // server
    a.lw(T2, 40, T0); // buff
    a.lw(T3, 44, T0); // cbuff
    a.sw(T1, 0, S7);
    a.sw(T2, 4, S7);
    a.sw(T3, 8, S7);
    a.bne(T1, ZERO, "bind_done");
    // Server not registered yet: wait a little and retry.
    a.li32(T0, 0x0010_0000);
    a.label("bind_delay");
    a.addiu(T0, T0, -1);
    a.bne(T0, ZERO, "bind_delay");
    a.j("bind_retry");
    a.label("bind_done");
    a.lw(S6, 4, SP);
    a.lw(S7, 8, SP);
    a.leave();

    // ---- call(a0 client, a1 function, a2 send buf, a3 send size, t0 recv buf, t1 recv size)
    a.label("call");
    a.enter();
    a.li32(T4, RECV | UNCACHED);
    a.sw(ZERO, 8, T4);
    a.li32(T4, VARS);
    for (i, r) in [A0, A1, A2, A3, T0, T1].into_iter().enumerate() {
        a.sw(r, 0x10 + 4 * i as i32, T4);
    }
    a.syscall(SYS_SIF_SET_DCHAIN);
    a.li32(T4, VARS);
    a.lw(T5, 0x10, T4);
    a.lw(T6, 0x14, T4);
    a.lw(A2, 0x18, T4);
    a.lw(A3, 0x1C, T4);
    a.lw(T7, 0x20, T4);
    a.lw(T8, 0x24, T4);
    a.li32(T0, PKT);
    a.sll(T1, A3, 8);
    a.ori(T1, T1, 0x38);
    a.sw(T1, 0, T0);
    a.lw(T2, 4, T5); // client buff
    a.sw(T2, 4, T0);
    a.li32(T1, CMD_RPC_CALL);
    a.sw(T1, 8, T0);
    a.sw(ZERO, 12, T0);
    a.sw(ZERO, 16, T0);
    a.sw(T0, 20, T0);
    a.sw(ZERO, 24, T0);
    a.sw(T5, 28, T0);
    a.sw(T6, 32, T0);
    a.sw(A3, 36, T0);
    a.sw(T7, 40, T0);
    a.sw(T8, 44, T0);
    a.li32(T1, 1);
    a.sw(T1, 48, T0); // rmode
    a.lw(T1, 0, T5);
    a.sw(T1, 52, T0); // server
    a.li32(T3, DMAT);
    a.li32(A0, 1);
    a.beq(A3, ZERO, "call_pkt");
    a.sw(A2, 0, T3); // data descriptor
    a.sw(T2, 4, T3);
    a.addiu(T1, A3, 15);
    a.srl(T1, T1, 4);
    a.sll(T1, T1, 4);
    a.sw(T1, 8, T3);
    a.sw(ZERO, 12, T3);
    a.addiu(T3, T3, 16);
    a.li32(A0, 2);
    a.label("call_pkt");
    a.sw(T0, 0, T3);
    a.li32(T1, VARS);
    a.lw(T1, 0, T1);
    a.sw(T1, 4, T3);
    a.li32(T1, 0x38);
    a.sw(T1, 8, T3);
    a.li32(T1, SIF_DMA_ERT | SIF_DMA_INT_O);
    a.sw(T1, 12, T3);
    a.jal("sif_send");
    a.jal("wait_end");
    a.leave();

    a.finish()
}

fn build_elf() -> Vec<u8> {
    let mut st = Strings { bytes: Vec::new() };
    let code = build_program(&mut st);
    assert!(code.len() <= (DATA - CODE_BASE) as usize, "code too large");
    assert!(st.bytes.len() <= 0x400, "strings too large");
    let (setup, rect) = gif_packets();
    let mut payload = code;
    payload.resize((DATA - CODE_BASE) as usize, 0);
    payload.extend_from_slice(&st.bytes);
    let at = |p: &mut Vec<u8>, addr: u32, d: &[u8]| {
        let o = (addr - CODE_BASE) as usize;
        if p.len() < o + d.len() {
            p.resize(o + d.len(), 0);
        }
        p[o..o + d.len()].copy_from_slice(d);
    };
    at(&mut payload, GIFSETUP, &setup);
    at(&mut payload, GIFRECT, &rect);
    payload.resize((DATA_END - CODE_BASE) as usize, 0);
    let memsz = MEM_END - CODE_BASE;

    let mut elf = vec![0u8; 0x1000];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 1;
    elf[5] = 1;
    elf[6] = 1;
    let put16 = |b: &mut Vec<u8>, o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put16(&mut elf, 0x10, 2);
    put16(&mut elf, 0x12, 8);
    put32(&mut elf, 0x14, 1);
    put32(&mut elf, 0x18, CODE_BASE);
    put32(&mut elf, 0x1C, 0x34);
    put32(&mut elf, 0x24, 0x2092_4001);
    put16(&mut elf, 0x28, 0x34);
    put16(&mut elf, 0x2A, 0x20);
    put16(&mut elf, 0x2C, 1);
    let ph = 0x34;
    put32(&mut elf, ph, 1);
    put32(&mut elf, ph + 4, 0x1000);
    put32(&mut elf, ph + 8, CODE_BASE);
    put32(&mut elf, ph + 12, CODE_BASE);
    put32(&mut elf, ph + 16, payload.len() as u32);
    put32(&mut elf, ph + 20, memsz);
    put32(&mut elf, ph + 24, 7);
    put32(&mut elf, ph + 28, 0x1000);
    elf.extend_from_slice(&payload);
    elf
}

/// Writes an image; on Windows the file is marked sparse first so the large zero areas of
/// the DVD images take no disk space.
fn write_image(path: &Path, files: &[(String, Vec<u8>)], opt: &Options) {
    let img = build(files, opt).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    std::fs::File::create(path).expect("create image");
    if cfg!(windows) && img.total_sectors > 100_000 {
        let _ = std::process::Command::new("fsutil").args(["sparse", "setflag"]).arg(path).output();
    }
    img.write_to(path).expect("write image");
    println!("wrote {}: {} sectors ({:.2} GB)", path.display(), img.total_sectors, img.total_sectors as f64 * 2048.0 / 1e9);
    for (p, l, s) in &img.files {
        println!("  {p:<16} LBA {l:>9}  size {s:>8}  byte offset {}", l * 2048);
    }
}

fn cnf(boot: &str) -> (String, Vec<u8>) {
    let t = format!("BOOT2 = cdrom0:\\{boot};1\r\nVER = 1.00\r\nVMODE = NTSC\r\n");
    ("SYSTEM.CNF".into(), t.into_bytes())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut out = String::from("target/discs");
    let mut dvd = true;
    for a in args.by_ref() {
        match a.as_str() {
            "--no-dvd" => dvd = false,
            _ => out = a,
        }
    }
    let out = Path::new(&out);
    std::fs::create_dir_all(out).expect("create output dir");

    let elf = build_elf();
    // The ELF must load with the core's loader (same checks the kernel does).
    let mut bus = ps2_core::bus::Bus::new();
    let entry = ps2_core::elf::load(&elf, &mut bus).expect("generated ELF must load");
    assert_eq!(entry, CODE_BASE);
    std::fs::write(out.join("disctest.elf"), &elf).expect("write elf");
    println!("wrote {} ({} bytes)", out.join("disctest.elf").display(), elf.len());

    let data = data_bin();
    let boot = "SLPS_990.01";
    let files = vec![cnf(boot), (boot.into(), elf.clone()), ("DATA.BIN".into(), data.clone())];
    write_image(&out.join("disctest-cd.iso"), &files, &Options { volume_id: "DISCTEST".into(), ..Default::default() });

    match std::fs::read("web/demo.elf") {
        Ok(demo) => {
            let files = vec![cnf("SLPS_990.02"), ("SLPS_990.02".into(), demo)];
            write_image(&out.join("demo-cd.iso"), &files, &Options { volume_id: "DEMO".into(), ..Default::default() });
        }
        Err(e) => println!("web/demo.elf not readable ({e}); demo-cd.iso skipped"),
    }

    if dvd {
        let opt = Options {
            volume_id: "DISCTEST_DVD".into(),
            total_sectors: Some(2_295_104),
            udf_vrs: true,
            layer1_start: None,
            placements: vec![("DATA.BIN".into(), 2_200_000)],
        };
        write_image(&out.join("disctest-dvd.iso"), &files, &opt);
        let opt = Options {
            volume_id: "DISCTEST_DVD9".into(),
            total_sectors: Some(4_000_000),
            udf_vrs: true,
            layer1_start: Some(2_000_000),
            placements: vec![("DATA.BIN".into(), 3_500_000)],
        };
        write_image(&out.join("disctest-dvd9.iso"), &files, &opt);
    }
}
