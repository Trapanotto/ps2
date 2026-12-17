//! A self-contained EE test program for GS local->host transfers (used by the tests in
//! `gs::gpu` and by `examples/gsreadtest.rs`, which writes it as an ELF for the browser).
//!
//! The program runs a table of steps in one frame. Each step sends a GIF packet (drawing,
//! uploads, copies and finally TRXDIR = 1, all in the same packet so the transfer starts while
//! the drawing is still pending) and reads the data back:
//!   mode 0: VIF1 DMA (CHCR.DIR = 0) started after the GIF packet
//!   mode 1: VIF1 DMA started before the GIF packet (waits for the data)
//!   mode 2: EE reads of the VIF1 FIFO (LQ 0x10005000)
//! `read_qwc` may be smaller than the transfer (partial read; the next TRXDIR drops the rest).
//! Afterwards it prints "readback <hash> ... <hash>\n" (djb2 of each result buffer) to the EE
//! SIO and shows the framebuffer.

pub const CODE_BASE: u32 = 0x0010_0000;
const TABLE: u32 = 0x0011_0000;
const PACKETS: u32 = 0x0012_0000;
/// Result buffers (each step's data at its own offset, 64 KB apart).
pub const RESULTS: u32 = 0x0020_0000;
pub const RESULT_STRIDE: u32 = 0x1_0000;

/// One step: the transfer it reads (for reference checks) and how.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub mode: u32,
    pub read_qwc: u32,
    /// [psm, bp, bw, x, y, w, h] of the local->host transfer.
    pub src: [u32; 7],
}

// GS register addresses (A+D).
const PRIM: u8 = 0x00;
const RGBAQ: u8 = 0x01;
const UV: u8 = 0x03;
const XYZ2: u8 = 0x05;
const TEX0_1: u8 = 0x06;
const TEX1_1: u8 = 0x14;
const XYOFFSET_1: u8 = 0x18;
const PRMODECONT: u8 = 0x1A;
const TEXFLUSH: u8 = 0x3F;
const SCISSOR_1: u8 = 0x40;
const ALPHA_1: u8 = 0x42;
const DIMX: u8 = 0x44;
const DTHE: u8 = 0x45;
const COLCLAMP: u8 = 0x46;
const TEST_1: u8 = 0x47;
const FRAME_1: u8 = 0x4C;
const ZBUF_1: u8 = 0x4E;
const BITBLTBUF: u8 = 0x50;
const TRXPOS: u8 = 0x51;
const TRXREG: u8 = 0x52;
const TRXDIR: u8 = 0x53;

const CT32: u32 = 0x00;
const CT24: u32 = 0x01;
const CT16: u32 = 0x02;
const T8: u32 = 0x13;
const T4: u32 = 0x14;
const T8H: u32 = 0x1B;
const T4HH: u32 = 0x2C;

/// GIF packet builder: runs of A+D writes and IMAGE data.
#[derive(Default)]
struct Pkt {
    bytes: Vec<u8>,
    ad: Vec<(u64, u8)>,
}

impl Pkt {
    fn ad(&mut self, reg: u8, v: u64) -> &mut Self {
        self.ad.push((v, reg));
        self
    }
    fn close_ad(&mut self) {
        if self.ad.is_empty() {
            return;
        }
        let n = self.ad.len() as u64;
        self.bytes.extend_from_slice(&(n | (1u64 << 60)).to_le_bytes());
        self.bytes.extend_from_slice(&0xEu64.to_le_bytes());
        for (v, r) in self.ad.drain(..) {
            self.bytes.extend_from_slice(&v.to_le_bytes());
            self.bytes.extend_from_slice(&(r as u64).to_le_bytes());
        }
    }
    fn image(&mut self, data: &[u8]) {
        self.close_ad();
        let qw = data.len().div_ceil(16) as u64;
        self.bytes.extend_from_slice(&(qw | (2u64 << 58)).to_le_bytes());
        self.bytes.extend_from_slice(&0u64.to_le_bytes());
        self.bytes.extend_from_slice(data);
        self.bytes.resize(self.bytes.len().div_ceil(16) * 16, 0);
    }
    fn upload(&mut self, psm: u32, bp: u32, bw: u32, w: u32, h: u32, data: &[u8]) {
        self.ad(BITBLTBUF, ((bp as u64) << 32) | ((bw as u64) << 48) | ((psm as u64) << 56))
            .ad(TRXPOS, 0)
            .ad(TRXREG, w as u64 | ((h as u64) << 32))
            .ad(TRXDIR, 0);
        self.image(data);
    }
    fn download(&mut self, s: [u32; 7]) {
        let [psm, bp, bw, x, y, w, h] = s;
        self.ad(BITBLTBUF, bp as u64 | ((bw as u64) << 16) | ((psm as u64) << 24))
            .ad(TRXPOS, x as u64 | ((y as u64) << 16))
            .ad(TRXREG, w as u64 | ((h as u64) << 32))
            .ad(TRXDIR, 1);
    }
    fn finish(mut self) -> Vec<u8> {
        self.close_ad();
        self.bytes
    }
}

fn xyz(x: u32, y: u32) -> u64 {
    ((x * 16) as u64) | (((y * 16) as u64) << 16)
}
fn rgba(r: u8, g: u8, b: u8, a: u8) -> u64 {
    r as u64 | (g as u64) << 8 | (b as u64) << 16 | (a as u64) << 24 | (0x3F80_0000u64 << 32)
}
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (s >> 16) as u8
        })
        .collect()
}

const FB: [u32; 3] = [0, 10, CT32]; // block address, width (64 px units), format
const TEX_BP: u32 = 0x3000;
const C16_FBP: u32 = 0x120; // page; block address 0x120 * 32
const T8_BP: u32 = 0x3400;
const T4_BP: u32 = 0x3800;
const COPY_BP: u32 = 0x3C00;

/// The GIF packets and step descriptions.
pub fn steps() -> Vec<(Vec<u8>, Step)> {
    let mut out = Vec::new();
    let frame_ct32 = (FB[1] as u64) << 16 | (FB[2] as u64) << 24;

    // 1: clear, textured sprite (2x), Gouraud triangle; read 128x128 CT32 by DMA after.
    let mut p = Pkt::default();
    p.ad(FRAME_1, frame_ct32)
        .ad(ZBUF_1, 0x100 | (1u64 << 32))
        .ad(XYOFFSET_1, 0)
        .ad(SCISSOR_1, (639u64 << 16) | (447u64 << 48))
        .ad(TEST_1, (1 << 16) | (1 << 17))
        .ad(PRMODECONT, 1)
        .ad(COLCLAMP, 1)
        .ad(DTHE, 0)
        .ad(PRIM, 6)
        .ad(RGBAQ, rgba(0x20, 0x30, 0x40, 0x80))
        .ad(XYZ2, xyz(0, 0))
        .ad(XYZ2, xyz(640, 448));
    p.upload(CT32, TEX_BP, 1, 64, 64, &pattern(64 * 64 * 4, 1));
    let tex0 = TEX_BP as u64 | (1 << 14) | ((CT32 as u64) << 20) | (6 << 26) | (6 << 30) | (1 << 34) | (1 << 35);
    p.ad(TEXFLUSH, 0)
        .ad(TEX0_1, tex0)
        .ad(TEX1_1, 0)
        .ad(PRIM, 6 | (1 << 4) | (1 << 8))
        .ad(UV, 0)
        .ad(XYZ2, xyz(64, 64))
        .ad(UV, (64 * 16) | ((64 * 16) << 16))
        .ad(XYZ2, xyz(192, 192))
        .ad(PRIM, 3 | (1 << 3))
        .ad(RGBAQ, rgba(0xFF, 0, 0, 0x80))
        .ad(XYZ2, xyz(80, 180))
        .ad(RGBAQ, rgba(0, 0xFF, 0, 0x80))
        .ad(XYZ2, xyz(180, 70))
        .ad(RGBAQ, rgba(0, 0, 0xFF, 0x80))
        .ad(XYZ2, xyz(190, 190));
    let s = [CT32, FB[0], FB[1], 64, 64, 128, 128];
    p.download(s);
    out.push((p.finish(), Step { mode: 0, read_qwc: 4096, src: s }));

    // 2: CT16 buffer with dithering and blending; DMA started before the packet.
    let mut p = Pkt::default();
    p.ad(FRAME_1, C16_FBP as u64 | (4 << 16) | ((CT16 as u64) << 24))
        .ad(DTHE, 1)
        .ad(DIMX, 0x1357_0246_7531_6420)
        .ad(PRIM, 3 | (1 << 3))
        .ad(RGBAQ, rgba(0xF0, 0x10, 0x80, 0x80))
        .ad(XYZ2, xyz(0, 0))
        .ad(RGBAQ, rgba(0x10, 0xE0, 0x30, 0x80))
        .ad(XYZ2, xyz(64, 8))
        .ad(RGBAQ, rgba(0x30, 0x40, 0xF0, 0x80))
        .ad(XYZ2, xyz(20, 64))
        .ad(ALPHA_1, 0x44)
        .ad(PRIM, 6 | (1 << 6))
        .ad(RGBAQ, rgba(0xFF, 0xFF, 0x00, 0x40))
        .ad(XYZ2, xyz(16, 16))
        .ad(XYZ2, xyz(48, 48));
    let s = [CT16, C16_FBP * 32, 4, 0, 0, 64, 64];
    p.download(s);
    out.push((p.finish(), Step { mode: 1, read_qwc: 512, src: s }));

    // 3: flat sprite, then a large transfer of which only 100 quadwords are read (FIFO).
    let mut p = Pkt::default();
    p.ad(FRAME_1, frame_ct32)
        .ad(DTHE, 0)
        .ad(PRIM, 6)
        .ad(RGBAQ, rgba(0x80, 0x10, 0x10, 0x80))
        .ad(XYZ2, xyz(0, 0))
        .ad(XYZ2, xyz(256, 40));
    let s = [CT32, FB[0], FB[1], 0, 0, 256, 64];
    p.download(s);
    out.push((p.finish(), Step { mode: 2, read_qwc: 100, src: s }));

    // 4: local->local copy, then read the copy (FIFO, complete).
    let mut p = Pkt::default();
    p.ad(BITBLTBUF, FB[0] as u64 | ((FB[1] as u64) << 16) | ((COPY_BP as u64) << 32) | (1u64 << 48))
        .ad(TRXPOS, 64 | (64 << 16))
        .ad(TRXREG, 32 | (32u64 << 32))
        .ad(TRXDIR, 2);
    let s = [CT32, COPY_BP, 1, 0, 0, 32, 32];
    p.download(s);
    out.push((p.finish(), Step { mode: 2, read_qwc: 256, src: s }));

    // 5: T4 upload and read back (DMA).
    let mut p = Pkt::default();
    p.upload(T4, T4_BP, 2, 64, 32, &pattern(64 * 32 / 2, 5));
    let s = [T4, T4_BP, 2, 0, 0, 64, 32];
    p.download(s);
    out.push((p.finish(), Step { mode: 0, read_qwc: 64, src: s }));

    // 6: T8 upload, read a sub-rectangle (FIFO).
    let mut p = Pkt::default();
    p.upload(T8, T8_BP, 2, 64, 32, &pattern(64 * 32, 6));
    let s = [T8, T8_BP, 2, 8, 4, 32, 16];
    p.download(s);
    out.push((p.finish(), Step { mode: 2, read_qwc: 32, src: s }));

    // 7: CT24 view of the framebuffer (DMA).
    let mut p = Pkt::default();
    let s = [CT24, FB[0], FB[1], 64, 64, 16, 16];
    p.download(s);
    out.push((p.finish(), Step { mode: 0, read_qwc: 48, src: s }));

    // 8: alpha bytes / top nibbles of the framebuffer (T8H by DMA before, T4HH by FIFO).
    let mut p = Pkt::default();
    let s = [T8H, FB[0], FB[1], 64, 64, 32, 8];
    p.download(s);
    out.push((p.finish(), Step { mode: 1, read_qwc: 16, src: s }));
    let mut p = Pkt::default();
    let s = [T4HH, FB[0], FB[1], 96, 96, 32, 8];
    p.download(s);
    out.push((p.finish(), Step { mode: 2, read_qwc: 8, src: s }));
    out
}

// ---- tiny R5900 assembler ----------------------------------------------------------------

const ZERO: u32 = 0;
const T0: u32 = 8;
const T1: u32 = 9;
const T2: u32 = 10;
const T3: u32 = 11;
const T4R: u32 = 12;
const T5: u32 = 13;
const T6: u32 = 14;
const T7: u32 = 15;
const S0: u32 = 16;
const S1: u32 = 17;
const S2: u32 = 18;
const V0: u32 = 2;
const SP: u32 = 29;

#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    labels: std::collections::HashMap<&'static str, usize>,
    fixups: Vec<(usize, &'static str, bool)>,
}

fn it(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn rt(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}

impl Asm {
    fn e(&mut self, w: u32) {
        self.words.push(w);
    }
    fn label(&mut self, n: &'static str) {
        self.labels.insert(n, self.words.len());
    }
    fn li(&mut self, r: u32, v: u32) {
        if v <= 0xFFFF {
            self.e(it(0x0D, ZERO, r, v));
        } else {
            self.e(it(0x0F, 0, r, v >> 16));
            if v & 0xFFFF != 0 {
                self.e(it(0x0D, r, r, v & 0xFFFF));
            }
        }
    }
    fn addiu(&mut self, d: u32, s: u32, imm: i32) {
        self.e(it(0x09, s, d, imm as u32));
    }
    fn andi(&mut self, d: u32, s: u32, imm: u32) {
        self.e(it(0x0C, s, d, imm));
    }
    fn sltiu(&mut self, d: u32, s: u32, imm: u32) {
        self.e(it(0x0B, s, d, imm));
    }
    fn addu(&mut self, d: u32, s: u32, t: u32) {
        self.e(rt(0x21, s, t, d, 0));
    }
    fn sll(&mut self, d: u32, t: u32, sa: u32) {
        self.e(rt(0x00, 0, t, d, sa));
    }
    fn srl(&mut self, d: u32, t: u32, sa: u32) {
        self.e(rt(0x02, 0, t, d, sa));
    }
    fn lw(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x23, b, t, off as u32));
    }
    fn sw(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x2B, b, t, off as u32));
    }
    fn sd(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x3F, b, t, off as u32));
    }
    fn lbu(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x24, b, t, off as u32));
    }
    fn sb(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x28, b, t, off as u32));
    }
    fn lq(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x1E, b, t, off as u32));
    }
    fn sq(&mut self, t: u32, off: i32, b: u32) {
        self.e(it(0x1F, b, t, off as u32));
    }
    fn br(&mut self, op: u32, s: u32, t: u32, l: &'static str) {
        self.fixups.push((self.words.len(), l, false));
        self.e(it(op, s, t, 0));
        self.e(0); // delay slot
    }
    fn beq(&mut self, s: u32, t: u32, l: &'static str) {
        self.br(0x04, s, t, l);
    }
    fn bne(&mut self, s: u32, t: u32, l: &'static str) {
        self.br(0x05, s, t, l);
    }
    fn j(&mut self, l: &'static str) {
        self.fixups.push((self.words.len(), l, true));
        self.e(0x0800_0000);
        self.e(0);
    }
    fn finish(mut self) -> Vec<u8> {
        for &(i, n, jump) in &self.fixups {
            let t = self.labels[n];
            if jump {
                self.words[i] |= ((CODE_BASE + 4 * t as u32) >> 2) & 0x03FF_FFFF;
            } else {
                self.words[i] |= ((t as i32 - (i as i32 + 1)) as u32) & 0xFFFF;
            }
        }
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

fn program() -> Vec<u8> {
    let mut a = Asm::default();
    a.li(SP, 0x01F0_0000);
    a.li(S2, 0x1200_0000);
    a.li(T0, 0x200);
    a.sd(T0, 0x1000, S2); // CSR = RESET
    a.li(T0, 1);
    a.sd(T0, 0x1040, S2); // BUSDIR = GS -> host
    a.li(T6, 0x1000_3C00);
    a.li(T0, 1 << 23);
    a.sw(T0, 0, T6); // VIF1_STAT.FDR
    a.li(T6, 0x1000_E000);
    a.li(T0, 1);
    a.sw(T0, 0, T6); // D_CTRL = DMAE

    a.li(S1, TABLE);
    a.li(T6, 0x1000_A000); // D2 (GIF)
    a.li(T7, 0x1000_9000); // D1 (VIF1)
    a.label("step");
    a.lw(T0, 0, S1); // packet address (0 = end)
    a.beq(T0, ZERO, "done");
    a.lw(T1, 4, S1); // packet qwc
    a.lw(T2, 8, S1); // mode
    a.lw(T3, 12, S1); // read qwc
    a.lw(T5, 16, S1); // destination
    // mode 1: VIF1 DMA first
    a.addiu(T4R, ZERO, 1);
    a.bne(T2, T4R, "gif");
    a.sw(T5, 0x10, T7);
    a.sw(T3, 0x20, T7);
    a.li(S0, 0x100);
    a.sw(S0, 0, T7); // CHCR = STR, DIR = to memory
    a.label("gif");
    a.sw(T0, 0x10, T6);
    a.sw(T1, 0x20, T6);
    a.li(S0, 0x101);
    a.sw(S0, 0, T6);
    a.label("gif_wait");
    a.lw(S0, 0, T6);
    a.andi(S0, S0, 0x100);
    a.bne(S0, ZERO, "gif_wait");
    // mode 0: VIF1 DMA now
    a.bne(T2, ZERO, "not0");
    a.sw(T5, 0x10, T7);
    a.sw(T3, 0x20, T7);
    a.li(S0, 0x100);
    a.sw(S0, 0, T7);
    a.label("not0");
    a.addiu(T4R, ZERO, 2);
    a.beq(T2, T4R, "fifo");
    a.label("vif_wait");
    a.lw(S0, 0, T7);
    a.andi(S0, S0, 0x100);
    a.bne(S0, ZERO, "vif_wait");
    a.j("next");
    // mode 2: EE reads of the FIFO
    a.label("fifo");
    a.li(T4R, 0x1000_5000);
    a.label("fifo_loop");
    a.beq(T3, ZERO, "next");
    a.lq(S0, 0, T4R);
    a.sq(S0, 0, T5);
    a.addiu(T5, T5, 16);
    a.addiu(T3, T3, -1);
    a.j("fifo_loop");
    a.label("next");
    a.addiu(S1, S1, 32);
    a.j("step");

    // djb2 per result buffer, printed as "readback xxxxxxxx ... xxxxxxxx\n".
    a.label("done");
    a.li(T0, 0);
    a.sd(T0, 0x1040, S2); // BUSDIR = host -> GS
    a.li(T6, 0x1000_F180);
    a.li(T0, TABLE + 0x800); // "readback"
    a.label("print");
    a.lbu(T2, 0, T0);
    a.beq(T2, ZERO, "hex");
    a.sb(T2, 0, T6);
    a.addiu(T0, T0, 1);
    a.j("print");
    a.label("hex");
    a.li(S0, RESULTS); // buffer start
    a.label("buf");
    a.li(T2, 32);
    a.sb(T2, 0, T6); // ' '
    a.li(T0, RESULT_STRIDE);
    a.addu(T1, S0, T0);
    a.li(V0, 5381);
    a.label("hash");
    a.lbu(T2, 0, S0);
    a.sll(T3, V0, 5);
    a.addu(V0, V0, T3);
    a.addu(V0, V0, T2);
    a.addiu(S0, S0, 1);
    a.bne(S0, T1, "hash");
    a.li(T1, 8);
    a.label("hex_loop");
    a.srl(T2, V0, 28);
    a.sll(V0, V0, 4);
    a.sltiu(T3, T2, 10);
    a.beq(T3, ZERO, "letter");
    a.addiu(T2, T2, 48);
    a.j("emit");
    a.label("letter");
    a.addiu(T2, T2, 87);
    a.label("emit");
    a.sb(T2, 0, T6);
    a.addiu(T1, T1, -1);
    a.bne(T1, ZERO, "hex_loop");
    a.li(T0, RESULTS + 9 * RESULT_STRIDE);
    a.bne(S0, T0, "buf");
    a.li(T2, 10);
    a.sb(T2, 0, T6);

    // Show the framebuffer (640x448 CT32 at 0).
    a.li(T0, 0xFF25);
    a.sd(T0, 0x0000, S2); // PMODE
    a.li(T0, 1);
    a.sd(T0, 0x0020, S2); // SMODE2
    a.li(T0, 10 << 9);
    a.sd(T0, 0x0070, S2); // DISPFB1
    // DISPLAY1 = 636 | 50 << 12 | 3 << 23 | 2559 << 32 | 447 << 44, built from halves.
    a.li(T0, 636 | (50 << 12) | (3 << 23));
    a.sw(T0, 0x0080, S2);
    a.li(T0, 2559 | (447 << 12));
    a.sw(T0, 0x0084, S2);
    a.label("idle");
    a.j("idle");
    a.finish()
}

/// The ELF image and its steps.
pub fn build() -> (Vec<u8>, Vec<Step>) {
    let code = program();
    assert!(code.len() <= 0x1_0000);
    let mut payload = code;
    payload.resize((TABLE - CODE_BASE) as usize, 0);
    let st = steps();
    let mut table = Vec::new();
    let mut packets = Vec::new();
    let mut steps_out = Vec::new();
    for (i, (pkt, s)) in st.iter().enumerate() {
        let addr = PACKETS + packets.len() as u32;
        for w in [addr, (pkt.len() / 16) as u32, s.mode, s.read_qwc, RESULTS + i as u32 * RESULT_STRIDE, 0, 0, 0] {
            table.extend_from_slice(&w.to_le_bytes());
        }
        packets.extend_from_slice(pkt);
        steps_out.push(*s);
    }
    table.resize(table.len() + 32, 0);
    assert!(st.len() <= 9 && table.len() <= 0x800);
    payload.extend_from_slice(&table);
    payload.resize((TABLE - CODE_BASE + 0x800) as usize, 0);
    payload.extend_from_slice(b"readback\0");
    payload.resize((PACKETS - CODE_BASE) as usize, 0);
    payload.extend_from_slice(&packets);
    assert!(PACKETS as usize + packets.len() <= RESULTS as usize);

    let mut elf = vec![0u8; 0x1000];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 1;
    elf[5] = 1;
    elf[6] = 1;
    let p16 = |b: &mut Vec<u8>, o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let p32 = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    p16(&mut elf, 0x10, 2);
    p16(&mut elf, 0x12, 8);
    p32(&mut elf, 0x14, 1);
    p32(&mut elf, 0x18, CODE_BASE);
    p32(&mut elf, 0x1C, 0x34);
    p32(&mut elf, 0x24, 0x2092_4001);
    p16(&mut elf, 0x28, 0x34);
    p16(&mut elf, 0x2A, 0x20);
    p16(&mut elf, 0x2C, 1);
    let ph = 0x34;
    p32(&mut elf, ph, 1);
    p32(&mut elf, ph + 4, 0x1000);
    p32(&mut elf, ph + 8, CODE_BASE);
    p32(&mut elf, ph + 12, CODE_BASE);
    p32(&mut elf, ph + 16, payload.len() as u32);
    p32(&mut elf, ph + 20, payload.len() as u32);
    p32(&mut elf, ph + 24, 7);
    p32(&mut elf, ph + 28, 0x1000);
    elf.extend_from_slice(&payload);
    (elf, steps_out)
}
