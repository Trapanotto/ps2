//! Generates `web/demo.elf`: a libc-free EE program that clears the screen and draws a
//! moving Gouraud triangle through GIF DMA (channel 2) every frame.
//!
//!   cargo run --example gen_demo            # writes web/demo.elf and validates it with elf::load
//!   cargo run --example gen_demo -- --run   # additionally runs a few frames on the emulator
//!
//! Layout: code at 0x00100000 (entry), GIF packet data at 0x00101000.

use std::collections::HashMap;

const CODE_BASE: u32 = 0x0010_0000;
const DATA_BASE: u32 = 0x0010_1000;

// Register numbers.
const ZERO: u32 = 0;
const T0: u32 = 8;
const T1: u32 = 9;
const T2: u32 = 10;
const T3: u32 = 11;
const T5: u32 = 13;
const T6: u32 = 14;
const T7: u32 = 15;
const S0: u32 = 16;
const S1: u32 = 17;
const S2: u32 = 18;
const T8: u32 = 24;
const T9: u32 = 25;
const SP: u32 = 29;
const RA: u32 = 31;
const V0: u32 = 2;
const V1: u32 = 3;
const A0: u32 = 4;
const A1: u32 = 5;
const A2: u32 = 6;
const A3: u32 = 7;
const SEMA_STRUCT: u32 = DATA_BASE + 0x900;
const SEMA_ID: u32 = DATA_BASE + 0x940;
const FRAME_CTR: u32 = DATA_BASE + 0x950;

#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    fixups: Vec<(usize, &'static str, bool)>, // (index, label, is_jump)
    addr_fixups: Vec<(usize, &'static str)>, // lui+ori pair loading a label address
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
    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.words.len());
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
    fn sltiu(&mut self, rt: u32, rs: u32, imm: i32) {
        self.emit(itype(0x0B, rs, rt, imm as u32));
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
    fn sll(&mut self, rd: u32, rt: u32, sa: u32) {
        self.emit(rtype(0x00, 0, rt, rd, sa));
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
    fn ld(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x37, base, rt, off as u32));
    }
    fn sd(&mut self, rt: u32, off: i32, base: u32) {
        self.emit(itype(0x3F, base, rt, off as u32));
    }
    fn beq(&mut self, rs: u32, rt: u32, label: &'static str) {
        self.fixups.push((self.words.len(), label, false));
        self.emit(itype(0x04, rs, rt, 0));
    }
    fn bne(&mut self, rs: u32, rt: u32, label: &'static str) {
        self.fixups.push((self.words.len(), label, false));
        self.emit(itype(0x05, rs, rt, 0));
    }
    fn j(&mut self, label: &'static str) {
        self.fixups.push((self.words.len(), label, true));
        self.emit(0x0800_0000);
    }
    fn syscall(&mut self, n: u32) {
        self.addiu(V1, ZERO, n as i32);
        self.emit(0x0000_000C);
    }
    fn jr(&mut self, rs: u32) {
        self.emit(rtype(0x08, rs, 0, 0, 0));
    }
    /// lui+ori loading the address of a label.
    fn la(&mut self, rt: u32, label: &'static str) {
        self.addr_fixups.push((self.words.len(), label));
        self.lui(rt, 0);
        self.ori(rt, rt, 0);
    }
    /// Load a 32-bit value (zero-extended when it fits in 31 bits).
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
    /// Load a full 64-bit value.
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

    fn finish(mut self) -> Vec<u8> {
        for &(i, name, is_jump) in &self.fixups {
            let t = *self.labels.get(name).unwrap_or_else(|| panic!("undefined label {name}"));
            if is_jump {
                let addr = CODE_BASE + 4 * t as u32;
                self.words[i] |= (addr >> 2) & 0x03FF_FFFF;
            } else {
                let off = t as i32 - (i as i32 + 1);
                assert!(off >= -32768 && off < 32768);
                self.words[i] |= (off as u32) & 0xFFFF;
            }
        }
        for &(i, name) in &self.addr_fixups {
            let t = *self.labels.get(name).unwrap_or_else(|| panic!("undefined label {name}"));
            let addr = CODE_BASE + 4 * t as u32;
            self.words[i] |= addr >> 16;
            self.words[i + 1] |= addr & 0xFFFF;
        }
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// Append an A+D entry (data, register address); returns the offset of the data dword.
fn ad(buf: &mut Vec<u8>, data: u64, addr: u8) -> usize {
    let off = buf.len();
    buf.extend_from_slice(&data.to_le_bytes());
    buf.extend_from_slice(&(addr as u64).to_le_bytes());
    off
}

/// Build the static GIF packet; returns (bytes, qword count, offsets of the 3 triangle XYZ2 entries).
fn build_packet() -> (Vec<u8>, u32, [usize; 3]) {
    let mut p = vec![0u8; 16]; // GIF tag, filled below
    let mut n = 0u64;
    let mut add = |p: &mut Vec<u8>, d: u64, a: u8| {
        n += 1;
        ad(p, d, a)
    };
    let xy = |x: u32, y: u32| (x as u64) | ((y as u64) << 16);
    let q1: u64 = 0x3F80_0000u64 << 32;
    let rgba = |r: u64, g: u64, b: u64, a: u64| r | (g << 8) | (b << 16) | (a << 24) | q1;

    add(&mut p, 10 << 16, 0x4C); // FRAME_1: fbp 0, fbw 10, PSMCT32
    add(&mut p, 0x8C | (1 << 32), 0x4E); // ZBUF_1: zbp 0x8C, PSMZ32, ZMSK=1
    add(&mut p, (1728u64 * 16) | ((1824u64 * 16) << 32), 0x18); // XYOFFSET_1
    add(&mut p, (639u64 << 16) | (447u64 << 48), 0x40); // SCISSOR_1
    add(&mut p, (1 << 16) | (1 << 17), 0x47); // TEST_1: ZTE=1, ZTST=ALWAYS
    add(&mut p, 1, 0x1A); // PRMODECONT: use PRIM register
    add(&mut p, 6, 0x00); // PRIM: sprite
    add(&mut p, rgba(0x10, 0x10, 0x30, 0x80), 0x01); // RGBAQ: dark background
    add(&mut p, xy(1728 * 16, 1824 * 16), 0x05); // XYZ2 top-left
    add(&mut p, xy(2368 * 16, 2272 * 16), 0x05); // XYZ2 bottom-right
    add(&mut p, 3 | (1 << 3), 0x00); // PRIM: gouraud triangle
    add(&mut p, rgba(0xFF, 0, 0, 0x80), 0x01);
    let v0 = add(&mut p, 0, 0x05);
    add(&mut p, rgba(0, 0xFF, 0, 0x80), 0x01);
    let v1 = add(&mut p, 0, 0x05);
    add(&mut p, rgba(0, 0, 0xFF, 0x80), 0x01);
    let v2 = add(&mut p, 0, 0x05);

    // GIF tag: NLOOP=n, EOP=1, PRE=0, FLG=PACKED, NREG=1, REGS=A+D (0xE).
    let lo = n | (1 << 15) | (1u64 << 60);
    p[0..8].copy_from_slice(&lo.to_le_bytes());
    p[8..16].copy_from_slice(&0xEu64.to_le_bytes());
    let qwc = (p.len() / 16) as u32;
    (p, qwc, [v0, v1, v2])
}

fn build_program(qwc: u32, verts: [usize; 3]) -> Vec<u8> {
    let mut a = Asm::default();
    let v = |i: usize| (verts[i]) as i32; // XYZ2 data low word offset inside the packet

    a.li32(SP, 0x01F0_0000);

    // (5) Print the banner through the EE SIO TX register.
    a.li32(T0, DATA_BASE + 0x800);
    a.li32(T1, 0x1000_F180);
    a.label("print");
    a.lbu(T2, 0, T0);
    a.beq(T2, ZERO, "print_done");
    a.nop();
    a.sb(T2, 0, T1);
    a.j("print");
    a.addiu(T0, T0, 1); // delay slot
    a.label("print_done");

    // (1) Reset the GS and program the privileged registers.
    a.li32(S2, 0x1200_0000);
    a.li32(T0, 0x200);
    a.sd(T0, 0x1000, S2); // CSR = RESET
    a.li64(T0, 0xFF25); // PMODE: EN1, CRTMD=1, MMOD=ALP, ALP=0xFF
    a.sd(T0, 0x0000, S2);
    a.li32(T0, 1); // SMODE2: interlaced, field mode (full-height framebuffer)
    a.sd(T0, 0x0020, S2);
    a.li32(T0, 10 << 9); // DISPFB: fbp 0, fbw 10, PSMCT32
    a.sd(T0, 0x0070, S2);
    a.sd(T0, 0x0090, S2);
    let display: u64 = 636 | (50 << 12) | (3 << 23) | (2559u64 << 32) | (447u64 << 44);
    a.li64(T0, display); // DISPLAY: 640x448
    a.sd(T0, 0x0080, S2);
    a.sd(T0, 0x00A0, S2);
    a.li32(T0, 0x0030_1010); // BGCOLOR
    a.sd(T0, 0x00E0, S2);

    // Kernel objects: semaphore (init 0, max 1), VBLANK-start INTC handler, enable cause 2.
    a.li32(A0, SEMA_STRUCT);
    a.syscall(64); // CreateSema
    a.li32(T0, SEMA_ID);
    a.sw(V0, 0, T0);
    a.li32(A0, 2);
    a.la(A1, "irq_handler");
    a.li32(A2, 0);
    a.li32(A3, 0);
    a.syscall(16); // AddIntcHandler(cause 2, handler, next 0, arg 0)
    a.li32(A0, 2);
    a.syscall(20); // _EnableIntc(2)

    // Frame counter and packet base.
    a.li32(S0, 0);
    a.li32(S1, DATA_BASE);

    a.label("frame");
    // (2) w = triangle wave of the frame counter (0..127), t0 = w * 16.
    a.andi(T0, S0, 0xFF);
    a.sltiu(T1, T0, 128);
    a.bne(T1, ZERO, "wave");
    a.nop();
    a.addiu(T2, ZERO, 255);
    a.subu(T0, T2, T0);
    a.label("wave");
    a.sll(T0, T0, 4);
    // V0 = (31744 + w16, 30208)
    a.addiu(T1, T0, 31744);
    a.lui(T3, 30208);
    a.or(T1, T1, T3);
    a.sw(T1, v(0), S1);
    // V1 = (30208, 34688 - w16)
    a.ori(T5, ZERO, 34688);
    a.subu(T2, T5, T0);
    a.sll(T2, T2, 16);
    a.ori(T2, T2, 30208);
    a.sw(T2, v(1), S1);
    // V2 = (35328, 33728 + w16)
    a.ori(T5, ZERO, 33728);
    a.addu(T2, T5, T0);
    a.sll(T2, T2, 16);
    a.ori(T2, T2, 35328);
    a.sw(T2, v(2), S1);

    // (3) Send the packet with DMA channel 2 (GIF), normal mode.
    a.li32(T6, 0x1000_E000);
    a.li32(T7, 1);
    a.sw(T7, 0, T6); // D_CTRL = DMAE
    a.li32(T9, 0x1000_A000);
    a.li32(T7, DATA_BASE);
    a.sw(T7, 0x10, T9); // MADR
    a.li32(T7, qwc);
    a.sw(T7, 0x20, T9); // QWC
    a.li32(T7, 0x101);
    a.sw(T7, 0x00, T9); // CHCR = STR | DIR
    a.label("dma_wait");
    a.lw(T7, 0, T9);
    a.andi(T7, T7, 0x100);
    a.bne(T7, ZERO, "dma_wait");
    a.nop();

    // (4) Sleep until the VBLANK-start handler signals the semaphore.
    a.li32(T0, SEMA_ID);
    a.lw(A0, 0, T0);
    a.syscall(68); // WaitSema

    a.sw(S0, (FRAME_CTR - DATA_BASE) as i32, S1); // publish frame counter
    a.addiu(S0, S0, 1);
    a.j("frame");
    a.nop();

    // VBLANK-start interrupt handler: iSignalSema(sema_id); return 0.
    a.label("irq_handler");
    a.li32(T0, SEMA_ID);
    a.lw(A0, 0, T0);
    a.syscall(67); // iSignalSema
    a.li32(V0, 0);
    a.jr(RA);
    a.nop();

    a.finish()
}

fn main() {
    let (packet, qwc, verts) = build_packet();
    assert!(packet.len() < 0x800);
    let code = build_program(qwc, verts);
    assert!(code.len() <= 0x1000, "code too large");

    // Segment payload: code, padding up to DATA_BASE, packet, banner at +0x800.
    let mut payload = code;
    payload.resize(0x1000, 0);
    payload.extend_from_slice(&packet);
    payload.resize(0x1000 + 0x800, 0);
    payload.extend_from_slice(b"demo frame\n\0");
    // ee_sema_t { count, max_count, init_count, wait_threads, attr, option }
    payload.resize(0x1000 + 0x900, 0);
    for w in [0u32, 1, 0, 0, 0, 0] {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    payload.resize(0x1000 + 0x960, 0);

    // ELF32 header + one program header, payload at file offset 0x1000.
    let mut elf = vec![0u8; 0x1000];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 1; // ELFCLASS32
    elf[5] = 1; // little endian
    elf[6] = 1; // version
    let put16 = |b: &mut Vec<u8>, o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put16(&mut elf, 0x10, 2); // ET_EXEC
    put16(&mut elf, 0x12, 8); // EM_MIPS
    put32(&mut elf, 0x14, 1);
    put32(&mut elf, 0x18, CODE_BASE); // entry
    put32(&mut elf, 0x1C, 0x34); // phoff
    put32(&mut elf, 0x24, 0x2092_4001); // flags (R5900)
    put16(&mut elf, 0x28, 0x34); // ehsize
    put16(&mut elf, 0x2A, 0x20); // phentsize
    put16(&mut elf, 0x2C, 1); // phnum
    let ph = 0x34;
    put32(&mut elf, ph, 1); // PT_LOAD
    put32(&mut elf, ph + 4, 0x1000); // offset
    put32(&mut elf, ph + 8, CODE_BASE);
    put32(&mut elf, ph + 12, CODE_BASE);
    put32(&mut elf, ph + 16, payload.len() as u32);
    put32(&mut elf, ph + 20, payload.len() as u32);
    put32(&mut elf, ph + 24, 7); // RWX
    put32(&mut elf, ph + 28, 0x1000);
    elf.extend_from_slice(&payload);

    std::fs::create_dir_all("web").expect("create web/");
    std::fs::write("web/demo.elf", &elf).expect("write web/demo.elf");
    println!("wrote web/demo.elf ({} bytes, {} qwords of GIF data)", elf.len(), qwc);

    // Validate with the real loader.
    let mut bus = ps2_core::bus::Bus::new();
    let entry = ps2_core::elf::load(&elf, &mut bus).expect("generated ELF must load");
    assert_eq!(entry, CODE_BASE);
    let first = u32::from_le_bytes(bus.ram[0x10_0000..0x10_0004].try_into().unwrap());
    assert_eq!(first, u32::from_le_bytes(payload[0..4].try_into().unwrap()));
    assert_eq!(&bus.ram[0x10_1800..0x10_180B], b"demo frame\n");
    println!("elf::load OK: entry 0x{entry:08x}, first insn 0x{first:08x}");

    if std::env::args().any(|a| a == "--run") {
        let mut sys = ps2_core::system::System::new();
        sys.load_elf(&elf).expect("load");
        let ctr = |sys: &ps2_core::system::System| u32::from_le_bytes(sys.bus.ram[FRAME_CTR as usize..FRAME_CTR as usize + 4].try_into().unwrap());
        for i in 0..8 {
            sys.run_frame();
            println!("run_frame {i}: guest frame counter = {} idle={} pc={:08x} stat={:x} mask={:x} now={}", ctr(&sys), sys.bus.hle.idle, sys.ee.pc, sys.bus.intc.stat, sys.bus.intc.mask, sys.bus.sched.now());
        }
        println!("frame counter (guest RAM) = {}", u32::from_le_bytes(sys.bus.ram[FRAME_CTR as usize..FRAME_CTR as usize + 4].try_into().unwrap()));
        println!("tty: {:?}", String::from_utf8_lossy(&sys.bus.tty));
        let lit = sys.fb.chunks(4).filter(|p| p[0] != p[2] || p[1] > 40).count();
        println!("framebuffer {}x{}, {} non-background pixels, pc=0x{:08x}, halted={}, px0={:?}, mid={:?}", sys.fb_width, sys.fb_height, lit, sys.ee.pc, sys.ee.halted, &sys.fb[0..4], &sys.fb[sys.fb.len()/2+1280..sys.fb.len()/2+1284]);
    }
}
