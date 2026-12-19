use super::*;
use crate::bus::Bus;
use crate::ee::Ee;

// ---- encoding helpers ----------------------------------------------------------------------

const X: u32 = 8;
const Y: u32 = 4;
const Z: u32 = 2;
const W: u32 = 1;
const XYZW: u32 = 0xF;
const NOP_U: u32 = 0x2FF;
const NOP_L: u32 = 0x8000_033C;
const EBIT: u32 = 1 << 30;
const IBIT: u32 = 1 << 31;

fn f(x: f32) -> u32 {
    x.to_bits()
}
/// Upper (or COP2 macro) standard instruction.
fn up(op6: u32, dest: u32, ft: u32, fs: u32, fd: u32) -> u32 {
    dest << 21 | ft << 16 | fs << 11 | fd << 6 | op6
}
/// Upper second-table instruction.
fn us(idx: u32, dest: u32, ft: u32, fs: u32) -> u32 {
    dest << 21 | ft << 16 | fs << 11 | (idx >> 2) << 6 | 0x3C | (idx & 3)
}
/// Lower second-table instruction.
fn ls(idx: u32, dest: u32, ft: u32, fs: u32) -> u32 {
    0x8000_0000 | us(idx, dest, ft, fs)
}
fn l(opc: u32, rest: u32) -> u32 {
    opc << 25 | rest
}
fn iaddiu(it: u32, is: u32, imm: u32) -> u32 {
    l(0x08, ((imm >> 11) & 0xF) << 21 | it << 16 | is << 11 | (imm & 0x7FF))
}
fn isubiu(it: u32, is: u32, imm: u32) -> u32 {
    l(0x09, ((imm >> 11) & 0xF) << 21 | it << 16 | is << 11 | (imm & 0x7FF))
}
fn ibr(opc: u32, it: u32, is: u32, off: i32) -> u32 {
    l(opc, it << 16 | is << 11 | (off as u32 & 0x7FF))
}
fn ialu(funct: u32, id: u32, is: u32, it: u32) -> u32 {
    0x8000_0000 | it << 16 | is << 11 | id << 6 | funct
}
fn lq(dest: u32, ft: u32, is: u32, imm: u32) -> u32 {
    l(0x00, dest << 21 | ft << 16 | is << 11 | (imm & 0x7FF))
}
fn sq(dest: u32, fs: u32, it: u32, imm: u32) -> u32 {
    l(0x01, dest << 21 | it << 16 | fs << 11 | (imm & 0x7FF))
}
/// DIV/SQRT/RSQRT style: dest field = ftf << 2 | fsf.
fn fdiv(idx: u32, fs: u32, fsf: u32, ft: u32, ftf: u32) -> u32 {
    ls(idx, ftf << 2 | fsf, ft, fs)
}
/// COP2 macro instruction from an upper/lower-layout word.
fn vop(word: u32) -> u32 {
    0x4A00_0000 | (word & 0x01FF_FFFF)
}
fn qmtc2(rt: u32, vf: u32) -> u32 {
    0x48A0_0000 | rt << 16 | vf << 11
}
fn qmfc2(rt: u32, vf: u32) -> u32 {
    0x4820_0000 | rt << 16 | vf << 11
}
fn cfc2(rt: u32, r: u32) -> u32 {
    0x4840_0000 | rt << 16 | r << 11
}
fn ctc2(rt: u32, r: u32) -> u32 {
    0x48C0_0000 | rt << 16 | r << 11
}

fn v4(a: [f32; 4]) -> [u32; 4] {
    a.map(f)
}
fn q128(v: [u32; 4]) -> u128 {
    v[0] as u128 | (v[1] as u128) << 32 | (v[2] as u128) << 64 | (v[3] as u128) << 96
}
fn vf(vu: &Vu, r: usize) -> [f32; 4] {
    vu.vf[r].map(f32::from_bits)
}

/// Write a program of (upper, lower) pairs at instruction index `at`.
fn load(vu: &mut Vu, at: usize, prog: &[(u32, u32)]) {
    for (k, &(u, lo)) in prog.iter().enumerate() {
        let a = (at + k) * 8;
        vu.code[a..a + 4].copy_from_slice(&lo.to_le_bytes());
        vu.code[a + 4..a + 8].copy_from_slice(&u.to_le_bytes());
    }
    vu.note_code_write();
}
fn set_qw(vu: &mut Vu, qaddr: usize, v: [u32; 4]) {
    let a = (qaddr * 16) & (vu.data.len() - 1);
    for i in 0..4 {
        vu.data[a + i * 4..a + i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
}
fn get_qw(vu: &Vu, qaddr: usize) -> [u32; 4] {
    let a = qaddr * 16;
    std::array::from_fn(|i| u32::from_le_bytes(vu.data[a + i * 4..a + i * 4 + 4].try_into().unwrap()))
}

fn run1(bus: &mut Bus, prog: &[(u32, u32)]) {
    load(&mut bus.vu1, 0, prog);
    run(bus, 1, Some(0));
    assert!(!is_running(bus, 1));
}

// ---- macro mode ----------------------------------------------------------------------------

#[test]
fn macro_arith_and_flags() {
    let mut ee = Ee::new();
    let mut bus = Bus::new();
    ee.gpr[1] = q128(v4([1.0, 2.0, 3.0, 4.0]));
    ee.gpr[2] = q128(v4([10.0, 20.0, 30.0, -40.0]));
    cop2(&mut ee, &mut bus, qmtc2(1, 1));
    cop2(&mut ee, &mut bus, qmtc2(2, 2));

    // VADD.xyzw vf3, vf1, vf2
    cop2(&mut ee, &mut bus, vop(up(0x28, XYZW, 2, 1, 3)));
    cop2(&mut ee, &mut bus, qmfc2(3, 3));
    assert_eq!(ee.gpr[3], q128(v4([11.0, 22.0, 33.0, -36.0])));
    cop2(&mut ee, &mut bus, cfc2(4, 17));
    assert_eq!(ee.gpr[4] as u32, 0x0010); // S on w
    cop2(&mut ee, &mut bus, cfc2(4, 16));
    assert_eq!(ee.gpr[4] as u32, 0x0082); // S + SS

    // VSUB.xyzw vf4, vf1, vf1 -> zero
    cop2(&mut ee, &mut bus, vop(up(0x2C, XYZW, 1, 1, 4)));
    assert_eq!(bus.vu0.vf[4], [0; 4]);
    assert_eq!(bus.vu0.mac, 0x000F);
    assert_eq!(bus.vu0.status, 0x0C1); // Z + ZS + SS (sticky)

    // Overflow: VMUL.x vf6, vf5, vf5 with huge values.
    bus.vu0.vf[5] = v4([3e38, 3e38, 3e38, 3e38]);
    cop2(&mut ee, &mut bus, vop(up(0x2A, X, 5, 5, 6)));
    assert_eq!(bus.vu0.vf[6][0], 0x7F7F_FFFF);
    assert_eq!(bus.vu0.mac, 0x8000);
    assert_eq!(bus.vu0.status & 0x208, 0x208);

    // Underflow: 1e-30 * 1e-30.
    bus.vu0.vf[5] = v4([-1e-30, 0.0, 0.0, 0.0]);
    bus.vu0.vf[7] = v4([1e-30, 0.0, 0.0, 0.0]);
    cop2(&mut ee, &mut bus, vop(up(0x2A, X, 7, 5, 6)));
    assert_eq!(bus.vu0.vf[6][0], 0x8000_0000);
    assert_eq!(bus.vu0.mac, 0x0888); // U, S, Z on x
    assert_eq!(bus.vu0.status & 0x107, 0x107);

    // VADDy.xz vf7, vf1, vf2 (broadcast)
    bus.vu0.vf[7] = [0; 4];
    cop2(&mut ee, &mut bus, vop(up(0x01, X | Z, 2, 1, 7)));
    assert_eq!(vf(&bus.vu0, 7), [21.0, 0.0, 23.0, 0.0]);

    // CTC2 Q = 2.0, VMULq.xyzw vf8, vf1, Q
    ee.gpr[5] = f(2.0) as u128;
    cop2(&mut ee, &mut bus, ctc2(5, 22));
    cop2(&mut ee, &mut bus, vop(up(0x1C, XYZW, 0, 1, 8)));
    assert_eq!(vf(&bus.vu0, 8), [2.0, 4.0, 6.0, 8.0]);

    // VMULA.xyzw ACC, vf1, vf1 ; VMADD.xyzw vf9, vf1, vf2
    cop2(&mut ee, &mut bus, vop(us(0x2A, XYZW, 1, 1)));
    cop2(&mut ee, &mut bus, vop(up(0x29, XYZW, 2, 1, 9)));
    assert_eq!(vf(&bus.vu0, 9), [11.0, 44.0, 99.0, -144.0]);

    // VOPMULA.xyz ACC, vf1, vf2 ; VOPMSUB.xyz vf10, vf2, vf1  (cross product)
    cop2(&mut ee, &mut bus, vop(us(0x2E, X | Y | Z, 2, 1)));
    cop2(&mut ee, &mut bus, vop(up(0x2E, X | Y | Z, 1, 2, 10)));
    // vf1 x vf2 = (2*30-3*20, 3*10-1*30, 1*20-2*10) = (0, 0, 0)
    assert_eq!(vf(&bus.vu0, 10)[..3], [0.0, 0.0, 0.0]);

    // VMAX / VMINIi
    cop2(&mut ee, &mut bus, vop(up(0x2B, XYZW, 2, 1, 11)));
    assert_eq!(vf(&bus.vu0, 11), [10.0, 20.0, 30.0, 4.0]);
    ee.gpr[5] = f(2.5) as u128;
    cop2(&mut ee, &mut bus, ctc2(5, 21));
    cop2(&mut ee, &mut bus, vop(up(0x1F, XYZW, 0, 1, 12)));
    assert_eq!(vf(&bus.vu0, 12), [1.0, 2.0, 2.5, 2.5]);

    // VDIV Q, vf2.x, vf1.y -> 5 ; VSQRT Q, vf8.y (4) -> 2 ; VRSQRT Q, vf1.x, vf8.y -> 0.5
    cop2(&mut ee, &mut bus, vop(fdiv(0x38, 2, 0, 1, 1)));
    assert_eq!(f32::from_bits(bus.vu0.q), 5.0);
    cop2(&mut ee, &mut bus, vop(fdiv(0x39, 0, 0, 8, 1)));
    assert_eq!(f32::from_bits(bus.vu0.q), 2.0);
    cop2(&mut ee, &mut bus, vop(fdiv(0x3A, 1, 0, 8, 1)));
    assert_eq!(f32::from_bits(bus.vu0.q), 0.5);
    // Divide by zero -> D flag, +max.
    cop2(&mut ee, &mut bus, vop(fdiv(0x38, 1, 0, 0, 0)));
    assert_eq!(bus.vu0.q, 0x7F7F_FFFF);
    assert_eq!(bus.vu0.status & 0x820, 0x820);
    cop2(&mut ee, &mut bus, cfc2(4, 22));
    assert_eq!(ee.gpr[4] as u32, 0x7F7F_FFFF);

    // VIADDI / VIADD / VMTIR / VMFIR
    cop2(&mut ee, &mut bus, vop(ialu(0x32, 0, 0, 1) | (5 << 6))); // VIADDI vi1, vi0, 5
    cop2(&mut ee, &mut bus, vop(ialu(0x32, 0, 1, 2) | (0x1F << 6))); // VIADDI vi2, vi1, -1
    cop2(&mut ee, &mut bus, vop(ialu(0x30, 3, 1, 2))); // VIADD vi3, vi1, vi2
    assert_eq!(bus.vu0.vi[1..4], [5, 4, 9]);
    cop2(&mut ee, &mut bus, vop(ls(0x3D, XYZW, 13, 3))); // VMFIR vf13, vi3
    assert_eq!(bus.vu0.vf[13], [9; 4]);
    bus.vu0.vf[13][2] = 0xABCD_1234;
    cop2(&mut ee, &mut bus, vop(ls(0x3C, Z, 4, 13))); // VMTIR vi4, vf13.z
    assert_eq!(bus.vu0.vi[4], 0x1234);
    // VMR32.xyzw vf14, vf1
    cop2(&mut ee, &mut bus, vop(ls(0x31, XYZW, 14, 1)));
    assert_eq!(vf(&bus.vu0, 14), [2.0, 3.0, 4.0, 1.0]);
}

#[test]
fn macro_moves_and_control_round_trip() {
    let mut ee = Ee::new();
    let mut bus = Bus::new();
    let val = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128;
    ee.gpr[8] = val;
    cop2(&mut ee, &mut bus, qmtc2(8, 20));
    cop2(&mut ee, &mut bus, qmfc2(9, 20));
    assert_eq!(ee.gpr[9], val);
    // VF00 is constant.
    cop2(&mut ee, &mut bus, qmtc2(8, 0));
    cop2(&mut ee, &mut bus, qmfc2(9, 0));
    assert_eq!(ee.gpr[9], q128(VF0));

    ee.gpr[10] = 0x1_2345;
    cop2(&mut ee, &mut bus, ctc2(10, 5));
    ee.gpr[11] = u128::MAX;
    cop2(&mut ee, &mut bus, cfc2(11, 5));
    assert_eq!(ee.gpr[11], (u128::MAX << 64) | 0x2345);
    cop2(&mut ee, &mut bus, ctc2(10, 0));
    assert_eq!(bus.vu0.vi[0], 0);

    // Status: only sticky bits writable.
    ee.gpr[10] = 0xFFF;
    cop2(&mut ee, &mut bus, ctc2(10, 16));
    cop2(&mut ee, &mut bus, cfc2(11, 16));
    assert_eq!(ee.gpr[11] as u64, 0xFC0);
    // R keeps a 1.0 exponent.
    ee.gpr[10] = 0x1234_5678;
    cop2(&mut ee, &mut bus, ctc2(10, 20));
    cop2(&mut ee, &mut bus, cfc2(11, 20));
    assert_eq!(ee.gpr[11] as u64, 0x3FB4_5678);
    // I: sign extension of CFC2.
    ee.gpr[10] = 0x8000_0000;
    cop2(&mut ee, &mut bus, ctc2(10, 21));
    cop2(&mut ee, &mut bus, cfc2(11, 21));
    assert_eq!(ee.gpr[11] as u64, 0xFFFF_FFFF_8000_0000);
    // Clip 24 bits.
    ee.gpr[10] = 0xFFFF_FFFF;
    cop2(&mut ee, &mut bus, ctc2(10, 18));
    cop2(&mut ee, &mut bus, cfc2(11, 18));
    assert_eq!(ee.gpr[11] as u64, 0xFF_FFFF);
    // VRINIT / VRGET / VRNEXT
    ee.gpr[10] = 0;
    bus.vu0.vf[1] = [0x0040_0001, 0, 0, 0];
    cop2(&mut ee, &mut bus, vop(ls(0x42, 0, 0, 1))); // VRINIT R, vf1.x
    assert_eq!(bus.vu0.r, 0x3FC0_0001);
    cop2(&mut ee, &mut bus, vop(ls(0x41, X, 2, 0))); // VRGET.x vf2
    assert_eq!(bus.vu0.vf[2][0], 0x3FC0_0001);
    cop2(&mut ee, &mut bus, vop(ls(0x40, X, 2, 0))); // VRNEXT.x vf2
    // shift left: 0x800002, bit4 = 0, bit22 = 1 -> xor 1 => 0x000003 (23 bits)
    assert_eq!(bus.vu0.vf[2][0], 0x3F80_0003);

    // VPU_STAT and BC2F (VU1 idle -> BC2F taken).
    cop2(&mut ee, &mut bus, cfc2(11, 29));
    assert_eq!(ee.gpr[11] as u64, 0);
    ee.set_pc(0x1000);
    ee.pc = 0x1004;
    ee.next_pc = 0x1008;
    cop2(&mut ee, &mut bus, 0x4900_0004); // BC2F +4
    assert_eq!(ee.next_pc, 0x1004 + 16);
}

#[test]
fn lqc2_sqc2() {
    let mut ee = Ee::new();
    let mut bus = Bus::new();
    let val = 0xDEAD_BEEF_0000_1111_2222_3333_4444_5555u128;
    bus.write128(0x1000, val);
    ee.gpr[4] = 0x1010;
    // LQC2 vf7, -16(r4)
    crate::vu::lqc2(&mut ee, &mut bus, 0x36u32 << 26 | 4 << 21 | 7 << 16 | 0xFFF0);
    assert_eq!(q128(bus.vu0.vf[7]), val);
    // SQC2 vf7, 0x20(r4)
    crate::vu::sqc2(&mut ee, &mut bus, 0x3Eu32 << 26 | 4 << 21 | 7 << 16 | 0x20);
    assert_eq!(bus.read128(0x1030), val);
    // SQC2 vf0 -> (0,0,0,1)
    crate::vu::sqc2(&mut ee, &mut bus, 0x3Eu32 << 26 | 4 << 21 | 0x30);
    assert_eq!(bus.read128(0x1040), q128(VF0));
}

// ---- micro mode ----------------------------------------------------------------------------

#[test]
fn micro_vector_add_mul_broadcast() {
    let mut bus = Bus::new();
    set_qw(&mut bus.vu1, 0, v4([1.0, 2.0, 3.0, 4.0]));
    set_qw(&mut bus.vu1, 1, v4([2.0, 0.0, 0.0, 0.0]));
    run1(
        &mut bus,
        &[
            (NOP_U, lq(XYZW, 1, 0, 0)),
            (NOP_U, lq(XYZW, 2, 0, 1)),
            (up(0x18, XYZW, 2, 1, 3), NOP_L),         // MULx vf3, vf1, vf2.x
            (up(0x03, X | Y | Z, 1, 1, 4), NOP_L),    // ADDw.xyz vf4, vf1, vf1.w
            (IBIT | up(0x1E, XYZW, 0, 1, 5), f(0.5)), // MULi vf5, vf1, I  [LOI 0.5]
            (EBIT | NOP_U, sq(XYZW, 3, 0, 2)),
            (NOP_U, NOP_L),
        ],
    );
    let vu = &bus.vu1;
    assert_eq!(vf(vu, 3), [2.0, 4.0, 6.0, 8.0]);
    assert_eq!(vf(vu, 4), [5.0, 6.0, 7.0, 0.0]);
    assert_eq!(vf(vu, 5), [0.5, 1.0, 1.5, 2.0]);
    assert_eq!(f32::from_bits(vu.i), 0.5);
    assert_eq!(get_qw(vu, 2), v4([2.0, 4.0, 6.0, 8.0]));
    assert_eq!(vu.tpc, 7);
    assert!(vu.cycles >= 7);
}

#[test]
fn micro_mac_flag_pipeline() {
    let mut bus = Bus::new();
    bus.vu1.vf[1] = v4([1.0, 2.0, 3.0, 4.0]);
    run1(
        &mut bus,
        &[
            (NOP_U, iaddiu(15, 0, 0x7FFF)),
            (up(0x2C, XYZW, 1, 1, 3), NOP_L),           // SUB vf3 = 0 -> Z = 0xF
            (NOP_U, l(0x1A, 1 << 16 | 15 << 11)),        // FMAND vi1, vi15 (+1)
            (NOP_U, l(0x1A, 2 << 16 | 15 << 11)),        // +2
            (NOP_U, l(0x1A, 3 << 16 | 15 << 11)),        // +3
            (NOP_U, l(0x1A, 4 << 16 | 15 << 11)),        // +4
            (NOP_U, l(0x16, 5 << 16 | 0x041)),           // FSAND vi5, 0x41
            (EBIT | NOP_U, NOP_L),
            (NOP_U, NOP_L),
        ],
    );
    let vi = bus.vu1.vi;
    assert_eq!(vi[1..5], [0, 0, 0, 0xF]);
    assert_eq!(vi[5], 0x41);
    assert_eq!(bus.vu1.mac, 0xF);
}

#[test]
fn micro_div_q_latency_and_waitq() {
    let mut bus = Bus::new();
    bus.vu1.vf[1] = v4([6.0, 3.0, 0.0, 0.0]);
    run1(
        &mut bus,
        &[
            (NOP_U, fdiv(0x38, 1, 0, 1, 1)), // DIV Q, vf1.x, vf1.y
            (NOP_U, NOP_L),
            (NOP_U, NOP_L),
            (NOP_U, NOP_L),
            (NOP_U, NOP_L),
            (NOP_U, NOP_L),
            (up(0x20, X, 0, 0, 5), NOP_L), // ADDq.x vf5, vf0, Q (6 cycles later: old Q)
            (up(0x20, X, 0, 0, 6), NOP_L), // 7 cycles later: new Q
            (NOP_U, fdiv(0x38, 1, 1, 1, 0)), // DIV Q, vf1.y, vf1.x = 0.5
            (NOP_U, ls(0x3B, 0, 0, 0)),      // WAITQ
            (up(0x20, X, 0, 0, 7), NOP_L),
            (EBIT | NOP_U, NOP_L),
            (NOP_U, NOP_L),
        ],
    );
    let vu = &bus.vu1;
    assert_eq!(vf(vu, 5)[0], 0.0);
    assert_eq!(vf(vu, 6)[0], 2.0);
    assert_eq!(vf(vu, 7)[0], 0.5);
    // 13 instructions + WAITQ stall (DIV at cycle 8, Q at 15, WAITQ issued at 9 -> +6).
    assert_eq!(vu.cycles, 13 + 6);
}

#[test]
fn micro_branch_after_flag_read_sees_new_vi() {
    // A VI written by a flag-reading instruction (here FSOR) is not subject to the branch VI
    // delay: the IBNE right after it sees the new value (BIOS Browser VU1 backface culling:
    // FMAND + IBNE).
    let mut bus = Bus::new();
    run1(
        &mut bus,
        &[
            (NOP_U, l(0x17, 1 << 16 | 1)),     // 0: FSOR vi1, 1 -> vi1 = 1
            (NOP_U, ibr(0x29, 0, 1, 3)),       // 1: IBNE vi1, vi0 -> taken -> 5
            (NOP_U, iaddiu(2, 0, 2)),          // 2: delay slot
            (EBIT | NOP_U, iaddiu(3, 0, 3)),   // 3: fall-through
            (NOP_U, NOP_L),                    // 4
            (EBIT | NOP_U, iaddiu(4, 0, 4)),   // 5: branch target
            (NOP_U, NOP_L),                    // 6
        ],
    );
    let vi = bus.vu1.vi;
    assert_eq!(vi[1..5], [1, 2, 0, 4]);
}

#[test]
fn micro_integer_ops_branches_and_vi_hazard() {
    let mut bus = Bus::new();
    run1(
        &mut bus,
        &[
            (NOP_U, iaddiu(1, 0, 1)),          // 0
            (NOP_U, isubiu(1, 1, 1)),          // 1: vi1 = 0
            (NOP_U, ibr(0x28, 1, 0, 3)),       // 2: IBEQ vi1, vi0 -> reads old vi1 (1): not taken
            (NOP_U, iaddiu(2, 0, 7)),          // 3: delay slot
            (NOP_U, iaddiu(3, 0, 1)),          // 4: fall-through
            (NOP_U, ibr(0x20, 0, 0, 1)),       // 5: B -> 7
            (NOP_U, iaddiu(4, 0, 9)),          // 6: delay slot
            (NOP_U, ibr(0x28, 1, 0, 1)),       // 7: IBEQ vi1, vi0 -> taken -> 9
            (NOP_U, iaddiu(5, 0, 5)),          // 8: delay slot
            (EBIT | NOP_U, iaddiu(6, 0, 6)),   // 9
            (NOP_U, iaddiu(7, 0, 7)),          // 10: E delay slot
            (NOP_U, iaddiu(8, 0, 8)),          // 11: never executed
        ],
    );
    let vi = bus.vu1.vi;
    assert_eq!(vi[1..9], [0, 7, 1, 9, 5, 6, 7, 0]);
    assert_eq!(bus.vu1.tpc, 11);

    // Integer ALU + BAL / JR.
    let mut bus = Bus::new();
    run1(
        &mut bus,
        &[
            (NOP_U, l(0x21, 15 << 16 | 2)),   // 0: BAL vi15, +2 -> 3, link 2
            (NOP_U, iaddiu(1, 0, 12)),        // 1: delay
            (EBIT | NOP_U, iaddiu(3, 0, 3)),  // 2: return point
            (NOP_U, iaddiu(2, 0, 10)),        // 3
            (NOP_U, ialu(0x30, 9, 1, 2)),     // 4: IADD vi9 = 22
            (NOP_U, ialu(0x31, 10, 1, 2)),    // 5: ISUB vi10 = 2
            (NOP_U, ialu(0x34, 11, 1, 2)),    // 6: IAND vi11 = 8
            (NOP_U, ialu(0x35, 12, 1, 2)),    // 7: IOR vi12 = 14
            (NOP_U, ialu(0x32, 0, 1, 13) | (0x1B << 6)), // 8: IADDI vi13, vi1, -5
            (NOP_U, l(0x24, 15 << 11)),       // 9: JR vi15
            (NOP_U, iaddiu(4, 0, 4)),         // 10: delay
        ],
    );
    let vi = bus.vu1.vi;
    assert_eq!(vi[15], 2);
    assert_eq!(vi[1..5], [12, 10, 3, 4]);
    assert_eq!(vi[9..14], [22, 2, 8, 14, 7]);
}

#[test]
fn micro_load_store_increment() {
    let mut bus = Bus::new();
    set_qw(&mut bus.vu1, 0, v4([1.0, 2.0, 3.0, 4.0]));
    set_qw(&mut bus.vu1, 1, v4([10.0, 20.0, 30.0, 40.0]));
    run1(
        &mut bus,
        &[
            (NOP_U, iaddiu(2, 0, 10)),
            (NOP_U, ls(0x34, XYZW, 1, 1)),   // LQI vf1, (vi1++)
            (NOP_U, ls(0x34, XYZW, 2, 1)),   // LQI vf2, (vi1++)
            (up(0x28, XYZW, 2, 1, 3), NOP_L), // ADD vf3 = vf1 + vf2
            (NOP_U, ls(0x35, XYZW, 2, 3)),   // SQI vf3, (vi2++)
            (NOP_U, ls(0x37, X | Y, 2, 1)),  // SQD.xy vf1, (--vi2)
            (NOP_U, ls(0x36, XYZW, 4, 1)),   // LQD vf4, (--vi1)
            (NOP_U, l(0x05, (X | W) << 21 | 2 << 16 | 20)), // ISW.xw vi2, 20(vi0)
            (EBIT | NOP_U, l(0x04, W << 21 | 6 << 16 | 20)), // ILW.w vi6, 20(vi0)
            (NOP_U, NOP_L),
        ],
    );
    let vu = &bus.vu1;
    assert_eq!(vu.vi[1], 1);
    assert_eq!(vu.vi[2], 10);
    assert_eq!(vf(vu, 4), [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(get_qw(vu, 10), v4([1.0, 2.0, 33.0, 44.0]));
    assert_eq!(get_qw(vu, 20), [10, 0, 0, 10]);
    assert_eq!(vu.vi[6], 10);
}

#[test]
fn micro_ftoi_itof() {
    let mut bus = Bus::new();
    bus.vu1.vf[1] = v4([1.5, -2.25, 1e10, -1e10]);
    bus.vu1.vf[4] = [5, (-7i32) as u32, 0, 4096];
    run1(
        &mut bus,
        &[
            (us(0x15, XYZW, 2, 1), NOP_L), // FTOI4 vf2, vf1
            (us(0x14, XYZW, 3, 1), NOP_L), // FTOI0 vf3, vf1
            (us(0x10, X | Y | Z, 5, 4), NOP_L), // ITOF0.xyz vf5, vf4
            (EBIT | us(0x12, W, 5, 4), NOP_L),  // ITOF12.w vf5, vf4
            (NOP_U, NOP_L),
        ],
    );
    let vu = &bus.vu1;
    assert_eq!(vu.vf[2], [24, (-36i32) as u32, 0x7FFF_FFFF, 0x8000_0000]);
    assert_eq!(vu.vf[3], [1, (-2i32) as u32, 0x7FFF_FFFF, 0x8000_0000]);
    assert_eq!(vf(vu, 5), [5.0, -7.0, 0.0, 1.0]);
}

#[test]
fn micro_clip_and_fcand() {
    let mut bus = Bus::new();
    bus.vu1.vf[1] = v4([2.0, -3.0, 0.5, 0.0]);
    bus.vu1.vf[2] = v4([0.0, 0.0, 0.0, -1.0]);
    run1(
        &mut bus,
        &[
            (us(0x1F, X | Y | Z, 2, 1), NOP_L), // CLIP vf1, vf2.w
            (NOP_U, l(0x1C, 3 << 16)),           // FCGET vi3 (+1: old)
            (NOP_U, NOP_L),
            (NOP_U, NOP_L),
            (NOP_U, l(0x12, 0x1)),               // FCAND 0x1 (+4)
            (EBIT | NOP_U, l(0x1C, 2 << 16)),    // FCGET vi2
            (NOP_U, NOP_L),
        ],
    );
    let vi = bus.vu1.vi;
    assert_eq!(vi[3], 0);
    assert_eq!(vi[1], 1);
    assert_eq!(vi[2], 0x9);
    assert_eq!(bus.vu1.clip, 0x9);
}

#[test]
fn micro_upper_lower_ordering() {
    let mut bus = Bus::new();
    bus.vu1.vf[1] = v4([1.0; 4]);
    bus.vu1.vf[2] = v4([2.0; 4]);
    bus.vu1.vf[3] = v4([3.0; 4]);
    run1(
        &mut bus,
        &[
            (up(0x28, XYZW, 3, 2, 1), ls(0x30, XYZW, 4, 1)), // ADD vf1 | MOVE vf4, vf1 (old)
            (up(0x28, XYZW, 2, 2, 5), ls(0x30, XYZW, 5, 3)), // ADD vf5 | MOVE vf5 (discarded)
            (EBIT | NOP_U, NOP_L),
            (NOP_U, NOP_L),
        ],
    );
    let vu = &bus.vu1;
    assert_eq!(vf(vu, 1), [5.0; 4]);
    assert_eq!(vf(vu, 4), [1.0; 4]);
    assert_eq!(vf(vu, 5), [4.0; 4]);
}

#[test]
fn vu0_reads_vu1_registers() {
    let mut bus = Bus::new();
    bus.vu1.vf[5] = v4([7.0, 8.0, 9.0, 10.0]);
    load(
        &mut bus.vu0,
        0,
        &[
            (NOP_U, iaddiu(1, 0, 0x405)),
            (NOP_U, lq(XYZW, 1, 1, 0)),
            (EBIT | NOP_U, NOP_L),
            (NOP_U, NOP_L),
        ],
    );
    run(&mut bus, 0, Some(0));
    assert_eq!(vf(&bus.vu0, 1), [7.0, 8.0, 9.0, 10.0]);
}

#[test]
fn vcallms_and_cmsar1() {
    let mut ee = Ee::new();
    let mut bus = Bus::new();
    load(
        &mut bus.vu0,
        4,
        &[(EBIT | up(0x28, XYZW, 2, 1, 3), NOP_L), (NOP_U, NOP_L)],
    );
    ee.gpr[1] = q128(v4([1.0, 2.0, 3.0, 4.0]));
    ee.gpr[2] = q128(v4([0.5; 4]));
    cop2(&mut ee, &mut bus, qmtc2(1, 1));
    cop2(&mut ee, &mut bus, qmtc2(2, 2));
    cop2(&mut ee, &mut bus, vop(4 << 6 | 0x38)); // VCALLMS 4
    cop2(&mut ee, &mut bus, qmfc2(3, 3));
    assert_eq!(ee.gpr[3], q128(v4([1.5, 2.5, 3.5, 4.5])));
    assert!(!is_running(&bus, 0));
    cop2(&mut ee, &mut bus, cfc2(4, 26));
    assert_eq!(ee.gpr[4] as u32, 6);

    load(&mut bus.vu1, 2, &[(EBIT | NOP_U, iaddiu(1, 0, 77)), (NOP_U, NOP_L)]);
    ee.gpr[5] = 2;
    cop2(&mut ee, &mut bus, ctc2(5, 31));
    assert_eq!(bus.vu1.vi[1], 77);
    assert!(!is_running(&bus, 1));
}

#[test]
fn efu_and_p() {
    let mut bus = Bus::new();
    bus.vu1.vf[1] = v4([3.0, 4.0, 0.0, 0.0]);
    run1(
        &mut bus,
        &[
            (NOP_U, ls(0x72, 0, 0, 1)),        // ELENG P, vf1
            (NOP_U, ls(0x7B, 0, 0, 0)),        // WAITP
            (EBIT | NOP_U, ls(0x64, XYZW, 2, 0)), // MFP vf2, P
            (NOP_U, NOP_L),
        ],
    );
    assert_eq!(vf(&bus.vu1, 2), [5.0; 4]);
}

#[test]
fn xgkick_draws_sprite() {
    // A+D packet: frame setup + flat sprite; placed so that it wraps around the 16 KiB end.
    let regs: [(u64, u64); 9] = [
        (0x4C, 10 << 16),                                // FRAME_1
        (0x4E, 1 << 32),                                 // ZBUF_1 (no Z writes)
        (0x18, 0),                                       // XYOFFSET_1
        (0x40, 639 << 16 | 447 << 48),                  // SCISSOR_1
        (0x47, 0),                                       // TEST_1
        (0x00, 6),                                       // PRIM sprite
        (0x01, 0x10 | 0x20 << 8 | 0x30 << 16 | 0x80 << 24), // RGBAQ
        (0x05, (16 << 4) | ((16u64 << 4) << 16)),        // XYZ2
        (0x05, (48 << 4) | ((40u64 << 4) << 16)),        // XYZ2
    ];
    let mut bus = Bus::new();
    let base = 0x3FE;
    let tag_lo = regs.len() as u64 | 1 << 15 | 1 << 60;
    let qw = |lo: u64, hi: u64| [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
    set_qw(&mut bus.vu1, base, qw(tag_lo, 0xE));
    for (k, &(r, v)) in regs.iter().enumerate() {
        set_qw(&mut bus.vu1, (base + 1 + k) & 0x3FF, qw(v, r));
    }
    run1(
        &mut bus,
        &[
            (NOP_U, iaddiu(1, 0, base as u32)),
            (NOP_U, ls(0x6C, 0, 0, 1)), // XGKICK vi1
            (EBIT | NOP_U, NOP_L),
            (NOP_U, NOP_L),
        ],
    );
    use crate::gs::vram::{read_pixel, PSMCT32};
    let px = |x, y| read_pixel(&bus.gs.vram, PSMCT32, 0, 10, x, y);
    assert_eq!(px(16, 16), 0x8030_2010);
    assert_eq!(px(47, 39), 0x8030_2010);
    assert_eq!(px(48, 39), 0);
    assert_eq!(px(15, 16), 0);
    assert_eq!(bus.vu1.xgkick_addr, 0x3FE0);
}

#[test]
fn instruction_cap_stops_unit() {
    let mut bus = Bus::new();
    // B -1 forever.
    load(&mut bus.vu1, 0, &[(NOP_U, ibr(0x20, 0, 0, -1)), (NOP_U, NOP_L)]);
    run(&mut bus, 1, Some(0));
    assert!(!is_running(&bus, 1));
    assert!(bus.vu1.cycles >= MAX_INSTRUCTIONS);
}
