//! EE COP2: VU0 macro mode.
//!
//! COP2 (opcode 0x12) rs field: 0x01 QMFC2, 0x02 CFC2, 0x05 QMTC2, 0x06 CTC2, 0x08 BC2x
//! (rt: 0 BC2F, 1 BC2T, 2 BC2FL, 3 BC2TL; condition = VU1 running), 0x10-0x1F macro
//! instruction (bits 24-0 laid out like a VU upper word; 0x38 VCALLMS imm15 = bits 20-6,
//! 0x39 VCALLMSR; 0x30-0x35 and second-table indices >= 0x30 are the lower instructions
//! VIADD/VISUB/VIADDI/VIAND/VIOR, VMOVE ... VRXOR with the lower-word field layout).
//!
//! Control registers (CFC2/CTC2): 0-15 VI, 16 status, 17 MAC, 18 clip, 20 R, 21 I, 22 Q,
//! 23 P, 26 TPC, 27 CMSAR0, 28 FBRST, 29 VPU_STAT, 31 CMSAR1.
//!
//! EE cycle cost: moves / branches / integer / flag ops 1, FMAC arithmetic 4 (result
//! latency), VDIV / VSQRT 7, VRSQRT 13, VCALLMS(R) 8 (VU0 runs to completion separately).

use super::{run, Ctx, Vu};
use crate::bus::Bus;
use crate::ee::Ee;

#[inline]
fn to_u128(v: [u32; 4]) -> u128 {
    v[0] as u128 | (v[1] as u128) << 32 | (v[2] as u128) << 64 | (v[3] as u128) << 96
}

#[inline]
fn from_u128(v: u128) -> [u32; 4] {
    [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32]
}

#[inline]
fn set_gpr_lo(ee: &mut Ee, r: usize, v: u64) {
    if r != 0 {
        ee.gpr[r] = (ee.gpr[r] & !(u64::MAX as u128)) | v as u128;
    }
}

pub(crate) fn cop2(ee: &mut Ee, bus: &mut Bus, op: u32) -> u32 {
    let rt = ((op >> 16) & 31) as usize;
    let rd = ((op >> 11) & 31) as usize;
    match (op >> 21) & 31 {
        0x01 => {
            if rt != 0 {
                ee.gpr[rt] = to_u128(bus.vu0.vf[rd]);
            }
            1
        }
        0x02 => {
            let v = read_ctrl(bus, rd);
            set_gpr_lo(ee, rt, v as i32 as i64 as u64);
            1
        }
        0x05 => {
            if rd != 0 {
                bus.vu0.vf[rd] = from_u128(if rt == 0 { 0 } else { ee.gpr[rt] });
            }
            1
        }
        0x06 => {
            let v = if rt == 0 { 0 } else { ee.gpr[rt] as u32 };
            write_ctrl(bus, rd, v);
            1
        }
        0x08 => {
            let c = bus.vu1.running;
            let off = op as u16 as i16;
            match rt & 3 {
                0 => ee.branch(!c, off, false),
                1 => ee.branch(c, off, false),
                2 => ee.branch(!c, off, true),
                _ => ee.branch(c, off, true),
            }
            1
        }
        0x10..=0x1F => macro_op(bus, op),
        _ => 1,
    }
}

fn macro_op(bus: &mut Bus, op: u32) -> u32 {
    let f = op & 0x3F;
    match f {
        0x38 => {
            if !bus.vu0.running {
                run(bus, 0, Some(((op >> 6) & 0x7FFF) * 8));
            }
            return 8;
        }
        0x39 => {
            if !bus.vu0.running {
                let a = bus.vu0.cmsar as u32 * 8;
                run(bus, 0, Some(a));
            }
            return 8;
        }
        _ => {}
    }
    let idx = ((op >> 4) & 0x7C) | (op & 3);
    let is_lower = matches!(f, 0x30 | 0x31 | 0x32 | 0x34 | 0x35) || (f >= 0x3C && idx >= 0x30);
    let vu: &mut Vu = &mut bus.vu0;
    if is_lower {
        let mut ctx = Ctx { other: &mut bus.vu1, gs: &mut bus.gs, macro_mode: true, kicked: false };
        let lop = 0x8000_0000 | (op & 0x01FF_FFFF);
        if let Some(w) = vu.exec_lower(&mut ctx, lop) {
            vu.writeback(w, 0);
        }
        vu.vi_backup_cur = None;
        match idx {
            0x38 | 0x39 if f >= 0x3C => 7,
            0x3A if f >= 0x3C => 13,
            _ => 1,
        }
    } else {
        let up = vu.exec_upper(op);
        let cost = if up.mac.is_some() { 4 } else { 1 };
        vu.finish_upper(up, true);
        cost
    }
}

fn vpu_stat(bus: &Bus) -> u32 {
    let one = |v: &Vu| v.running as u32 | (v.stopped_d as u32) << 1 | (v.stopped_t as u32) << 2;
    one(&bus.vu0) | one(&bus.vu1) << 8
}

fn read_ctrl(bus: &Bus, r: usize) -> u32 {
    let v = &bus.vu0;
    match r {
        0..=15 => v.vi[r] as u32,
        16 => v.status & 0xFFF,
        17 => v.mac & 0xFFFF,
        18 => v.clip & 0xFF_FFFF,
        20 => v.r,
        21 => v.i,
        22 => v.q,
        23 => v.p,
        26 => v.tpc,
        27 => v.cmsar as u32,
        28 => v.fbrst,
        29 => vpu_stat(bus),
        31 => bus.vu1.cmsar as u32,
        _ => 0,
    }
}

fn write_ctrl(bus: &mut Bus, r: usize, val: u32) {
    let v = &mut bus.vu0;
    match r {
        1..=15 => v.vi[r] = val as u16,
        16 => v.status = (v.status & 0x3F) | (val & 0xFC0),
        18 => v.clip = val & 0xFF_FFFF,
        20 => v.r = (val & 0x7F_FFFF) | 0x3F80_0000,
        21 => v.i = val,
        22 => v.q = val,
        27 => v.cmsar = val as u16,
        28 => {
            if val & 0x002 != 0 {
                bus.vu0.reset();
            }
            if val & 0x200 != 0 {
                bus.vu1.reset();
            }
            bus.vu0.fbrst = val & 0x0C0C;
        }
        31 => {
            bus.vu1.cmsar = val as u16;
            if !bus.vu1.running {
                run(bus, 1, Some((val & 0xFFFF) * 8));
            }
        }
        _ => {}
    }
}

/// LQC2 vt, offset(base).
pub fn lqc2(ee: &mut Ee, bus: &mut Bus, op: u32) -> u32 {
    let base = ((op >> 21) & 31) as usize;
    let ft = ((op >> 16) & 31) as usize;
    let a = (ee.gpr[base] as u32).wrapping_add(op as i16 as i32 as u32) & !15;
    let Some(v) = crate::ee::mem::rd128(bus, a) else { return ee.mem_fault(bus, op) };
    if ft != 0 {
        bus.vu0.vf[ft] = from_u128(v);
    }
    1
}

/// SQC2 vt, offset(base).
pub fn sqc2(ee: &mut Ee, bus: &mut Bus, op: u32) -> u32 {
    let base = ((op >> 21) & 31) as usize;
    let ft = ((op >> 16) & 31) as usize;
    let a = (ee.gpr[base] as u32).wrapping_add(op as i16 as i32 as u32) & !15;
    let v = to_u128(bus.vu0.vf[ft]);
    if crate::ee::mem::wr128(bus, a, v).is_none() {
        return ee.mem_fault(bus, op);
    }
    1
}
