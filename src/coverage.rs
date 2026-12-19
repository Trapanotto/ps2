//! Static coverage helpers for `examples/elfscan.rs`: expose how the decoders of this crate
//! classify an instruction word without running a whole machine. Nothing here is used by the
//! emulator itself.

use crate::gs::Gs;
use crate::vu::{Ctx, Vu};

/// How the EE block interpreter and the JIT treat one instruction word.
pub struct EeInfo {
    /// Block-interpreter handler name (`h_generic` = falls back to the interpreter).
    pub handler: String,
    /// 0 plain, 1 branch, 2 block terminator.
    pub kind: u8,
    /// Generic instruction that ends the block after it (`F_EXIT`).
    pub exits_block: bool,
    /// JIT translation: inline / helper:fpu / helper:mmi / helper:generic-call.
    pub jit: &'static str,
    /// A block containing this instruction can be translated by the JIT at all.
    pub jit_translatable: bool,
}

pub fn ee_info(op: u32, pc: u32) -> EeInfo {
    let (ins, kind, _pure) = crate::ee::block::coverage_decode(op, pc);
    EeInfo {
        handler: format!("{:?}", ins.h),
        kind,
        exits_block: ins.flags & crate::ee::block::F_EXIT != 0,
        jit: crate::ee::jit::emit::coverage_kind(&ins),
        jit_translatable: crate::ee::jit::emit::coverage_translatable(&ins),
    }
}

fn rnd(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 16) as u32
}

fn fresh(seed: u64) -> Vu {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = Vu::new(1);
    for r in 1..32 {
        for k in 0..4 {
            // Ordinary-looking floats (small exponents) so arithmetic changes state.
            v.vf[r][k] = 0x3F00_0000 | (rnd(&mut s) & 0x00FF_FFFF) | (rnd(&mut s) & 0x8000_0000);
        }
    }
    for r in 1..16 {
        v.vi[r] = (rnd(&mut s) & 0x7F) as u16 + 1;
    }
    // Branch conditions: equal operands on odd seeds, negative / zero VI on others.
    if seed % 2 == 1 {
        v.vi[3] = v.vi[4];
    }
    if seed % 2 == 0 {
        v.vi[4] |= 0x8000;
    }
    if seed % 5 == 0 {
        v.vi[4] = 0;
    }
    v.acc = [0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000];
    v.q = 0x3F80_0000 | (rnd(&mut s) & 0xFFFF);
    v.p = 0x3F80_0000 | (rnd(&mut s) & 0xFFFF);
    v.i = 0x4000_0000 | (rnd(&mut s) & 0xFFFF);
    v.mac = rnd(&mut s) & 0xFFFF;
    v.status = rnd(&mut s) & 0xFFF;
    v.clip = rnd(&mut s) & 0xFF_FFFF;
    for b in v.data.iter_mut().take(0x1000) {
        *b = rnd(&mut s) as u8;
    }
    v
}

fn snap(v: &Vu) -> Vec<u64> {
    let mut o = Vec::new();
    for r in 0..32 {
        for k in 0..4 {
            o.push(v.vf[r][k] as u64);
        }
    }
    o.extend(v.vi.iter().map(|&x| x as u64));
    o.extend(v.acc.iter().map(|&x| x as u64));
    o.extend([v.q, v.p, v.i, v.r, v.mac, v.status, v.clip].map(|x| x as u64));
    o.push(v.next_pc as u64);
    o.push(v.q_pending.is_some() as u64);
    o.push(v.p_pending.is_some() as u64);
    o.push(v.data.iter().fold(0u64, |a, &b| a.wrapping_mul(131).wrapping_add(b as u64)));
    o
}

/// True if the VU interpreter's upper-instruction evaluation yields any effect (register
/// write, MAC or CLIP update) for `op` on some random state.
pub fn vu_upper_effect(op: u32) -> bool {
    (1..6).any(|s| {
        let v = fresh(s);
        let o = v.exec_upper(op);
        o.write.is_some() || o.mac.is_some() || o.clip.is_some()
    })
}

/// True if the VU interpreter changes any tracked state for lower instruction `op`.
pub fn vu_lower_effect(op: u32) -> bool {
    (1..8).any(|s| {
        let mut v = fresh(s);
        let mut o = Vu::new(1);
        let mut gs = Gs::new();
        let before = snap(&v);
        let w = {
            let mut ctx = Ctx { other: &mut o, gs: &mut gs, macro_mode: false, kicked: false };
            v.exec_lower(&mut ctx, op)
        };
        w.is_some() || snap(&v) != before || ctx_kicked(&gs)
    })
}

fn ctx_kicked(gs: &Gs) -> bool {
    gs.stats[crate::gs::STAT_XGKICKS] != 0
}

/// The VU1 JIT translates the upper instruction as a no-op (undefined / NOP encodings).
pub fn vu_jit_upper_nop(op: u32) -> bool {
    crate::vu::jit::emit::coverage_upper_nop(op)
}
