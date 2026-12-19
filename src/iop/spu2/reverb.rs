//! SPU2 reverb (one unit per core).
//!
//! Same structure as the PS1 SPU reverb: same-side and cross-side IIR reflections, four comb
//! taps and two all-pass filters, operating on a circular work area in sound RAM between ESA
//! and EEA. On the SPU2 the address registers are 20-bit halfword offsets (hi/lo pairs at
//! core +0x2E4..+0x33B, ESA at +0x2E0, EEA hi at +0x33C with the low half 0xFFFF) and the
//! coefficients sit at 0x774 + core * 0x28 (vIIR, vCOMB1..4, vWALL, vAPF1, vAPF2, vLIN, vRIN).
//! The unit runs at half rate (24 kHz): its input is the mean of two wet samples and its
//! output is linearly interpolated back to 48 kHz (an approximation of the hardware's
//! resampling filters). The work-area pointer advances by one halfword per reverb step.

use super::mixer::IrqWatch;

// Address register offsets (core relative), in register order.
const D_APF1: usize = 0x2E4;
const D_APF2: usize = 0x2E8;
const M_LSAME: usize = 0x2EC;
const M_RSAME: usize = 0x2F0;
const M_LCOMB1: usize = 0x2F4;
const M_RCOMB1: usize = 0x2F8;
const M_LCOMB2: usize = 0x2FC;
const M_RCOMB2: usize = 0x300;
const D_LSAME: usize = 0x304;
const D_RSAME: usize = 0x308;
const M_LDIFF: usize = 0x30C;
const M_RDIFF: usize = 0x310;
const M_LCOMB3: usize = 0x314;
const M_RCOMB3: usize = 0x318;
const M_LCOMB4: usize = 0x31C;
const M_RCOMB4: usize = 0x320;
const D_LDIFF: usize = 0x324;
const D_RDIFF: usize = 0x328;
const M_LAPF1: usize = 0x32C;
const M_RAPF1: usize = 0x330;
const M_LAPF2: usize = 0x334;
const M_RAPF2: usize = 0x338;
const ESA: usize = 0x2E0;
const EEA: usize = 0x33C;

#[derive(Clone, Default, Debug)]
pub struct Reverb {
    /// Current work-area position (halfword address).
    pub cur: u32,
    odd: bool,
    in_l: i32,
    in_r: i32,
    prev: (i32, i32),
    out: (i32, i32),
}

#[inline]
fn sat(v: i32) -> i32 {
    v.clamp(-0x8000, 0x7FFF)
}

#[inline]
fn mul(a: i32, b: i32) -> i32 {
    (a * b) >> 15
}

struct Area<'a> {
    sram: &'a mut [u8],
    start: u32,
    size: u32,
    cur: u32,
    irq: &'a mut IrqWatch,
}

impl Area<'_> {
    #[inline]
    fn addr(&self, off: u32) -> u32 {
        let rel = (self.cur - self.start + off) % self.size;
        self.start + rel
    }
    #[inline]
    fn rd(&mut self, off: u32) -> i32 {
        let a = self.addr(off);
        self.irq.touch(a);
        let i = a as usize * 2;
        i16::from_le_bytes([self.sram[i], self.sram[i + 1]]) as i32
    }
    #[inline]
    fn wr(&mut self, off: u32, v: i32) {
        let a = self.addr(off);
        self.irq.touch(a);
        let i = a as usize * 2;
        self.sram[i..i + 2].copy_from_slice(&(sat(v) as i16).to_le_bytes());
    }
}

impl Reverb {
    /// One 48 kHz sample: wet input in, reverb output (before EVOL) out. `regs` is the
    /// whole SPU2 register file.
    pub fn tick(&mut self, regs: &[u16], core: usize, sram: &mut [u8], wet: (i32, i32), irq: &mut IrqWatch) -> (i32, i32) {
        if !self.odd {
            self.odd = true;
            self.in_l = wet.0;
            self.in_r = wet.1;
            // Output sequence: mid(k-1, k), k, mid(k, k+1), k+1, ...
            return self.out;
        }
        self.odd = false;
        let lin_in = (self.in_l + wet.0) >> 1;
        let rin_in = (self.in_r + wet.1) >> 1;
        let base = core * 0x400;
        let r = |rel: usize| regs[(base + rel) >> 1];
        let a = |rel: usize| (((r(rel) as u32) << 16) | r(rel + 2) as u32) & 0xF_FFFF;
        let v = |i: usize| regs[(0x774 + core * 0x28 + i * 2) >> 1] as i16 as i32;
        let start = (((r(ESA) as u32) << 16) | r(ESA + 2) as u32) & 0xF_FFFF;
        let end = (((r(EEA) as u32 & 0xF) << 16) | 0xFFFF) & 0xF_FFFF;
        self.prev = self.out;
        if end <= start {
            self.out = (0, 0);
            return (self.prev.0 >> 1, self.prev.1 >> 1);
        }
        let size = end - start + 1;
        if self.cur < start || self.cur > end {
            self.cur = start;
        }
        let (v_iir, v_comb1, v_comb2, v_comb3, v_comb4, v_wall, v_apf1, v_apf2, v_lin, v_rin) =
            (v(0), v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8), v(9));
        let mut m = Area { sram, start, size, cur: self.cur, irq };
        let lin = mul(lin_in, v_lin);
        let rin = mul(rin_in, v_rin);
        // `off - 1` relative to the pointer = previous sample of that line.
        let back = |x: u32| (x % size + size - 1) % size;
        let (ml_same, mr_same, ml_diff, mr_diff) = (a(M_LSAME), a(M_RSAME), a(M_LDIFF), a(M_RDIFF));
        // Same-side reflection.
        let x = m.rd(a(D_LSAME));
        let p = m.rd(back(ml_same));
        m.wr(ml_same, mul(lin + mul(x, v_wall) - p, v_iir) + p);
        let x = m.rd(a(D_RSAME));
        let p = m.rd(back(mr_same));
        m.wr(mr_same, mul(rin + mul(x, v_wall) - p, v_iir) + p);
        // Cross-side reflection.
        let x = m.rd(a(D_RDIFF));
        let p = m.rd(back(ml_diff));
        m.wr(ml_diff, mul(lin + mul(x, v_wall) - p, v_iir) + p);
        let x = m.rd(a(D_LDIFF));
        let p = m.rd(back(mr_diff));
        m.wr(mr_diff, mul(rin + mul(x, v_wall) - p, v_iir) + p);
        // Early echo (comb taps).
        let mut l = mul(v_comb1, m.rd(a(M_LCOMB1))) + mul(v_comb2, m.rd(a(M_LCOMB2)))
            + mul(v_comb3, m.rd(a(M_LCOMB3))) + mul(v_comb4, m.rd(a(M_LCOMB4)));
        let mut rr = mul(v_comb1, m.rd(a(M_RCOMB1))) + mul(v_comb2, m.rd(a(M_RCOMB2)))
            + mul(v_comb3, m.rd(a(M_RCOMB3))) + mul(v_comb4, m.rd(a(M_RCOMB4)));
        // All-pass filters.
        let (d1, d2) = (a(D_APF1), a(D_APF2));
        for (mo, d, vv, s) in [(a(M_LAPF1), d1, v_apf1, 0), (a(M_RAPF1), d1, v_apf1, 1), (a(M_LAPF2), d2, v_apf2, 0), (a(M_RAPF2), d2, v_apf2, 1)] {
            let x = if s == 0 { &mut l } else { &mut rr };
            let tap = m.rd((mo % size + size - d % size) % size);
            *x = sat(*x - mul(vv, tap));
            m.wr(mo, *x);
            *x = sat(mul(*x, vv) + tap);
        }
        self.cur = start + (self.cur - start + 1) % size;
        self.out = (sat(l), sat(rr));
        ((self.prev.0 + self.out.0) >> 1, (self.prev.1 + self.out.1) >> 1)
    }
}

crate::savestate::snap_struct!(Reverb { cur, odd, in_l, in_r, prev, out });
