//! Micro mode interpreter.
//!
//! Instruction = 64 bits: lower word at +0, upper word at +4. Upper control bits: I (31,
//! the lower word is a float immediate loaded into I before the upper executes), E (30, end
//! the program after the next instruction), M (29, ignored), D (28) / T (27) (debug break /
//! halt: stop and raise the VU interrupt when FBRST.DE / TE of the unit is set).
//!
//! Each instruction pair: commit due pipeline results, stall on pending VF results / busy
//! FDIV / EFU, execute upper (deferred write), execute lower (reads the pre-instruction
//! state), write back upper, then the lower VF result unless it targets the same register as
//! the upper (upper wins), and queue the flag results with a 4 cycle latency.

use super::lower::{efu_latency, lower_reads, special_idx};
use super::upper::{upper_reads, UpperOut, ACC};
use super::{Ctx, FlagEntry, Vu, MAX_INSTRUCTIONS};
use crate::bus::Bus;

/// Cycles until an FMAC / lower VF result and the flags are visible.
pub(crate) const FMAC_LATENCY: u64 = 4;

/// Outcome of a run, for interrupt signalling.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stop {
    #[default]
    End,
    DBit,
    TBit,
    Cap,
}

pub fn run(bus: &mut Bus, n: usize, start: Option<u32>) {
    bus.gs.stats[if n == 0 { crate::gs::STAT_VU0_RUNS } else { crate::gs::STAT_VU1_RUNS }] += 1;
    let fbrst = bus.vu0.fbrst;
    let shift = if n == 0 { 0 } else { 8 };
    let de = fbrst & (4 << shift) != 0;
    let te = fbrst & (8 << shift) != 0;
    let _p = crate::sprof::enter(if n == 0 { crate::sprof::VU0 } else { crate::sprof::VU1_GLUE });
    let (stop, kicked) = if n == 1 && super::jit::active(bus) {
        bus.vu1.start(start);
        super::jit::execute(bus, de, te)
    } else {
        let (vu, other) = if n == 0 { (&mut bus.vu0, &mut bus.vu1) } else { (&mut bus.vu1, &mut bus.vu0) };
        let mut ctx = Ctx { other, gs: &mut bus.gs, macro_mode: false, kicked: false };
        let _q = crate::sprof::enter(if n == 0 { crate::sprof::VU0 } else { crate::sprof::VU1_INTERP });
        vu.start(start);
        let stop = vu.execute(&mut ctx, MAX_INSTRUCTIONS, de, te);
        (stop, ctx.kicked)
    };
    if kicked {
        bus.sync_gs_irq();
    }
    if matches!(stop, Stop::DBit | Stop::TBit) {
        bus.intc.raise(if n == 0 { crate::intc::INT_VU0 } else { crate::intc::INT_VU1 });
    }
}

impl Vu {
    pub(crate) fn start(&mut self, start: Option<u32>) {
        let cmask = (self.code.len() - 1) as u32 & !7;
        if let Some(a) = start {
            self.pc = a & cmask;
        }
        self.pc &= cmask;
        self.next_pc = (self.pc + 8) & cmask;
        self.running = true;
        self.stopped_d = false;
        self.stopped_t = false;
        self.vi_backup_prev = None;
        self.vi_backup_cur = None;
    }

    /// Apply a flag result (MAC + status Z/S/U/O with sticky bits, clip shift).
    pub(crate) fn apply_flags(&mut self, mac: Option<u16>, clip: Option<u32>) {
        if let Some(m) = mac {
            let m = m as u32;
            self.mac = m;
            let zsuo = ((m & 0xF) != 0) as u32
                | (((m & 0xF0) != 0) as u32) << 1
                | (((m & 0xF00) != 0) as u32) << 2
                | (((m & 0xF000) != 0) as u32) << 3;
            self.status = (self.status & !0xF) | zsuo | (zsuo << 6);
        }
        if let Some(c) = clip {
            self.clip = ((self.clip << 6) | c) & 0xFF_FFFF;
        }
    }

    /// Commit every pipeline result due at the current cycle.
    pub(crate) fn commit(&mut self) {
        while let Some(e) = self.flag_pipe.front() {
            if e.ready > self.cycles {
                break;
            }
            let e = self.flag_pipe.pop_front().unwrap();
            self.apply_flags(e.mac, e.clip);
        }
        if let Some((t, v, f)) = self.q_pending {
            if t <= self.cycles {
                self.q_pending = None;
                self.commit_q(v, f);
            }
        }
        if let Some((t, v)) = self.p_pending {
            if t <= self.cycles {
                self.p_pending = None;
                self.p = v;
            }
        }
    }

    /// Complete everything in flight (end of program).
    pub(crate) fn flush(&mut self) {
        while let Some(e) = self.flag_pipe.pop_front() {
            self.apply_flags(e.mac, e.clip);
        }
        if let Some((_, v, f)) = self.q_pending.take() {
            self.commit_q(v, f);
        }
        if let Some((_, v)) = self.p_pending.take() {
            self.p = v;
        }
    }

    /// Write an upper or lower VF/ACC result; `lat` > 0 marks the fields as pending.
    pub(crate) fn writeback(&mut self, w: (usize, u8, [u32; 4]), lat: u64) {
        let (r, d, v) = w;
        if r == 0 {
            return;
        }
        for i in 0..4 {
            if d & (8 >> i) != 0 {
                if r == ACC {
                    self.acc[i] = v[i];
                } else {
                    self.vf[r][i] = v[i];
                    if lat > 0 {
                        self.vf_ready[r][i] = self.cycles + lat;
                    }
                }
            }
        }
    }

    /// Write back an upper result and queue (micro) or apply (macro) its flags.
    pub(crate) fn finish_upper(&mut self, up: UpperOut, macro_mode: bool) {
        if let Some(w) = up.write {
            self.writeback(w, if macro_mode { 0 } else { FMAC_LATENCY });
        }
        if up.mac.is_some() || up.clip.is_some() {
            if macro_mode {
                self.apply_flags(up.mac, up.clip);
            } else {
                self.flag_pipe.push_back(FlagEntry {
                    ready: self.cycles + FMAC_LATENCY,
                    mac: up.mac,
                    clip: up.clip,
                });
            }
        }
    }

    /// Cycle at which the instruction pair (hi, lo) can issue.
    fn issue_cycle(&self, hi: u32, lo: u32) -> u64 {
        let mut need = self.cycles;
        let mut reads = [(0usize, 0u8); 4];
        reads[..2].copy_from_slice(&upper_reads(hi));
        if hi & 0x8000_0000 == 0 {
            reads[2..].copy_from_slice(&lower_reads(lo));
            if let Some(idx) = special_idx(lo) {
                if matches!(idx, 0x38..=0x3B) {
                    if let Some((t, _, _)) = self.q_pending {
                        need = need.max(t);
                    }
                }
                if idx == 0x7B || efu_latency(idx).is_some() {
                    if let Some((t, _)) = self.p_pending {
                        need = need.max(t);
                    }
                }
            }
        }
        for &(r, m) in &reads {
            if r == 0 || m == 0 {
                continue;
            }
            for i in 0..4 {
                if m & (8 >> i) != 0 {
                    need = need.max(self.vf_ready[r][i]);
                }
            }
        }
        need
    }

    /// Execute until the program ends. `de` / `te`: D / T bits enabled.
    pub(crate) fn execute(&mut self, ctx: &mut Ctx, max: u64, de: bool, te: bool) -> Stop {
        let mut end_after = false;
        let mut count = 0u64;
        let mut stop = Stop::Cap;
        while self.running {
            if count >= max {
                break;
            }
            count += 1;
            if let Some(s) = self.step(ctx, de, te, &mut end_after) {
                stop = s;
                break;
            }
        }
        self.finish_run();
        stop
    }

    /// End of a run: the unit stops and every pipeline completes.
    pub(crate) fn finish_run(&mut self) {
        self.running = false;
        self.flush();
        self.tpc = self.pc / 8;
        self.vi_backup_prev = None;
    }

    /// Execute one instruction pair. `end_after`: the previous pair had the E bit (updated
    /// for the next pair). Returns why the unit stopped after this pair, if it did.
    #[inline]
    pub(crate) fn step(&mut self, ctx: &mut Ctx, de: bool, te: bool, end_after: &mut bool) -> Option<Stop> {
        let cmask = (self.code.len() - 1) as u32 & !7;
        self.commit();
        let cur = (self.pc & cmask) as usize;
        let lo = u32::from_le_bytes(self.code[cur..cur + 4].try_into().unwrap());
        let hi = u32::from_le_bytes(self.code[cur + 4..cur + 8].try_into().unwrap());

        let need = self.issue_cycle(hi, lo);
        if need > self.cycles {
            self.cycles = need;
            self.commit();
        }

        self.pc = self.next_pc & cmask;
        self.next_pc = (self.pc + 8) & cmask;

        let ibit = hi & 0x8000_0000 != 0;
        if ibit {
            self.i = lo;
        }
        let up = self.exec_upper(hi);
        let lw = if ibit { None } else { self.exec_lower(ctx, lo) };
        let upper_reg = up.write.map(|w| w.0);
        self.finish_upper(up, false);
        if let Some(w) = lw {
            if upper_reg != Some(w.0) {
                self.writeback(w, FMAC_LATENCY);
            }
        }
        self.vi_backup_prev = self.vi_backup_cur.take();
        self.cycles += 1;

        if *end_after {
            self.running = false;
            return Some(Stop::End);
        }
        if hi & 0x4000_0000 != 0 {
            *end_after = true;
        }
        if hi & 0x1000_0000 != 0 && de {
            self.stopped_d = true;
            self.running = false;
            return Some(Stop::DBit);
        }
        if hi & 0x0800_0000 != 0 && te {
            self.stopped_t = true;
            self.running = false;
            return Some(Stop::TBit);
        }
        None
    }
}
