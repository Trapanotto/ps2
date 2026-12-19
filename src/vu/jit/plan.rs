//! Region planning: which instruction pairs form which blocks, and how each block ends.
//!
//! A block starts at a pair `s` entered in the *normal* state (`next_pc == pc + 8`, no E bit
//! pending) and is straight-line code up to its terminator. Blocks are only ever entered at
//! their start (a target inside another block gets a block of its own; code is duplicated).
//! Everything the planner cannot express statically is left to the interpreter by ending
//! the block in front of it (see [`Term`]).

use std::collections::HashMap;

/// Code memory mask of VU1 (pair addresses are multiples of 8).
pub const CMASK: u32 = 0x3FFF;
/// Pairs in one block at most (straight-line code wrapping around memory never ends).
pub const MAX_BLOCK: usize = 256;
/// Pairs in one region at most (sum over its blocks).
pub const MAX_REGION: usize = 3072;

pub const IBIT: u32 = 0x8000_0000;
pub const EBIT: u32 = 0x4000_0000;
pub const DBIT: u32 = 0x1000_0000;
pub const TBIT: u32 = 0x0800_0000;

/// Control transfer of a lower instruction (never for I-bit pairs).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Br {
    None,
    /// B / BAL (`link`: VI register written with the return pair index, 0 = none).
    Jump { target: u32, link: usize },
    /// JR / JALR on VI `is`.
    Reg { is: usize, link: usize },
    /// IBEQ / IBNE / IBLTZ / IBGTZ / IBLEZ / IBGEZ (opcode 0x28..0x2F).
    Cond { opc: u32, is: usize, it: usize, target: u32 },
}

#[inline]
pub fn imm11(op: u32) -> u32 {
    (((op & 0x7FF) << 21) as i32 >> 21) as u32
}

/// Branch kind of lower word `lo` executed with `pc_after` (address of the next pair).
pub fn branch(hi: u32, lo: u32, pc_after: u32) -> Br {
    if hi & IBIT != 0 {
        return Br::None;
    }
    let it = ((lo >> 16) & 15) as usize;
    let is = ((lo >> 11) & 15) as usize;
    let target = pc_after.wrapping_add(imm11(lo).wrapping_mul(8)) & CMASK;
    match lo >> 25 {
        0x20 => Br::Jump { target, link: 0 },
        0x21 => Br::Jump { target, link: it },
        0x24 => Br::Reg { is, link: 0 },
        0x25 => Br::Reg { is, link: it },
        opc @ (0x28 | 0x29 | 0x2C..=0x2F) => Br::Cond { opc, is, it, target },
        _ => Br::None,
    }
}

/// How a block ends (after its last pair).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Term {
    /// Continue at `pc` in the normal state, or with the E bit pending (`end_after`).
    Exit { pc: u32, end_after: bool },
    /// The block's last pair followed an E-bit pair: the program ends with `pc`.
    /// `br`: control transfer of that last pair (only its link / next_pc matter).
    End { pc: u32 },
    /// The last two pairs are a branch and its delay slot: continue at the branch
    /// successor (`fall` if not taken).
    Branch { br: Br, fall: u32 },
    /// As `Branch`, but the branch pair had the E bit: the program ends after the delay
    /// slot with pc = the branch successor.
    EndBranch { br: Br, fall: u32 },
    /// The last pair is a branch whose delay slot the interpreter must run (branch / E bit /
    /// D / T bit in the delay slot): leave with pc = delay slot, next_pc = successor.
    AfterBranch { br: Br, delay: u32, fall: u32, end_after: bool },
}

#[derive(Clone, Debug)]
pub struct Block {
    pub pc: u32,
    /// Pair addresses in execution order.
    pub pairs: Vec<u32>,
    pub term: Term,
}

/// A region: blocks reachable from the entry (block 0).
#[derive(Default, Debug)]
pub struct Plan {
    pub blocks: Vec<Block>,
    pub index: HashMap<u32, usize>,
    /// Every code word the translation depends on: (pair address, lower, upper).
    pub words: Vec<(u32, u32, u32)>,
    /// Return points of BAL / JALR (candidates for JR targets).
    pub links: Vec<u32>,
}

/// Code memory reader that records every pair it is asked for.
pub struct Code<'a> {
    pub mem: &'a [u8],
    seen: HashMap<u32, (u32, u32)>,
}

impl<'a> Code<'a> {
    pub fn new(mem: &'a [u8]) -> Self {
        Self { mem, seen: HashMap::new() }
    }
    /// (lower, upper) of the pair at `pc`.
    pub fn pair(&mut self, pc: u32) -> (u32, u32) {
        let a = (pc & CMASK & !7) as usize;
        let lo = u32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap());
        let hi = u32::from_le_bytes(self.mem[a + 4..a + 8].try_into().unwrap());
        self.seen.insert(a as u32, (lo, hi));
        (lo, hi)
    }
}

/// Pairs the interpreter must execute: D / T bits while enabled.
pub fn fallback(hi: u32, de: bool, te: bool) -> bool {
    (hi & DBIT != 0 && de) || (hi & TBIT != 0 && te)
}

/// Plan the block starting at `s` (normal state).
pub fn block(code: &mut Code, s: u32, de: bool, te: bool) -> Block {
    let mut pairs = Vec::new();
    let mut p = s & CMASK;
    let mut end_after = false;
    let term = loop {
        if pairs.len() >= MAX_BLOCK {
            break Term::Exit { pc: p, end_after };
        }
        let (lo, hi) = code.pair(p);
        if fallback(hi, de, te) {
            break Term::Exit { pc: p, end_after };
        }
        let next = (p + 8) & CMASK;
        if end_after {
            pairs.push(p);
            break Term::End { pc: next };
        }
        let br = branch(hi, lo, next);
        if br != Br::None {
            pairs.push(p);
            let (dlo, dhi) = code.pair(next);
            let dnext = (next + 8) & CMASK;
            let ebit = hi & EBIT != 0;
            if fallback(dhi, de, te) || branch(dhi, dlo, dnext) != Br::None || (dhi & EBIT != 0 && !ebit) {
                break Term::AfterBranch { br, delay: next, fall: dnext, end_after: ebit };
            }
            pairs.push(next);
            break if ebit { Term::EndBranch { br, fall: dnext } } else { Term::Branch { br, fall: dnext } };
        }
        pairs.push(p);
        if hi & EBIT != 0 {
            end_after = true;
        }
        p = next;
    };
    Block { pc: s & CMASK, pairs, term }
}

/// Plan a region from `entry`. Returns `None` if no block can start there.
pub fn region(mem: &[u8], entry: u32, de: bool, te: bool) -> Option<Plan> {
    let mut code = Code::new(mem);
    let mut plan = Plan::default();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(entry & CMASK);
    let mut total = 0usize;
    let mut tried = std::collections::HashSet::new();
    while let Some(s) = queue.pop_front() {
        if !tried.insert(s) {
            continue;
        }
        if total >= MAX_REGION {
            break;
        }
        let b = block(&mut code, s, de, te);
        if b.pairs.is_empty() {
            continue;
        }
        total += b.pairs.len();
        let mut succ = |pc: u32| queue.push_back(pc & CMASK);
        match b.term {
            Term::Exit { pc, end_after: false } => succ(pc),
            Term::Exit { .. } | Term::End { .. } | Term::EndBranch { .. } | Term::AfterBranch { .. } => {}
            Term::Branch { br, fall } => match br {
                Br::Jump { target, link } => {
                    succ(target);
                    if link != 0 {
                        succ(fall);
                        plan.links.push(fall);
                    }
                }
                Br::Cond { target, .. } => {
                    succ(target);
                    succ(fall);
                }
                Br::Reg { link, .. } => {
                    if link != 0 {
                        succ(fall);
                        plan.links.push(fall);
                    }
                }
                Br::None => unreachable!(),
            },
        }
        plan.index.insert(b.pc, plan.blocks.len());
        plan.blocks.push(b);
    }
    if plan.blocks.is_empty() {
        return None;
    }
    plan.links.sort_unstable();
    plan.links.dedup();
    let mut words: Vec<(u32, u32, u32)> = code.seen.into_iter().map(|(a, (lo, hi))| (a, lo, hi)).collect();
    words.sort_unstable();
    plan.words = words;
    Some(plan)
}
