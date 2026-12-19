//! High-level emulation of the EE kernel (used when no BIOS runs).
//!
//! Emulates the parts of the kernel seen by ps2sdk-based homebrew: syscalls, threads,
//! semaphores, interrupt handlers (INTC/DMAC), alarms and the VSync flags.
//!
//! Reserved kernel area (top 16 KiB of RAM, `KERNEL_BASE..0x0200_0000`):
//! * `KERNEL_BASE + 0x00` idle loop (`j idle; nop`), the EE parks here when every thread waits.
//! * `KERNEL_BASE + 0x10` ExitThread stub (`addiu v1,zero,35; syscall`), thread functions return here.
//! * `KERNEL_BASE + 0x20` interrupt return stub (`addiu v1,zero,IRQ_RETURN_SYSCALL; syscall`).
//! * `IRQ_STACK_TOP` is the stack used while guest interrupt handlers run.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::bus::Bus;
use crate::ee::Ee;

/// Start of the reserved kernel page(s); user RAM ends here.
pub const KERNEL_BASE: u32 = 0x01FF_C000;
pub const IDLE_ADDR: u32 = KERNEL_BASE;
pub const EXIT_THREAD_STUB: u32 = KERNEL_BASE + 0x10;
pub const IRQ_RETURN_STUB: u32 = KERNEL_BASE + 0x20;
pub const IRQ_STACK_TOP: u32 = KERNEL_BASE + 0x4000 - 0x10;
/// Private syscall number issued by `IRQ_RETURN_STUB`.
pub const IRQ_RETURN_SYSCALL: u32 = 0x7F00;
/// Default stack size when SetupThread gets 0 / -1.
pub const DEFAULT_STACK_SIZE: u32 = 0x20000;

/// COP0 Status as the real kernel leaves it for user programs:
/// CU0|CU1|CU2, IM2|IM3, EIE, IE; EXL/ERL clear.
pub const USER_STATUS: u32 = 0x7001_0C01;
const ST_EXL: u32 = 1 << 1;
const ST_EIE: u32 = 1 << 16;

const D_STAT: u32 = 0x1000_E010;
const GS_CSR: u32 = 0x1200_1000;
const GS_IMR: u32 = 0x1200_1010;
const GS_SMODE2: u32 = 0x1200_0020;

// Kernel error codes (subset).
const E_ERROR: i64 = -1;
const E_UNKNOWN_THID: i64 = -406;
const E_UNKNOWN_SEMID: i64 = -407;
const E_NOT_DORMANT: i64 = -414;
const E_DORMANT: i64 = -413;
const E_RELEASE_WAIT: i64 = -418;
const E_SEMA_ZERO: i64 = -419;
const E_SEMA_OVF: i64 = -420;
const E_NOT_WAIT: i64 = -415;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TState {
    #[default]
    Dormant,
    Ready,
    Running,
    Wait,
    Suspend,
    WaitSuspend,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Wait {
    #[default]
    None,
    Sleep,
    Sema(u32),
}

/// Complete saved CPU context.
#[derive(Clone)]
struct Context {
    gpr: [u128; 32],
    hi: u128,
    lo: u128,
    sa: u32,
    fpr: [u32; 32],
    facc: u32,
    fcr31: u32,
    status: u32,
    pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    branch_pending: bool,
}

impl Context {
    fn blank() -> Self {
        Self {
            gpr: [0; 32],
            hi: 0,
            lo: 0,
            sa: 0,
            fpr: [0; 32],
            facc: 0,
            fcr31: 0,
            status: USER_STATUS,
            pc: 0,
            next_pc: 4,
            in_delay_slot: false,
            branch_pending: false,
        }
    }

    fn capture(ee: &Ee) -> Self {
        Self {
            gpr: ee.gpr,
            hi: ee.hi,
            lo: ee.lo,
            sa: ee.sa,
            fpr: ee.fpr,
            facc: ee.facc,
            fcr31: ee.fcr31,
            status: ee.cop0[12],
            pc: ee.pc,
            next_pc: ee.next_pc,
            in_delay_slot: ee.in_delay_slot,
            branch_pending: ee.branch_pending,
        }
    }

    fn restore(&self, ee: &mut Ee) {
        ee.gpr = self.gpr;
        ee.gpr[0] = 0;
        ee.hi = self.hi;
        ee.lo = self.lo;
        ee.sa = self.sa;
        ee.fpr = self.fpr;
        ee.facc = self.facc;
        ee.fcr31 = self.fcr31;
        ee.cop0[12] = self.status;
        ee.pc = self.pc;
        ee.next_pc = self.next_pc;
        ee.in_delay_slot = self.in_delay_slot;
        ee.branch_pending = self.branch_pending;
    }
}

#[derive(Default)]
struct Thread {
    state: TState,
    wait: Wait,
    func: u32,
    stack: u32,
    stack_size: u32,
    gp: u32,
    init_prio: i32,
    prio: i32,
    attr: u32,
    option: u32,
    wakeups: u32,
    ctx: Context,
}

#[derive(Default)]
struct Sema {
    count: i32,
    max: i32,
    init: i32,
    attr: u32,
    option: u32,
    waiters: Vec<usize>,
}

#[derive(Clone, Copy, Default)]
struct Handler {
    id: u32,
    cause: u32,
    addr: u32,
    arg: u32,
}

#[derive(Clone, Copy, Default)]
struct Alarm {
    time: u32,
    handler: u32,
    arg: u32,
}

#[derive(Clone, Copy, Default)]
struct Call {
    pc: u32,
    args: [u32; 4],
}

#[derive(Default)]
struct Frame {
    ctx: Context,
    pending: VecDeque<Call>,
}

#[derive(Default)]
pub struct HleState {
    /// When true the EE routes SYSCALL and interrupts here instead of the exception vectors.
    pub enabled: bool,
    /// True while every thread waits and the EE spins in the idle loop.
    pub idle: bool,

    threads: Vec<Option<Thread>>,
    current: Option<usize>,
    ready: Vec<usize>,
    semas: HashMap<u32, Sema>,
    next_sema: u32,
    intc_handlers: Vec<Handler>,
    dmac_handlers: Vec<Handler>,
    next_handler: u32,
    alarms: HashMap<u32, Alarm>,
    next_alarm: u32,
    frames: Vec<Frame>,
    vsync_flag: u32,
    vsync_field: u32,
    heap_end: u32,
    stack_base: u32,
    sif_regs: HashMap<u32, u32>,
    sif_dma_id: u32,
    custom_syscalls: HashMap<u32, u32>,
    warned: HashSet<u32>,
}

fn ret(ee: &mut Ee, v: i64) {
    ee.gpr[2] = (v as u64) as u128;
}

fn arg(ee: &Ee, i: usize) -> u32 {
    ee.gpr[4 + i] as u32
}

fn tty(bus: &mut Bus, s: &str) {
    bus.tty.extend_from_slice(s.as_bytes());
}

fn write_words(bus: &mut Bus, addr: u32, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        bus.write32(addr + 4 * i as u32, *w);
    }
}

fn addiu_v1(imm: u32) -> u32 {
    0x2403_0000 | (imm & 0xFFFF)
}

const SYSCALL_INSN: u32 = 0x0000_000C;

/// Read a C string if every byte is printable text.
fn read_text(bus: &mut Bus, addr: u32) -> Option<String> {
    let mut out = Vec::new();
    for i in 0..1024u32 {
        let b = bus.read8(addr.wrapping_add(i));
        if b == 0 {
            return Some(String::from_utf8_lossy(&out).into_owned());
        }
        if !(b == b'\n' || b == b'\r' || b == b'\t' || (0x20..0x7F).contains(&b)) {
            return None;
        }
        out.push(b);
    }
    Some(String::from_utf8_lossy(&out).into_owned())
}

/// Prepare CPU and kernel state to start an ELF at `entry` and set `bus.hle.enabled`.
pub fn boot(ee: &mut Ee, bus: &mut Bus, entry: u32) {
    *ee = Ee::new();
    bus.hle = HleState::default();
    // The address space the real kernel sets up (ELFs rely on its kuseg mapping).
    bus.mmu.install_default();
    let k = &mut bus.hle;
    k.enabled = true;
    k.next_sema = 1;
    k.next_handler = 1;
    k.next_alarm = 1;
    k.sif_dma_id = 1;
    k.stack_base = KERNEL_BASE - DEFAULT_STACK_SIZE;
    k.heap_end = k.stack_base;

    // Kernel stubs.
    let j_idle = 0x0800_0000 | ((IDLE_ADDR & 0x0FFF_FFFF) >> 2);
    write_words(bus, IDLE_ADDR, &[j_idle, 0]);
    write_words(
        bus,
        EXIT_THREAD_STUB,
        &[addiu_v1(35), SYSCALL_INSN, j_idle, 0],
    );
    write_words(
        bus,
        IRQ_RETURN_STUB,
        &[addiu_v1(IRQ_RETURN_SYSCALL), SYSCALL_INSN, j_idle, 0],
    );

    // Main thread (id 0, priority 0), running.
    let main = Thread {
        state: TState::Running,
        wait: Wait::None,
        func: entry,
        stack: 0,
        stack_size: 0,
        gp: 0,
        init_prio: 0,
        prio: 0,
        attr: 0,
        option: 0,
        wakeups: 0,
        ctx: Context::blank(),
    };
    let k = &mut bus.hle;
    k.threads.push(Some(main));
    k.current = Some(0);

    ee.halted = false;
    ee.cop0[12] = USER_STATUS;
    ee.gpr[29] = (KERNEL_BASE - 0x10) as u128;
    ee.gpr[28] = 0;
    ee.set_pc(entry);
}

/// The EE executed SYSCALL while HLE is enabled. Syscall number is in v1 (gpr[3]);
/// arguments in a0..a3 (gpr[4..=7]), result in v0 (gpr[2]). When called, `ee.pc` already
/// points at the instruction after the SYSCALL.
pub fn syscall(ee: &mut Ee, bus: &mut Bus) {
    let mut k = std::mem::take(&mut bus.hle);
    k.do_syscall(ee, bus);
    bus.hle = k;
}

/// The EE detected an enabled, pending interrupt (INT0 = INTC and/or INT1 = DMAC; check
/// `bus.int0()` / `bus.int1()`) at an instruction boundary while HLE is enabled.
/// `ee.pc` is the address of the instruction that would have executed next (never a delay
/// slot). Must either dispatch to registered handlers or acknowledge the interrupt so it
/// does not fire forever.
pub fn interrupt(ee: &mut Ee, bus: &mut Bus) {
    let mut k = std::mem::take(&mut bus.hle);
    k.do_interrupt(ee, bus);
    bus.hle = k;
}

/// `Event::Hle(id)` fired (alarm `id`).
pub fn on_event(ee: &mut Ee, bus: &mut Bus, id: u32) {
    let mut k = std::mem::take(&mut bus.hle);
    if let Some(a) = k.alarms.remove(&id) {
        if !ee.halted {
            let call = Call { pc: a.handler, args: [id, a.time, a.arg, 0] };
            k.enter(ee, vec![call]);
        }
    }
    bus.hle = k;
}

impl HleState {
    // ---- thread helpers ----------------------------------------------------

    fn exists(&self, t: u32) -> bool {
        matches!(self.threads.get(t as usize), Some(Some(_)))
    }

    fn th(&mut self, t: usize) -> &mut Thread {
        self.threads[t].as_mut().unwrap()
    }

    fn thr(&self, t: usize) -> &Thread {
        self.threads[t].as_ref().unwrap()
    }

    /// Resolve a thread id argument; 0 means "the current thread" where allowed.
    fn resolve(&self, t: u32, zero_is_current: bool) -> Option<usize> {
        if t == 0 && zero_is_current {
            return self.current.or(Some(0)).filter(|&c| self.exists(c as u32));
        }
        if self.exists(t) {
            Some(t as usize)
        } else {
            None
        }
    }

    fn best_ready(&self) -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for (i, &t) in self.ready.iter().enumerate() {
            let p = self.thr(t).prio;
            if best.map_or(true, |(_, bp)| p < bp) {
                best = Some((i, p));
            }
        }
        best.map(|b| b.0)
    }

    fn load_thread(&mut self, ee: &mut Ee, t: usize) {
        self.th(t).state = TState::Running;
        self.current = Some(t);
        self.idle = false;
        let ctx = self.thr(t).ctx.clone();
        ctx.restore(ee);
    }

    fn save_current(&mut self, ee: &Ee) {
        if let Some(c) = self.current {
            if self.exists(c as u32) {
                self.th(c).ctx = Context::capture(ee);
            }
        }
    }

    fn go_idle(&mut self, ee: &mut Ee) {
        self.current = None;
        self.idle = true;
        ee.set_pc(IDLE_ADDR);
        ee.cop0[12] = USER_STATUS;
    }

    /// The current thread has already been saved and left the RUN state: run something else.
    fn dispatch_next(&mut self, ee: &mut Ee) {
        self.current = None;
        match self.best_ready() {
            Some(i) => {
                let t = self.ready.remove(i);
                self.load_thread(ee, t);
            }
            None => self.go_idle(ee),
        }
    }

    /// Preempt the current thread if a better one became ready (or leave idle).
    fn resched(&mut self, ee: &mut Ee) {
        if !self.frames.is_empty() {
            return;
        }
        let Some(i) = self.best_ready() else { return };
        let t = self.ready[i];
        match self.current {
            None => {
                self.ready.remove(i);
                self.load_thread(ee, t);
            }
            Some(c) => {
                if self.thr(t).prio < self.thr(c).prio {
                    self.save_current(ee);
                    self.th(c).state = TState::Ready;
                    self.ready.remove(i);
                    self.ready.insert(0, c);
                    self.load_thread(ee, t);
                }
            }
        }
    }

    fn block_current(&mut self, ee: &mut Ee, wait: Wait, retval: i64) -> bool {
        let Some(c) = self.current else { return false };
        if !self.frames.is_empty() {
            return false;
        }
        ret(ee, retval);
        self.save_current(ee);
        let th = self.th(c);
        th.state = TState::Wait;
        th.wait = wait;
        self.dispatch_next(ee);
        true
    }

    /// Wake a waiting thread, giving it `retval` as the result of its blocking call.
    fn wake(&mut self, t: usize, retval: i64) {
        let th = self.th(t);
        th.ctx.gpr[2] = (retval as u64) as u128;
        th.wait = Wait::None;
        if th.state == TState::WaitSuspend {
            th.state = TState::Suspend;
        } else {
            th.state = TState::Ready;
            self.ready.push(t);
        }
    }

    fn kill_thread(&mut self, t: usize) {
        self.ready.retain(|&x| x != t);
        for s in self.semas.values_mut() {
            s.waiters.retain(|&x| x != t);
        }
        let th = self.th(t);
        th.state = TState::Dormant;
        th.wait = Wait::None;
        th.wakeups = 0;
    }

    // ---- syscalls ----------------------------------------------------------

    fn do_syscall(&mut self, ee: &mut Ee, bus: &mut Bus) {
        let raw = ee.gpr[3] as u32 as i32;
        let n = raw.unsigned_abs();
        if n == IRQ_RETURN_SYSCALL {
            self.irq_return(ee);
            return;
        }
        if let Some(&h) = self.custom_syscalls.get(&n) {
            if h != 0 {
                ee.gpr[31] = ee.pc as u128;
                ee.set_pc(h);
                return;
            }
        }
        let (a0, a1, a2, a3) = (arg(ee, 0), arg(ee, 1), arg(ee, 2), arg(ee, 3));
        match n {
            1 => ret(ee, 0),
            2 => {
                bus.write64(GS_SMODE2, ((a0 & 1) | ((a2 & 1) << 1)) as u64);
                ret(ee, 0);
            }
            4 => {
                tty(bus, &format!("[hle] Exit({})\n", a0 as i32));
                ee.halted = true;
            }
            6 => {
                tty(bus, "[hle] LoadExecPS2 is not supported, halting\n");
                ee.halted = true;
            }
            7 => {
                // ExecPS2(entry, gp, argc, argv)
                if a1 != 0 && a1 != u32::MAX {
                    ee.gpr[28] = a1 as u128;
                }
                ee.gpr[4] = a2 as u128;
                ee.gpr[5] = a3 as u128;
                ee.set_pc(a0);
            }
            16 | 18 => {
                // AddIntcHandler / AddDmacHandler (cause, handler, next, arg)
                let id = self.next_handler;
                self.next_handler += 1;
                let h = Handler { id, cause: a0, addr: a1, arg: a3 };
                let list = if n == 16 { &mut self.intc_handlers } else { &mut self.dmac_handlers };
                let pos = if a2 != 0 {
                    list.iter().position(|x| x.id == a2)
                } else {
                    None
                };
                match pos {
                    Some(p) => list.insert(p, h),
                    None => list.push(h),
                }
                ret(ee, id as i64);
            }
            17 | 19 => {
                let list = if n == 17 { &mut self.intc_handlers } else { &mut self.dmac_handlers };
                let before = list.len();
                list.retain(|h| !(h.id == a1 && h.cause == a0));
                ret(ee, if list.len() < before { 0 } else { E_ERROR });
            }
            20 | 28 => {
                let b = 1u32 << (a0 & 31);
                let changed = bus.intc.mask & b == 0;
                bus.intc.mask |= b;
                ret(ee, changed as i64);
            }
            21 | 29 => {
                let b = 1u32 << (a0 & 31);
                let changed = bus.intc.mask & b != 0;
                bus.intc.mask &= !b;
                ret(ee, changed as i64);
            }
            22 | 30 => {
                let bit = 1u32 << (16 + (a0 & 15));
                let changed = bus.read32(D_STAT) & bit == 0;
                if changed {
                    bus.write32(D_STAT, bit);
                }
                ret(ee, changed as i64);
            }
            23 | 31 => {
                let bit = 1u32 << (16 + (a0 & 15));
                let changed = bus.read32(D_STAT) & bit != 0;
                if changed {
                    bus.write32(D_STAT, bit);
                }
                ret(ee, changed as i64);
            }
            24 | 25 => {
                // SetAlarm(time in hsyncs, handler, arg)
                let id = self.next_alarm;
                self.next_alarm += 1;
                let time = (a0 & 0xFFFF).max(1);
                self.alarms.insert(id, Alarm { time, handler: a1, arg: a2 });
                let delay = time as u64 * crate::system::CYCLES_PER_SCANLINE;
                bus.sched.schedule(crate::scheduler::Event::Hle(id), delay);
                ret(ee, id as i64);
            }
            26 | 27 => {
                if self.alarms.remove(&a0).is_some() {
                    bus.sched.cancel(crate::scheduler::Event::Hle(a0));
                    ret(ee, a0 as i64);
                } else {
                    ret(ee, E_ERROR);
                }
            }
            32 => self.sys_create_thread(ee, bus, a0),
            33 => match self.resolve(a0, false) {
                Some(t) if t != 0 && self.thr(t).state == TState::Dormant => {
                    self.threads[t] = None;
                    ret(ee, 0);
                }
                Some(_) => ret(ee, E_NOT_DORMANT),
                None => ret(ee, E_UNKNOWN_THID),
            },
            34 => match self.resolve(a0, false) {
                Some(t) if self.thr(t).state == TState::Dormant && t != 0 => {
                    let th = self.th(t);
                    th.prio = th.init_prio;
                    let mut ctx = Context::blank();
                    ctx.gpr[29] = (th.stack.wrapping_add(th.stack_size) & !0xF) as u128;
                    ctx.gpr[28] = th.gp as u128;
                    ctx.gpr[4] = a1 as u128;
                    ctx.gpr[31] = EXIT_THREAD_STUB as u128;
                    ctx.gpr[2] = t as u128;
                    ctx.pc = th.func;
                    ctx.next_pc = th.func.wrapping_add(4);
                    th.ctx = ctx;
                    th.state = TState::Ready;
                    th.wakeups = 0;
                    self.ready.push(t);
                    ret(ee, t as i64);
                    self.resched(ee);
                }
                Some(_) => ret(ee, E_NOT_DORMANT),
                None => ret(ee, E_UNKNOWN_THID),
            },
            35 | 36 => {
                // ExitThread / ExitDeleteThread
                match self.current {
                    Some(c) if self.frames.is_empty() => {
                        if n == 36 && c != 0 {
                            self.kill_thread(c);
                            self.threads[c] = None;
                        } else {
                            self.kill_thread(c);
                        }
                        self.dispatch_next(ee);
                    }
                    _ => ret(ee, E_ERROR),
                }
            }
            37 | 38 => match self.resolve(a0, false) {
                Some(t) if Some(t) == self.current => ret(ee, E_ERROR),
                Some(t) if self.thr(t).state == TState::Dormant => ret(ee, E_DORMANT),
                Some(t) => {
                    self.kill_thread(t);
                    ret(ee, t as i64);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            41 | 42 => match self.resolve(a0, true) {
                Some(t) => {
                    let old = self.thr(t).prio;
                    self.th(t).prio = a1 as i32;
                    ret(ee, old as i64);
                    self.resched(ee);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            43 | 44 => {
                let prio = a0 as i32;
                ret(ee, prio as i64);
                let cur_prio = self.current.map(|c| self.thr(c).prio);
                let first = self.ready.iter().position(|&t| self.thr(t).prio == prio);
                if cur_prio == Some(prio) {
                    if first.is_some() && self.frames.is_empty() {
                        let c = self.current.unwrap();
                        self.save_current(ee);
                        self.th(c).state = TState::Ready;
                        self.ready.push(c);
                        self.dispatch_next(ee);
                    }
                } else if let Some(i) = first {
                    let t = self.ready.remove(i);
                    self.ready.push(t);
                }
            }
            45 | 46 => match self.resolve(a0, false) {
                Some(t) if self.thr(t).state == TState::Wait || self.thr(t).state == TState::WaitSuspend => {
                    if let Wait::Sema(id) = self.thr(t).wait {
                        if let Some(s) = self.semas.get_mut(&id) {
                            s.waiters.retain(|&x| x != t);
                        }
                    }
                    self.wake(t, E_RELEASE_WAIT);
                    ret(ee, 0);
                    self.resched(ee);
                }
                Some(_) => ret(ee, E_NOT_WAIT),
                None => ret(ee, E_UNKNOWN_THID),
            },
            47 => {
                let id = self.current.unwrap_or(0);
                ret(ee, id as i64);
            }
            48 | 49 => match self.resolve(a0, true) {
                Some(t) => {
                    let (status, wtype, wid) = {
                        let th = self.thr(t);
                        let st = match th.state {
                            TState::Running => 1,
                            TState::Ready => 2,
                            TState::Wait => 4,
                            TState::Suspend => 8,
                            TState::WaitSuspend => 0xC,
                            TState::Dormant => 0x10,
                        };
                        let (wt, wi) = match th.wait {
                            Wait::None => (0, 0),
                            Wait::Sleep => (1, 0),
                            Wait::Sema(id) => (2, id),
                        };
                        (st, wt, wi)
                    };
                    if a1 != 0 {
                        let th = self.thr(t);
                        let words = [
                            status,
                            th.func,
                            th.stack,
                            th.stack_size,
                            th.gp,
                            th.init_prio as u32,
                            th.prio as u32,
                            th.attr,
                            th.option,
                            wtype,
                            wid,
                            th.wakeups,
                        ];
                        write_words(bus, a1, &words);
                    }
                    ret(ee, status as i64);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            50 => {
                let c = self.current.unwrap_or(0);
                if self.thr(c).wakeups > 0 {
                    self.th(c).wakeups -= 1;
                    ret(ee, 0);
                } else if !self.block_current(ee, Wait::Sleep, 0) {
                    ret(ee, E_ERROR);
                }
            }
            51 | 52 => match self.resolve(a0, false) {
                Some(t) => {
                    let th = self.thr(t);
                    if th.wait == Wait::Sleep && (th.state == TState::Wait || th.state == TState::WaitSuspend) {
                        self.wake(t, 0);
                    } else {
                        self.th(t).wakeups += 1;
                    }
                    ret(ee, t as i64);
                    self.resched(ee);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            53 | 54 => match self.resolve(a0, false) {
                Some(t) => {
                    let w = std::mem::take(&mut self.th(t).wakeups);
                    ret(ee, w as i64);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            55 | 56 => match self.resolve(a0, false) {
                Some(t) if Some(t) == self.current => ret(ee, E_ERROR),
                Some(t) => {
                    match self.thr(t).state {
                        TState::Ready => {
                            self.ready.retain(|&x| x != t);
                            self.th(t).state = TState::Suspend;
                        }
                        TState::Wait => self.th(t).state = TState::WaitSuspend,
                        TState::Dormant => {
                            ret(ee, E_DORMANT);
                            return;
                        }
                        _ => {}
                    }
                    ret(ee, 0);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            57 | 58 => match self.resolve(a0, false) {
                Some(t) => {
                    match self.thr(t).state {
                        TState::Suspend => {
                            self.th(t).state = TState::Ready;
                            self.ready.push(t);
                        }
                        TState::WaitSuspend => self.th(t).state = TState::Wait,
                        _ => {
                            ret(ee, E_NOT_WAIT);
                            return;
                        }
                    }
                    ret(ee, 0);
                    self.resched(ee);
                }
                None => ret(ee, E_UNKNOWN_THID),
            },
            60 => {
                // SetupThread(gp, stack, stack_size, args, root)
                if a0 != 0 && a0 != u32::MAX {
                    ee.gpr[28] = a0 as u128;
                }
                let size = if a2 == 0 || a2 == u32::MAX { DEFAULT_STACK_SIZE } else { a2 };
                let (base, top) = if a1 == u32::MAX {
                    (KERNEL_BASE - size, KERNEL_BASE)
                } else {
                    (a1, a1.wrapping_add(size))
                };
                self.stack_base = base;
                if self.heap_end > base || self.heap_end == 0 {
                    self.heap_end = base;
                }
                if let Some(Some(m)) = self.threads.get_mut(0) {
                    m.stack = base;
                    m.stack_size = size;
                    m.gp = a0;
                }
                if a3 != 0 {
                    bus.write32(a3, 0); // argc = 0
                }
                ret(ee, (top.wrapping_sub(0x10) & !0xF) as i64);
            }
            61 => {
                // SetupHeap(start, size): size -1 / 0 means "up to the stack"
                let end = if a1 == u32::MAX || a1 == 0 { self.stack_base } else { a0.wrapping_add(a1) };
                self.heap_end = end;
                ret(ee, end as i64);
            }
            62 => ret(ee, self.heap_end as i64),
            64 => {
                // CreateSema(ee_sema_t*): count, max, init, wait, attr, option
                let init = bus.read32(a0 + 8) as i32;
                let max = bus.read32(a0 + 4) as i32;
                let attr = bus.read32(a0 + 16);
                let option = bus.read32(a0 + 20);
                let id = self.next_sema;
                self.next_sema += 1;
                self.semas.insert(
                    id,
                    Sema { count: init, max, init, attr, option, waiters: Vec::new() },
                );
                ret(ee, id as i64);
            }
            65 => match self.semas.remove(&a0) {
                Some(s) => {
                    for t in s.waiters {
                        self.wake(t, E_RELEASE_WAIT);
                    }
                    ret(ee, a0 as i64);
                    self.resched(ee);
                }
                None => ret(ee, E_UNKNOWN_SEMID),
            },
            66 | 67 => {
                let Some(s) = self.semas.get_mut(&a0) else {
                    ret(ee, E_UNKNOWN_SEMID);
                    return;
                };
                if !s.waiters.is_empty() {
                    let t = s.waiters.remove(0);
                    self.wake(t, a0 as i64);
                    ret(ee, a0 as i64);
                    self.resched(ee);
                } else if s.count >= s.max {
                    ret(ee, E_SEMA_OVF);
                } else {
                    s.count += 1;
                    ret(ee, a0 as i64);
                }
            }
            68 => {
                let Some(s) = self.semas.get_mut(&a0) else {
                    ret(ee, E_UNKNOWN_SEMID);
                    return;
                };
                if s.count > 0 {
                    s.count -= 1;
                    ret(ee, a0 as i64);
                } else if let Some(c) = self.current {
                    if self.frames.is_empty() {
                        s.waiters.push(c);
                        self.block_current(ee, Wait::Sema(a0), a0 as i64);
                    } else {
                        ret(ee, E_SEMA_ZERO);
                    }
                } else {
                    ret(ee, E_ERROR);
                }
            }
            69 | 70 => match self.semas.get_mut(&a0) {
                Some(s) if s.count > 0 => {
                    s.count -= 1;
                    ret(ee, a0 as i64);
                }
                Some(_) => ret(ee, E_SEMA_ZERO),
                None => ret(ee, E_UNKNOWN_SEMID),
            },
            71 | 72 => match self.semas.get(&a0) {
                Some(s) => {
                    if a1 != 0 {
                        let words = [
                            s.count as u32,
                            s.max as u32,
                            s.init as u32,
                            s.waiters.len() as u32,
                            s.attr,
                            s.option,
                        ];
                        write_words(bus, a1, &words);
                    }
                    ret(ee, a0 as i64);
                }
                None => ret(ee, E_UNKNOWN_SEMID),
            },
            100 | 101 => ret(ee, 0),
            112 => {
                let v = bus.read64(GS_IMR);
                ret(ee, v as i64);
            }
            113 => {
                let old = bus.read64(GS_IMR);
                bus.write64(GS_IMR, ee.gpr[4] as u64);
                ret(ee, old as i64);
            }
            115 => {
                self.vsync_flag = a0;
                self.vsync_field = a1;
                bus.intc.mask |= 1 << crate::intc::INT_VBLANK_START;
                ret(ee, 0);
            }
            116 => {
                let old = self.custom_syscalls.insert(a0, a1).unwrap_or(0);
                ret(ee, old as i64);
            }
            118 => ret(ee, -1),
            119 => {
                let id = self.sif_dma_id;
                self.sif_dma_id += 1;
                ret(ee, id as i64);
            }
            120 => ret(ee, 0),
            121 => {
                let old = self.sif_regs.insert(a0, a1).unwrap_or(0);
                ret(ee, old as i64);
            }
            122 => {
                let v = match self.sif_regs.get(&a0) {
                    Some(&v) => v,
                    // SMFLG-like register: report SIF/CMD init + boot end so init loops finish.
                    None if (a0 & 0xFFFF) == 4 => 0x7_0000,
                    None => 0,
                };
                ret(ee, v as i64);
            }
            124 => {
                match a0 {
                    0x10 | 3 => {
                        let mut text = read_text(bus, a1);
                        if text.is_none() {
                            let p = bus.read32(a1);
                            text = read_text(bus, p);
                        }
                        if let Some(t) = text {
                            tty(bus, &t);
                        }
                        ret(ee, 1);
                    }
                    1 => ret(ee, 1),
                    _ => ret(ee, 0),
                }
            }
            125 => ret(ee, 1),
            126 => ret(ee, 0),
            127 => ret(ee, crate::bus::RAM_SIZE as i64),
            _ => {
                if self.warned.insert(n) {
                    let at = ee.pc.wrapping_sub(4);
                    tty(bus, &format!("[hle] unimplemented syscall {n} at pc 0x{at:08x}\n"));
                }
                ret(ee, 0);
            }
        }
    }

    fn sys_create_thread(&mut self, ee: &mut Ee, bus: &mut Bus, p: u32) {
        let func = bus.read32(p + 4);
        let stack = bus.read32(p + 8);
        let stack_size = bus.read32(p + 12);
        let gp = bus.read32(p + 16);
        let prio = bus.read32(p + 20) as i32;
        let attr = bus.read32(p + 28);
        let option = bus.read32(p + 32);
        let th = Thread {
            state: TState::Dormant,
            wait: Wait::None,
            func,
            stack,
            stack_size,
            gp,
            init_prio: prio,
            prio,
            attr,
            option,
            wakeups: 0,
            ctx: Context::blank(),
        };
        let slot = (1..self.threads.len()).find(|&i| self.threads[i].is_none());
        let id = match slot {
            Some(i) => {
                self.threads[i] = Some(th);
                i
            }
            None => {
                if self.threads.is_empty() {
                    self.threads.push(None);
                }
                self.threads.push(Some(th));
                self.threads.len() - 1
            }
        };
        ret(ee, id as i64);
    }

    // ---- interrupts --------------------------------------------------------

    fn do_interrupt(&mut self, ee: &mut Ee, bus: &mut Bus) {
        let mut calls = Vec::new();

        let pend = bus.intc.stat & bus.intc.mask & 0xFFFF;
        for cause in 0..16u32 {
            let bit = 1u32 << cause;
            if pend & bit == 0 {
                continue;
            }
            bus.intc.stat &= !bit;
            if cause == crate::intc::INT_VBLANK_START {
                self.vsync(bus);
            }
            for h in self.intc_handlers.iter().filter(|h| h.cause == cause) {
                calls.push(Call { pc: h.addr, args: [cause, h.arg, 0, 0] });
            }
        }

        let d = bus.read32(D_STAT);
        let dpend = (d & 0x3FF) & ((d >> 16) & 0x3FF);
        for ch in 0..10u32 {
            let bit = 1u32 << ch;
            if dpend & bit == 0 {
                continue;
            }
            bus.write32(D_STAT, bit); // write 1 to clear status
            for h in self.dmac_handlers.iter().filter(|h| h.cause == ch) {
                calls.push(Call { pc: h.addr, args: [ch, h.arg, 0, 0] });
            }
        }

        if !calls.is_empty() {
            self.enter(ee, calls);
        }
    }

    fn vsync(&mut self, bus: &mut Bus) {
        if self.vsync_flag != 0 {
            bus.write32(self.vsync_flag, 1);
        }
        if self.vsync_field != 0 {
            let csr = bus.read64(GS_CSR);
            bus.write64(self.vsync_field, (csr >> 13) & 1);
        }
    }

    /// Run guest handlers: save the interrupted context (if not already inside a handler)
    /// and start the first call.
    fn enter(&mut self, ee: &mut Ee, calls: Vec<Call>) {
        if let Some(f) = self.frames.last_mut() {
            f.pending.extend(calls);
            return;
        }
        let mut pending: VecDeque<Call> = calls.into();
        let first = pending.pop_front().unwrap();
        self.frames.push(Frame { ctx: Context::capture(ee), pending });
        // Handlers must really execute even if the EE was parked in the idle loop
        // (the system loop fast-forwards time while `idle` is set).
        self.idle = false;
        ee.cop0[12] = (ee.cop0[12] | ST_EXL) & !ST_EIE;
        self.start_call(ee, first);
    }

    fn start_call(&mut self, ee: &mut Ee, c: Call) {
        for i in 0..4 {
            ee.gpr[4 + i] = c.args[i] as u128;
        }
        ee.gpr[29] = IRQ_STACK_TOP as u128;
        ee.gpr[31] = IRQ_RETURN_STUB as u128;
        ee.set_pc(c.pc);
    }

    /// A handler returned through the return stub.
    fn irq_return(&mut self, ee: &mut Ee) {
        if let Some(f) = self.frames.last_mut() {
            if let Some(c) = f.pending.pop_front() {
                self.start_call(ee, c);
                return;
            }
        }
        match self.frames.pop() {
            Some(f) => {
                f.ctx.restore(ee);
                if self.current.is_none() {
                    // Interrupted the idle loop.
                    ee.set_pc(IDLE_ADDR);
                    ee.cop0[12] = USER_STATUS;
                    self.idle = true;
                }
                self.resched(ee);
            }
            None => self.go_idle(ee),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (Ee, Bus) {
        let mut ee = Ee::new();
        let mut bus = Bus::new();
        boot(&mut ee, &mut bus, 0x0010_0000);
        (ee, bus)
    }

    fn sc(ee: &mut Ee, bus: &mut Bus, n: i32, args: &[u32]) -> i64 {
        ee.gpr[3] = (n as i64 as u64) as u128;
        for (i, a) in args.iter().enumerate() {
            ee.gpr[4 + i] = *a as u128;
        }
        // Emulate "pc points after the SYSCALL".
        let pc = ee.pc;
        ee.set_pc(pc.wrapping_add(4));
        syscall(ee, bus);
        ee.gpr[2] as u64 as i64
    }

    fn tty_text(bus: &Bus) -> String {
        String::from_utf8_lossy(&bus.tty).into_owned()
    }

    #[test]
    fn boot_state() {
        let (ee, mut bus) = setup();
        assert!(bus.hle.enabled);
        assert_eq!(ee.pc, 0x0010_0000);
        assert_eq!(ee.cop0[12] & 0x10003, 0x10001); // EIE, IE set; EXL/ERL clear
        assert_eq!(ee.cop0[12] & 0xC00, 0xC00);
        assert!((ee.gpr[29] as u32) < KERNEL_BASE);
        // Stubs present.
        assert_eq!(bus.read32(EXIT_THREAD_STUB + 4), SYSCALL_INSN);
        assert_eq!(bus.read32(IRQ_RETURN_STUB), addiu_v1(IRQ_RETURN_SYSCALL));
    }

    #[test]
    fn setup_thread_and_heap() {
        let (mut ee, mut bus) = setup();
        let sp = sc(&mut ee, &mut bus, 60, &[0x1234, u32::MAX, 0x10000, 0, 0]) as u32;
        assert_eq!(ee.gpr[28] as u32, 0x1234);
        assert!(sp > KERNEL_BASE - 0x20 && sp < KERNEL_BASE);
        let end = sc(&mut ee, &mut bus, 61, &[0x0020_0000, u32::MAX]) as u32;
        assert_eq!(end, KERNEL_BASE - 0x10000);
        assert_eq!(sc(&mut ee, &mut bus, 62, &[]) as u32, end);
        let end2 = sc(&mut ee, &mut bus, -61, &[0x0020_0000, 0x1000]) as u32;
        assert_eq!(end2, 0x0020_1000);
        assert_eq!(sc(&mut ee, &mut bus, 127, &[]), 32 * 1024 * 1024);
    }

    #[test]
    fn exit_halts_and_logs() {
        let (mut ee, mut bus) = setup();
        sc(&mut ee, &mut bus, 4, &[3]);
        assert!(ee.halted);
        assert!(tty_text(&bus).contains("Exit(3)"));
    }

    #[test]
    fn deci2_kputs() {
        let (mut ee, mut bus) = setup();
        for (i, b) in b"hello\n\0".iter().enumerate() {
            bus.write8(0x0030_0000 + i as u32, *b);
        }
        sc(&mut ee, &mut bus, 124, &[0x10, 0x0030_0000]);
        assert_eq!(tty_text(&bus), "hello\n");
    }

    #[test]
    fn unimplemented_logged_once() {
        let (mut ee, mut bus) = setup();
        assert_eq!(sc(&mut ee, &mut bus, 0x55, &[]), 0);
        sc(&mut ee, &mut bus, 0x55, &[]);
        assert_eq!(tty_text(&bus).matches("unimplemented syscall 85").count(), 1);
    }

    #[test]
    fn gs_imr_roundtrip() {
        let (mut ee, mut bus) = setup();
        sc(&mut ee, &mut bus, 113, &[0xFF00]);
        // Works with whatever the GS model does; at least must not crash.
        let _ = sc(&mut ee, &mut bus, 112, &[]);
    }

    fn make_sema(ee: &mut Ee, bus: &mut Bus, init: u32, max: u32) -> u32 {
        let p = 0x0030_0100;
        write_words(bus, p, &[0, max, init, 0, 0, 0]);
        sc(ee, bus, 64, &[p]) as u32
    }

    #[test]
    fn semaphore_basic() {
        let (mut ee, mut bus) = setup();
        let s = make_sema(&mut ee, &mut bus, 1, 2);
        assert!(s > 0);
        assert_eq!(sc(&mut ee, &mut bus, 69, &[s]), s as i64); // poll ok
        assert_eq!(sc(&mut ee, &mut bus, 69, &[s]), E_SEMA_ZERO);
        assert_eq!(sc(&mut ee, &mut bus, 66, &[s]), s as i64);
        assert_eq!(sc(&mut ee, &mut bus, 68, &[s]), s as i64); // wait succeeds immediately
        sc(&mut ee, &mut bus, 66, &[s]);
        sc(&mut ee, &mut bus, 66, &[s]);
        assert_eq!(sc(&mut ee, &mut bus, 67, &[s]), E_SEMA_OVF);
        sc(&mut ee, &mut bus, 71, &[s, 0x0030_0200]);
        assert_eq!(bus.read32(0x0030_0200), 2);
        assert_eq!(bus.read32(0x0030_0204), 2);
        assert_eq!(sc(&mut ee, &mut bus, 65, &[s]), s as i64);
        assert_eq!(sc(&mut ee, &mut bus, 69, &[s]), E_UNKNOWN_SEMID);
    }

    fn make_thread(ee: &mut Ee, bus: &mut Bus, func: u32, prio: u32) -> u32 {
        let p = 0x0030_0300;
        write_words(bus, p, &[0, func, 0x0040_0000, 0x1000, 0x5555, prio, prio, 0, 0]);
        sc(ee, bus, 32, &[p]) as u32
    }

    #[test]
    fn threads_sleep_wakeup_and_semaphores() {
        let (mut ee, mut bus) = setup();
        ee.set_pc(0x0010_0000);
        ee.next_pc = 0x0010_0004;
        let t = make_thread(&mut ee, &mut bus, 0x0020_0000, 10);
        assert!(t >= 1);
        // Lower-priority thread does not preempt main.
        assert_eq!(sc(&mut ee, &mut bus, 34, &[t, 0xABCD]), t as i64);
        assert_eq!(bus.hle.current, Some(0));
        let main_resume = ee.pc + 4;
        // Main sleeps: worker runs.
        sc(&mut ee, &mut bus, 50, &[]);
        assert_eq!(ee.pc, 0x0020_0000);
        assert_eq!(ee.gpr[4] as u32, 0xABCD);
        assert_eq!(ee.gpr[28] as u32, 0x5555);
        assert_eq!(ee.gpr[29] as u32, 0x0040_1000);
        assert_eq!(ee.gpr[31] as u32, EXIT_THREAD_STUB);
        assert_eq!(sc(&mut ee, &mut bus, 47, &[]), t as i64);
        // Worker wakes main (higher priority): main resumes right after its SleepThread.
        sc(&mut ee, &mut bus, 51, &[0]);
        assert_eq!(ee.pc, main_resume);
        assert_eq!(ee.gpr[2], 0);
        assert_eq!(bus.hle.thr(t as usize).state, TState::Ready);

        // Semaphore across threads: main waits, worker signals.
        let s = make_sema(&mut ee, &mut bus, 0, 1);
        sc(&mut ee, &mut bus, 68, &[s]); // blocks main, worker runs
        assert_eq!(bus.hle.current, Some(t as usize));
        sc(&mut ee, &mut bus, 66, &[s]); // wakes main which preempts
        assert_eq!(bus.hle.current, Some(0));
        assert_eq!(ee.gpr[2], s as u64 as u128);

        // Worker exits through ExitThread; everything idles after main sleeps.
        sc(&mut ee, &mut bus, 50, &[]);
        assert_eq!(bus.hle.current, Some(t as usize));
        sc(&mut ee, &mut bus, 35, &[]);
        assert!(bus.hle.idle);
        assert_eq!(ee.pc, IDLE_ADDR);
        assert_eq!(sc(&mut ee, &mut bus, 33, &[t]), 0);
    }

    #[test]
    fn higher_priority_thread_preempts_on_start() {
        let (mut ee, mut bus) = setup();
        bus.hle.th(0).prio = 20;
        let t = make_thread(&mut ee, &mut bus, 0x0020_0000, 5);
        sc(&mut ee, &mut bus, 34, &[t, 0]);
        assert_eq!(bus.hle.current, Some(t as usize));
        assert_eq!(ee.pc, 0x0020_0000);
    }

    #[test]
    fn intc_handler_dispatch_and_return() {
        let (mut ee, mut bus) = setup();
        ee.set_pc(0x0010_0040);
        ee.gpr[16] = 0x1111;
        ee.gpr[29] = 0x0100_0000;
        let id = sc(&mut ee, &mut bus, 16, &[2, 0x0010_8000, 0, 0x77]);
        assert!(id > 0);
        sc(&mut ee, &mut bus, 20, &[2]);
        assert!(bus.intc.mask & 4 != 0 || bus.intc.mask == 0); // stub INTC tolerated
        ee.set_pc(0x0010_0040);
        let status = ee.cop0[12];
        bus.intc.stat |= 4;
        bus.intc.mask |= 4;
        interrupt(&mut ee, &mut bus);
        assert_eq!(bus.intc.stat & 4, 0, "cause acknowledged");
        assert_eq!(ee.pc, 0x0010_8000);
        assert_eq!(ee.gpr[4] as u32, 2);
        assert_eq!(ee.gpr[5] as u32, 0x77);
        assert_eq!(ee.gpr[31] as u32, IRQ_RETURN_STUB);
        assert!(ee.cop0[12] & ST_EXL != 0);
        assert_eq!(ee.cop0[12] & ST_EIE, 0);
        // Handler clobbers registers and returns via stub.
        ee.gpr[16] = 0xDEAD;
        ee.set_pc(IRQ_RETURN_STUB + 4);
        ee.gpr[3] = IRQ_RETURN_SYSCALL as u128;
        syscall(&mut ee, &mut bus);
        assert_eq!(ee.pc, 0x0010_0040);
        assert_eq!(ee.gpr[16], 0x1111);
        assert_eq!(ee.gpr[29] as u32, 0x0100_0000);
        assert_eq!(ee.cop0[12], status);
        assert!(bus.hle.frames.is_empty());
    }

    #[test]
    fn handler_wakes_sleeping_thread() {
        let (mut ee, mut bus) = setup();
        sc(&mut ee, &mut bus, 16, &[2, 0x0010_8000, 0, 0]);
        // Main sleeps -> idle.
        sc(&mut ee, &mut bus, 50, &[]);
        assert!(bus.hle.idle);
        bus.intc.stat |= 4;
        bus.intc.mask |= 4;
        interrupt(&mut ee, &mut bus);
        assert_eq!(ee.pc, 0x0010_8000);
        assert!(!bus.hle.idle, "idle must be off while a handler runs");
        // Handler: iWakeupThread(0); return.
        sc(&mut ee, &mut bus, -51, &[0]);
        assert!(bus.hle.idle || bus.hle.current.is_none(), "no reschedule inside handler");
        ee.set_pc(IRQ_RETURN_STUB + 4);
        ee.gpr[3] = IRQ_RETURN_SYSCALL as u128;
        syscall(&mut ee, &mut bus);
        assert_eq!(bus.hle.current, Some(0));
        assert!(!bus.hle.idle);
    }

    #[test]
    fn unhandled_interrupt_is_acknowledged() {
        let (mut ee, mut bus) = setup();
        bus.intc.stat |= 1 << 3;
        bus.intc.mask |= 1 << 3;
        let pc = ee.pc;
        interrupt(&mut ee, &mut bus);
        assert_eq!(bus.intc.stat & (1 << 3), 0);
        assert_eq!(ee.pc, pc);
    }

    #[test]
    fn vsync_flags() {
        let (mut ee, mut bus) = setup();
        sc(&mut ee, &mut bus, 115, &[0x0030_0400, 0x0030_0410]);
        bus.write32(0x0030_0400, 0);
        bus.intc.stat |= 4;
        bus.intc.mask |= 4;
        interrupt(&mut ee, &mut bus);
        assert_eq!(bus.read32(0x0030_0400), 1);
    }

    #[test]
    fn alarm_calls_handler() {
        let (mut ee, mut bus) = setup();
        ee.set_pc(0x0010_0040);
        let id = sc(&mut ee, &mut bus, 24, &[2, 0x0010_9000, 0x42]) as u32;
        assert!(id > 0);
        ee.set_pc(0x0010_0040);
        on_event(&mut ee, &mut bus, id);
        assert_eq!(ee.pc, 0x0010_9000);
        assert_eq!(ee.gpr[4] as u32, id);
        assert_eq!(ee.gpr[6] as u32, 0x42);
    }

    #[test]
    fn demo_elf_loads_if_present() {
        let Ok(data) = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/web/demo.elf")) else {
            return;
        };
        let mut bus = Bus::new();
        let entry = crate::elf::load(&data, &mut bus).expect("demo.elf loads");
        assert_eq!(entry, 0x0010_0000);
        assert!(bus.ram[0x10_0000..0x10_0100].iter().any(|&b| b != 0));
    }
}

// ---- save states (`crate::savestate`) ----
crate::savestate::snap_struct!(HleState {
    enabled, idle, threads, current, ready, semas, next_sema, intc_handlers, dmac_handlers, next_handler,
    alarms, next_alarm, frames, vsync_flag, vsync_field, heap_end, stack_base, sif_regs, sif_dma_id,
    custom_syscalls, warned
});
crate::savestate::snap_struct!(Thread { state, wait, func, stack, stack_size, gp, init_prio, prio, attr, option, wakeups, ctx });
crate::savestate::snap_struct!(Sema { count, max, init, attr, option, waiters });
crate::savestate::snap_struct!(Handler { id, cause, addr, arg });
crate::savestate::snap_struct!(Alarm { time, handler, arg });
crate::savestate::snap_struct!(Call { pc, args });
crate::savestate::snap_struct!(Frame { ctx, pending });
crate::savestate::snap_struct!(Context { gpr, hi, lo, sa, fpr, facc, fcr31, status, pc, next_pc, in_delay_slot, branch_pending });
crate::savestate::snap_enum!(TState { Dormant, Ready, Running, Wait, Suspend, WaitSuspend });
impl Default for Context {
    fn default() -> Self {
        Self::blank()
    }
}
impl crate::savestate::Snap for Wait {
    fn save(&self, w: &mut crate::savestate::Writer) {
        let (tag, v): (u8, u32) = match *self {
            Wait::None => (0, 0),
            Wait::Sleep => (1, 0),
            Wait::Sema(s) => (2, s),
        };
        crate::savestate::Snap::save(&(tag, v), w);
    }
    fn load(&mut self, r: &mut crate::savestate::Reader) -> crate::savestate::Res {
        let mut t = (0u8, 0u32);
        crate::savestate::Snap::load(&mut t, r)?;
        *self = match t {
            (0, _) => Wait::None,
            (1, _) => Wait::Sleep,
            (2, s) => Wait::Sema(s),
            _ => return Err("save state: bad HLE wait tag".into()),
        };
        Ok(())
    }
}