//! Subsystem interface between EE and IOP: shared registers and the SIF0/SIF1 DMA FIFOs.
//!
//! EE side: 0x1000F200 MSCOM, F210 SMCOM, F220 MSFLG, F230 SMFLG, F240 CTRL, F260 BD6.
//! IOP side: 0x1D000000 MSCOM, 0x1D000010 SMCOM, 0x1D000020 MSFLG, 0x1D000030 SMFLG,
//! 0x1D000040 CTRL, 0x1D000060 BD6.
//!
//! DMA: SIF0 = IOP DMA ch 9 (source chain, `iop::dma`) -> `fifo0` -> EE DMAC ch 5 (destination
//! chain, `dmac`); SIF1 = EE DMAC ch 6 (source chain) -> `fifo1` -> IOP DMA ch 10. The FIFOs are
//! unbounded: the sending side always runs to the end of its chain at once; a receiving channel
//! that runs dry waits (STR/START stays set) and is resumed by `service`, which every producer
//! calls after pushing data and every receiver start goes through.

use std::collections::VecDeque;

use crate::bus::Bus;

#[derive(Default)]
pub struct Sif {
    pub mscom: u32,
    pub smcom: u32,
    pub msflg: u32,
    pub smflg: u32,
    pub ctrl: u32,
    pub bd6: u32,
    /// SIF0: IOP -> EE words.
    pub fifo0: VecDeque<u32>,
    /// SIF1: EE -> IOP words.
    pub fifo1: VecDeque<u32>,
}

impl Sif {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Move data through both FIFOs until no receiving channel can make progress.
pub fn service(bus: &mut Bus) {
    for _ in 0..1024 {
        let a = crate::dmac::sif0_progress(bus);
        let b = crate::iop::dma::sif1_progress(bus);
        if !a && !b {
            break;
        }
    }
}

/// EE read of 0x1000F200..0x1000F2FF.
pub fn ee_read(bus: &mut Bus, addr: u32) -> u32 {
    let s = &bus.sif;
    match addr & 0xFFF0 {
        0xF200 => s.mscom,
        0xF210 => s.smcom,
        0xF220 => s.msflg,
        0xF230 => s.smflg,
        0xF240 => s.ctrl | 0xF000_0102,
        0xF260 => 0,
        _ => {
            bus.io_unknown.entry(addr).or_default().0 += 1;
            bus.io_misc.get(&addr).copied().unwrap_or(0)
        }
    }
}

pub static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline]
pub fn tracing() -> bool {
    TRACE.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn ee_write(bus: &mut Bus, addr: u32, val: u32) {
    if tracing() {
        eprintln!("[sif] EE  w {addr:08x} = {val:08x}");
    }
    let s = &mut bus.sif;
    match addr & 0xFFF0 {
        0xF200 => s.mscom = val,
        0xF210 => {} // SMCOM is written by the IOP only
        0xF220 => s.msflg |= val,
        0xF230 => s.smflg &= !val,
        0xF240 => s.ctrl = (s.ctrl & !0x100) | (val & 0x100),
        0xF260 => s.bd6 = 0,
        _ => {
            let e = bus.io_unknown.entry(addr).or_default();
            e.1 += 1;
            e.2 = val;
            bus.io_misc.insert(addr, val);
        }
    }
}

/// IOP read of 0x1D000000..0x1D0000FF.
pub fn iop_read(bus: &mut Bus, addr: u32) -> u32 {
    let s = &bus.sif;
    match addr & 0xF0 {
        0x00 => s.mscom,
        0x10 => s.smcom,
        0x20 => s.msflg,
        0x30 => s.smflg,
        0x40 => s.ctrl | 0xF000_0102,
        0x60 => s.bd6,
        _ => bus.iop.io_misc.get(&(addr & 0x1FFF_FFFC)).copied().unwrap_or(0),
    }
}

pub fn iop_write(bus: &mut Bus, addr: u32, val: u32) {
    if tracing() {
        eprintln!("[sif] IOP w {addr:08x} = {val:08x}");
    }
    let s = &mut bus.sif;
    match addr & 0xF0 {
        0x00 => {} // MSCOM is written by the EE only
        0x10 => s.smcom = val,
        0x20 => s.msflg &= !val,
        0x30 => s.smflg |= val,
        0x40 => {
            if val & 0xA0 != 0 {
                s.ctrl = (s.ctrl & !0xF000) | 0x2000;
            }
            let bark = val & 0xF0;
            if s.ctrl & bark != 0 {
                s.ctrl &= !bark;
            } else {
                s.ctrl |= bark;
            }
        }
        0x60 => s.bd6 = val,
        _ => {
            bus.iop.io_misc.insert(addr & 0x1FFF_FFFC, val);
        }
    }
}

/// `Event::Sif(id)` fired.
pub fn on_event(bus: &mut Bus, _id: u8) {
    service(bus);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::Event;

    const D_CTRL: u32 = 0x1000_E000;
    const D_STAT: u32 = 0x1000_E010;
    const EE_SIF0: u32 = 0x1000_C000;
    const EE_SIF1: u32 = 0x1000_C400;
    const IOP_CH9: u32 = 0x1F80_1520;
    const IOP_CH10: u32 = 0x1F80_1530;
    const DPCR2: u32 = 0x1F80_1570;
    const DICR2: u32 = 0x1F80_1574;

    fn run_events(b: &mut Bus, cycles: u64) {
        b.sched.advance(cycles);
        while let Some((_, ev)) = b.sched.pop_due() {
            match ev {
                Event::Dmac(c) => crate::dmac::on_event(b, c),
                Event::IopDma(c) => crate::iop::dma::on_event(b, c),
                Event::Sif(i) => on_event(b, i),
                _ => {}
            }
        }
    }

    #[test]
    fn registers_both_sides() {
        let mut b = Bus::new();
        b.write32(0x1000_F200, 0x1234);
        assert_eq!(b.iop_read32(0xBD00_0000), 0x1234);
        b.iop_write32(0xBD00_0000, 0x9999);
        assert_eq!(b.read32(0x1000_F200), 0x1234, "IOP cannot write MSCOM");
        b.iop_write32(0xBD00_0010, 0x5678);
        assert_eq!(b.read32(0x1000_F210), 0x5678);
        // MSFLG: EE ORs, IOP clears.
        b.write32(0x1000_F220, 0x3);
        b.write32(0x1000_F220, 0x4);
        assert_eq!(b.iop_read32(0xBD00_0020), 0x7);
        b.iop_write32(0xBD00_0020, 0x2);
        assert_eq!(b.read32(0x1000_F220), 0x5);
        // SMFLG: IOP ORs, EE clears.
        b.iop_write32(0xBD00_0030, 0x10000);
        b.iop_write32(0xBD00_0030, 0x20000);
        assert_eq!(b.read32(0x1000_F230), 0x30000);
        b.write32(0x1000_F230, 0x10000);
        assert_eq!(b.iop_read32(0xBD00_0030), 0x20000);
        // CTRL.
        b.write32(0x1000_F240, 0x100);
        assert_eq!(b.sif.ctrl, 0x100);
        b.iop_write32(0xBD00_0040, 0x10);
        assert_eq!(b.sif.ctrl, 0x110);
        b.iop_write32(0xBD00_0040, 0x10);
        assert_eq!(b.sif.ctrl, 0x100);
        b.iop_write32(0xBD00_0040, 0x80);
        assert_eq!(b.sif.ctrl, 0x2180);
        assert_eq!(b.iop_read32(0xBD00_0040), 0xF000_2182 | 0x100);
        b.write32(0x1000_F240, 0);
        assert_eq!(b.sif.ctrl, 0x2080);
        b.iop_write32(0xBD00_0060, 0xABC);
        assert_eq!(b.iop_read32(0xBD00_0060), 0xABC);
        assert_eq!(b.read32(0x1000_F260), 0);
    }

    fn setup_sif1_ee(b: &mut Bus) {
        // EE chain at 0x1000: cnt qwc=3: [iop tag][data][data], then end qwc=2: [iop tag][data].
        let t0 = 3u128 | (1 << 28);
        b.write128(0x1000, t0);
        b.write128(0x1010, 0x8000u128 | (8u128 << 32)); // IOP addr 0x8000, 8 words
        for i in 0..8u32 {
            b.write32(0x1020 + i * 4, 0x100 + i);
        }
        let t1 = 2u128 | (7 << 28);
        b.write128(0x1040, t1);
        b.write128(0x1050, (0x9000u128 | 0x8000_0000) | (4u128 << 32)); // END
        for i in 0..4u32 {
            b.write32(0x1060 + i * 4, 0x200 + i);
        }
        b.write32(EE_SIF1 + 0x30, 0x1000);
        b.write32(EE_SIF1, 0x105); // chain, from memory, STR
    }

    fn setup_sif1_iop(b: &mut Bus) {
        b.iop_write32(DPCR2, 8 << 12); // ch10 enable
        b.iop_write32(DICR2, 1 << 19);
        b.iop_write32(IOP_CH10 + 8, 0x0100_0201);
    }

    fn check_sif1(b: &mut Bus) {
        run_events(b, 100_000);
        for i in 0..8u32 {
            assert_eq!(b.iop_read32(0x8000 + i * 4), 0x100 + i);
        }
        for i in 0..4u32 {
            assert_eq!(b.iop_read32(0x9000 + i * 4), 0x200 + i);
        }
        assert_eq!(b.iop_read32(IOP_CH10 + 8) & 0x0100_0000, 0);
        assert_ne!(b.iop_read32(DICR2) & (1 << 27), 0);
        assert_ne!(b.iop.intc.stat & (1 << crate::iop::intc::INT_DMA), 0);
        assert_eq!(b.read32(D_STAT) & (1 << 6), 1 << 6);
        assert!(b.sif.fifo1.is_empty());
    }

    #[test]
    fn sif1_ee_first() {
        let mut b = Bus::new();
        b.iop_write32(0x1F80_10F4, 1 << 23);
        b.write32(D_CTRL, 1);
        setup_sif1_ee(&mut b);
        run_events(&mut b, 1000);
        assert_eq!(b.iop_read32(0x8000), 0, "IOP side not started yet");
        setup_sif1_iop(&mut b);
        check_sif1(&mut b);
    }

    #[test]
    fn sif1_iop_first() {
        let mut b = Bus::new();
        b.iop_write32(0x1F80_10F4, 1 << 23);
        b.write32(D_CTRL, 1);
        setup_sif1_iop(&mut b);
        run_events(&mut b, 1000);
        assert_ne!(b.iop_read32(IOP_CH10 + 8) & 0x0100_0000, 0, "waits for data");
        setup_sif1_ee(&mut b);
        check_sif1(&mut b);
    }

    fn setup_sif0_iop(b: &mut Bus) {
        // IOP tags at 0x1000: {addr|flags, words, ee tag lo, ee tag hi}.
        b.iop_write32(0x1000, 0x4000);
        b.iop_write32(0x1004, 6); // rounded up to 8 words
        b.iop_write32(0x1008, 2 | (3 << 28)); // EE tag: qwc 2, id 3
        b.iop_write32(0x100C, 0x2_0000); // EE address
        b.iop_write32(0x1010, 0x5000 | 0x4000_0000); // IRQ: last
        b.iop_write32(0x1014, 4);
        b.iop_write32(0x1018, 1 | (7 << 28) | 0x8000_0000);
        b.iop_write32(0x101C, 0x2_1000);
        for i in 0..8u32 {
            b.iop_write32(0x4000 + i * 4, 0xA00 + i);
        }
        for i in 0..4u32 {
            b.iop_write32(0x5000 + i * 4, 0xB00 + i);
        }
        b.iop_write32(DPCR2, 8 << 8); // ch9 enable
        b.iop_write32(IOP_CH9 + 0xC, 0x1000);
        b.iop_write32(IOP_CH9 + 8, 0x0100_0701);
    }

    fn setup_sif0_ee(b: &mut Bus) {
        b.write32(EE_SIF0 + 0x20, 0);
        b.write32(EE_SIF0, 0x184); // chain, TIE, STR, to memory
    }

    fn check_sif0(b: &mut Bus) {
        run_events(b, 100_000);
        for i in 0..8u32 {
            assert_eq!(b.read32(0x2_0000 + i * 4), 0xA00 + i);
        }
        for i in 0..4u32 {
            assert_eq!(b.read32(0x2_1000 + i * 4), 0xB00 + i);
        }
        assert_eq!(b.read32(D_STAT) & (1 << 5), 1 << 5);
        assert_eq!(b.read32(EE_SIF0) & 0x100, 0);
        assert_eq!(b.read32(EE_SIF0 + 0x10), 0x2_1010);
        assert_ne!(b.iop_read32(DICR2) & (1 << 26), 0);
        assert_eq!(b.iop_read32(IOP_CH9 + 8) & 0x0100_0000, 0);
        assert!(b.sif.fifo0.is_empty());
    }

    #[test]
    fn sif0_iop_first() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        setup_sif0_iop(&mut b);
        run_events(&mut b, 1000);
        assert_eq!(b.read32(0x2_0000), 0);
        setup_sif0_ee(&mut b);
        check_sif0(&mut b);
    }

    #[test]
    fn sif0_ee_first() {
        let mut b = Bus::new();
        b.write32(D_CTRL, 1);
        setup_sif0_ee(&mut b);
        run_events(&mut b, 1000);
        assert_eq!(b.read32(EE_SIF0) & 0x100, 0x100, "waits for data");
        setup_sif0_iop(&mut b);
        check_sif0(&mut b);
    }
}

/// BIOS boot diagnostics (needs a BIOS image; `PS2_BIOS` overrides the default path):
/// `cargo test --release sif::diag -- --ignored --nocapture`.
/// Env: `PS2_FRAMES` (default 100), `PS2_TRACE` (log SIF register writes to stderr),
/// `PS2_IOPDUMP=addr,len;...` (hex IOP memory dumps at the end).
#[cfg(test)]
mod diag {
    use crate::system::System;
    use std::sync::atomic::Ordering;

    fn env_u32(name: &str, default: u32) -> u32 {
        std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
    }

    #[test]
    #[ignore]
    fn boot_trace() {
        let path = std::env::var("PS2_BIOS").unwrap_or_else(|_| "scph77004-eu.bin".into());
        let Ok(data) = std::fs::read(&path) else { return };
        let frames = env_u32("PS2_FRAMES", 100);
        super::TRACE.store(std::env::var("PS2_TRACE").is_ok(), Ordering::Relaxed);
        let mut sys = System::new();
        sys.boot_bios(&data);
        let (mut tty_seen, mut itty_seen) = (0usize, 0usize);
        let mut last = [0u32; 5];
        for f in 0..frames {
            sys.run_frame();
            if sys.bus.tty.len() > tty_seen {
                eprint!("[eetty] {}", String::from_utf8_lossy(&sys.bus.tty[tty_seen..]));
                tty_seen = sys.bus.tty.len();
            }
            if sys.bus.iop.tty.len() > itty_seen {
                eprint!("[ioptty] {}", String::from_utf8_lossy(&sys.bus.iop.tty[itty_seen..]));
                itty_seen = sys.bus.iop.tty.len();
            }
            let s = &sys.bus.sif;
            let cur = [s.mscom, s.smcom, s.msflg, s.smflg, s.ctrl];
            if cur != last || f % 20 == 0 {
                let i = &sys.bus.iop;
                println!(
                    "f{f}: EE pc={:08x} IOP pc={:08x} sif {:08x?} istat={:08x} imask={:08x} \
                     dicr={:08x} dicr2={:08x}",
                    sys.ee.pc, sys.iop.pc, cur, i.intc.stat, i.intc.mask, i.dma.dicr, i.dma.dicr2
                );
                last = cur;
            }
        }
        // IOP PC histogram.
        let mut h = std::collections::BTreeMap::new();
        for _ in 0..20000 {
            *h.entry(sys.iop.pc).or_insert(0u32) += 1;
            sys.iop.step(&mut sys.bus);
        }
        let mut v: Vec<_> = h.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (pc, n) in v.iter().take(16) {
            let op = sys.bus.iop_read32(*pc);
            println!("  iop {pc:08x}: {op:08x} x{n}");
        }
        for c in [9usize, 10] {
            let ch = sys.bus.iop.dma.ch[c];
            println!(
                "iop ch{c}: madr={:08x} chcr={:08x} tadr={:08x} busy={} left={}",
                ch.madr, ch.chcr, ch.tadr, ch.busy, ch.words_left
            );
        }
        for c in [0x1000_C000u32, 0x1000_C400] {
            let r: Vec<u32> = (0..4).map(|i| sys.bus.read32(c + i * 0x10)).collect();
            println!("ee {c:08x}: chcr/madr/qwc/tadr {r:08x?}");
        }
        if let Ok(d) = std::env::var("PS2_IOPDUMP") {
            for spec in d.split(';') {
                let mut it = spec.split(',').filter_map(|s| u32::from_str_radix(s, 16).ok());
                let a = it.next().unwrap_or(0);
                let n = it.next().unwrap_or(0x40);
                for row in (a..a + n).step_by(16) {
                    let w: Vec<u32> = (0..4).map(|i| sys.bus.iop_read32(row + i * 4)).collect();
                    println!("iopmem {row:08x}: {w:08x?}");
                }
            }
        }
        let nz = sys.fb.chunks(4).filter(|p| p[0] | p[1] | p[2] != 0).count();
        println!("fb {}x{} non-black pixels: {nz}", sys.fb_width, sys.fb_height);
    }
}

/// Diagnostics: log SIF command packets (`examples/bios.rs --rpc-trace`).
pub static RPC_TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Logs a SIF command packet that has just landed at IOP address `p` (SIF1) or EE address
/// `p` (SIF0): header {psize|dsize<<8, dest, cid, opt} and the RPC fields.
static LAST_RECV: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn trace_packet(bus: &Bus, p: u32, dir: &str) {
    let w: Vec<u32> = (0..14)
        .map(|i| {
            let a = p + 4 * i;
            if dir == "EE->IOP" {
                bus.iop_peek32(a)
            } else {
                bus.peek32(a)
            }
        })
        .collect();
    let cid = w[2];
    if cid & 0x7FFF_FFF0 != 0 || cid & 0x8000_0000 == 0 {
        return;
    }
    let name = match cid {
        0x8000_0000 => "CHANGE_SADDR",
        0x8000_0001 => "SET_SREG",
        0x8000_0002 => "INIT_CMD",
        0x8000_0003 => "RESET_CMD",
        0x8000_0008 => "RPC_END",
        0x8000_0009 => "RPC_BIND",
        0x8000_000A => "RPC_CALL",
        0x8000_000C => "RPC_RDATA",
        _ => "?",
    };
    let detail = match cid {
        0x8000_0009 => format!("sid {:08x} client {:08x}", w[8], w[7]),
        0x8000_000A => {
            LAST_RECV.store(w[10], std::sync::atomic::Ordering::Relaxed);
            let data: Vec<u32> = if dir == "EE->IOP" { (0..(w[9].min(32) + 3) / 4).map(|i| bus.iop_peek32(w[1] + 4 * i)).collect() } else { vec![] };
            format!("fno {} send {} recv {:08x}/{} server {:08x} data@{:08x} {:08x?}", w[8] as i32, w[9], w[10], w[11], w[13], w[1], data)
        }
        0x8000_0008 => {
            // The client's receive buffer (SifRpcClientData: rbuf at +0x14 of the header... as
            // recorded by the last call; diagnostics only).
            let r = LAST_RECV.load(std::sync::atomic::Ordering::Relaxed);
            format!("for cid {:08x} client {:08x} server {:08x} recv[0..2] {:08x} {:08x}", w[8], w[7], w[9], bus.peek32(r), bus.peek32(r + 4))
        }
        _ => format!("{:08x?}", &w[3..8]),
    };
    eprintln!("[sifcmd] t={} {dir} {name} {detail}", bus.sched.now());
}
