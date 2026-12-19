//! SPU2 sample generation tests (ADPCM, envelopes, interpolation, voices, IRQ, DMA, ADMA,
//! determinism).

use super::adpcm::{self, FLAG_END, FLAG_REPEAT, FLAG_START};
use super::envelope::{step_params, Adsr, Phase, Stepper, Sweep};
use super::mixer::EE_CYCLES_PER_SAMPLE;
use super::*;
use crate::iop::dma;
use crate::scheduler::Event;

const SPU: u32 = 0x1F90_0000;

fn w(bus: &mut Bus, off: u32, val: u16) {
    write16(bus, SPU + off, val);
}
fn r(bus: &mut Bus, off: u32) -> u16 {
    read16(bus, SPU + off)
}
fn put(bus: &mut Bus, hw_addr: u32, bytes: &[u8]) {
    let a = hw_addr as usize * 2;
    bus.iop.spu2.sram[a..a + bytes.len()].copy_from_slice(bytes);
}

/// Generate `n` more samples (and dispatch IOP DMA completions that became due).
fn run(bus: &mut Bus, n: u64) {
    let t = (bus.iop.spu2.mix.samples + n) * EE_CYCLES_PER_SAMPLE;
    run_until(bus, t);
    bus.sched.set_now(bus.sched.now().max(t));
    while let Some((_, ev)) = bus.sched.pop_due() {
        if let Event::IopDma(c) = ev {
            dma::on_event(bus, c);
        }
    }
}

/// Best filter / shift per block for `samples` (multiple of 28), flags per block from `flag`.
fn encode(samples: &[i16], flag: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    let blocks = samples.len() / 28;
    let mut out = Vec::new();
    let mut hist = [0i32; 2];
    for b in 0..blocks {
        let s: [i16; 28] = samples[b * 28..b * 28 + 28].try_into().unwrap();
        let mut best: Option<(i64, [u8; 16], [i32; 2])> = None;
        for f in 0..5 {
            for sh in 0..=12 {
                let mut h = hist;
                let blk = adpcm::encode(&s, f, sh, flag(b, blocks), &mut h);
                let mut hd = hist;
                let mut dec = [0i16; 28];
                adpcm::decode(&blk, &mut hd, &mut dec);
                let e: i64 = dec.iter().zip(&s).map(|(a, b)| ((*a as i64) - (*b as i64)).pow(2)).sum();
                if best.as_ref().is_none_or(|x| e < x.0) {
                    best = Some((e, blk, h));
                }
            }
        }
        let (_, blk, h) = best.unwrap();
        hist = h;
        out.extend_from_slice(&blk);
    }
    out
}

fn sine(n: usize, period: f64, amp: f64) -> Vec<i16> {
    (0..n).map(|i| (amp * (2.0 * std::f64::consts::PI * i as f64 / period).sin()).round() as i16).collect()
}

#[test]
fn adpcm_block_decode_filters_shift_clamp() {
    let mut out = [0i16; 28];
    // Filter 0, shift 0: raw nibbles << 12, low nibble first.
    let mut b = [0u8; 16];
    b[2] = 0x21;
    b[3] = 0x8F; // -1, -8
    b[1] = FLAG_END | FLAG_REPEAT;
    let mut h = [0; 2];
    assert_eq!(adpcm::decode(&b, &mut h, &mut out), 3);
    assert_eq!(&out[..4], &[4096, 8192, -4096, -32768]);
    // Filter 1 (60/64), shift 12: residual = nibble; prediction from history.
    let mut b = [0u8; 16];
    b[0] = 0x1C;
    let mut h = [1000, 0];
    adpcm::decode(&b, &mut h, &mut out);
    assert_eq!(&out[..2], &[938, 879]); // (1000*60+32)>>6, (938*60+32)>>6
    // Filter 2 (115, -52) with history (100, 50) and residual -1.
    let mut b = [0u8; 16];
    b[0] = 0x2C;
    b[2] = 0x0F;
    let mut h = [100, 50];
    adpcm::decode(&b, &mut h, &mut out);
    assert_eq!(out[0], ((100 * 115 - 50 * 52 + 32) >> 6) - 1);
    // Shift 13..15 acts like 9.
    let mut b = [0u8; 16];
    b[0] = 0x0D;
    b[2] = 0x01;
    let mut h = [0; 2];
    adpcm::decode(&b, &mut h, &mut out);
    assert_eq!(out[0], 4096 >> 9);
    // Saturation: filter 4 with a full-scale history.
    let mut b = [0u8; 16];
    b[0] = 0x40;
    b[2] = 0x07;
    let mut h = [32767, 32767];
    adpcm::decode(&b, &mut h, &mut out);
    assert_eq!(out[0], 32767);
    // The greedy encoder + decoder reproduce a sine closely.
    let s = sine(28 * 20, 50.0, 12000.0);
    let enc = encode(&s, |_, _| 0);
    let mut h = [0; 2];
    let mut err = 0f64;
    let mut sig = 0f64;
    for (k, blk) in enc.chunks(16).enumerate() {
        adpcm::decode(blk, &mut h, &mut out);
        for i in 0..28 {
            err += ((out[i] - s[k * 28 + i]) as f64).powi(2);
            sig += (s[k * 28 + i] as f64).powi(2);
        }
    }
    assert!(10.0 * (sig / err).log10() > 40.0, "ADPCM round trip SNR");
}

/// Envelope reference written straight from the documented rule (independent of
/// `step_params`), one level per sample.
fn reference_curve(rate: u32, dec: bool, exp: bool, mut level: i32, n: usize) -> Vec<i32> {
    let mut out = Vec::new();
    let mut waited = 0u32;
    for _ in 0..n {
        let shift = rate >> 2;
        let mut step: i32 = if dec { -8 + (rate & 3) as i32 } else { 7 - (rate & 3) as i32 };
        let mut wait = 1u32;
        if shift > 11 {
            wait = 1 << (shift - 11);
        } else {
            step *= 1 << (11 - shift);
        }
        if exp && !dec && level > 0x6000 {
            wait *= 4;
        }
        if exp && dec {
            step = (step * level) >> 15;
        }
        waited += 1;
        if waited >= wait {
            waited = 0;
            level = (level + step).clamp(0, 0x7FFF);
        }
        out.push(level);
    }
    out
}

#[test]
fn adsr_curves_match_documented_algorithm() {
    // Hand-computed anchors.
    assert_eq!(step_params(0x28, false, false, 0), (1, 14));
    assert_eq!(step_params(0x40, true, false, 0x7FFF), (32, -8));
    let mut s = Stepper::default();
    let mut l = 0x7FFF;
    let mut seq = Vec::new();
    for _ in 0..3 {
        l = s.tick(l, 0, true, true);
        seq.push(l);
    }
    assert_eq!(seq, [16383, 8191, 4095], "exponential decrease at rate 0 halves");
    for (rate, dec, exp, start) in [
        (0x28, false, false, 0),
        (0x30, false, true, 0),
        (0x0B, false, true, 0x5000),
        (0x40, true, false, 0x7FFF),
        (0x2D, true, true, 0x7FFF),
        (0x55, true, true, 0x7000),
        (0x6E, false, false, 0x100),
    ] {
        let want = reference_curve(rate, dec, exp, start, 20_000);
        let mut st = Stepper::default();
        let mut l = start;
        let got: Vec<i32> = (0..20_000)
            .map(|_| {
                l = st.tick(l, rate, dec, exp);
                l
            })
            .collect();
        assert_eq!(got, want, "rate {rate:#x} dec {dec} exp {exp}");
    }
    // Exponential increase is 4x slower above 0x6000.
    let c = reference_curve(0x0B, false, true, 0x5FF0, 40);
    assert!(c[0] > 0x6000 && c[3] == c[0] && c[4] > c[0]);
    // Full ADSR: linear attack 0x28 (14/sample) reaches 0x7FFF after 2341 samples, decays
    // exponentially to the sustain level (8 -> 0x4800), sustains, releases linearly to 0.
    let adsr1: u16 = 0x2800 | (0x5 << 4) | 0x8;
    let adsr2: u16 = (0x7F << 6) | 0x0D; // sustain holds, release shift 13 (rate 52)
    let mut a = Adsr::default();
    a.key_on();
    let mut n = 0;
    while a.phase == Phase::Attack {
        a.tick(adsr1, adsr2);
        n += 1;
    }
    assert_eq!(n, 2341);
    assert_eq!(a.level, 0x7FFF);
    while a.phase == Phase::Decay {
        a.tick(adsr1, adsr2);
    }
    assert!(a.level <= 0x4800 && a.level > 0x4000, "{:#x}", a.level);
    let held = a.level;
    for _ in 0..1000 {
        a.tick(adsr1, adsr2);
    }
    assert_eq!(a.level, held);
    a.key_off();
    let want = reference_curve(52, true, false, held, 200);
    for (i, w) in want.iter().enumerate() {
        assert_eq!(a.tick(adsr1, adsr2), *w, "release sample {i}");
    }
    // Volume sweep: linear increase, then fixed volume.
    let mut v = Sweep::default();
    v.write(0x8000 | 0x28);
    for _ in 0..100 {
        v.tick(0x8000 | 0x28);
    }
    assert_eq!(v.level, 1400);
    assert_eq!(v.tick(0x3FFF), 0x7FFE);
    assert_eq!(v.tick(0x4000), -0x8000);
}

#[test]
fn gauss_table_properties() {
    let g = gauss::table();
    for j in 1..512 {
        assert!(g[j] >= g[j - 1], "monotonic at {j}");
    }
    for i in 0..256 {
        let taps = [g[0xFF - i], g[0x1FF - i], g[0x100 + i], g[i]];
        let sum: i32 = taps.iter().sum();
        assert!((0x7F00..=0x8000).contains(&sum), "phase {i}: sum {sum:#x}");
        // Mirror symmetry between phase i and 255 - i.
        let m = 255 - i;
        assert_eq!(taps, [g[m], g[0x100 + m], g[0x1FF - m], g[0xFF - m]]);
    }
    // Phase 0: centre tap ~0.70, neighbours ~0.15, outer tap tiny.
    assert!((0x5800..0x5C00).contains(&g[0x1FF]), "{:#x}", g[0x1FF]);
    assert!((0x1100..0x1500).contains(&g[0x100]), "{:#x}", g[0x100]);
    assert!(g[0] < 0x80);
    // A constant input stays (almost) constant at every phase.
    for p in 0..256 {
        let y = gauss::interpolate(g, &[10000; 4], p);
        assert!((9900..=10000).contains(&y), "phase {p}: {y}");
    }
}

/// Core 0 voice `v` with tone data at `ssa`, fast attack, sustain hold.
fn setup_voice(bus: &mut Bus, v: u32, ssa: u32, pitch: u16) {
    let vb = v * 0x10;
    w(bus, vb, 0x3FFF);
    w(bus, vb + 2, 0x3FFF);
    w(bus, vb + 4, pitch);
    w(bus, vb + 6, 0x00FF);
    w(bus, vb + 8, (0x7F << 6) | 0x10);
    let va = 0x1C0 + v * 0xC;
    w(bus, va, (ssa >> 16) as u16);
    w(bus, va + 2, ssa as u16);
}

fn three_blocks(last: u8) -> Vec<u8> {
    let s = sine(84, 28.0, 8000.0);
    encode(&s, |b, _| match b {
        0 => FLAG_START,
        2 => last,
        _ => 0,
    })
}

#[test]
fn voice_loop_key_on_off_endx_envx() {
    let mut bus = Bus::new();
    put(&mut bus, 0x5000, &three_blocks(FLAG_END | FLAG_REPEAT));
    setup_voice(&mut bus, 0, 0x5000, 0x1000);
    w(&mut bus, 0x340, 0xFFFF);
    w(&mut bus, 0x1A0, 1);
    run(&mut bus, 83);
    assert_eq!(r(&mut bus, 0x340), 0, "no loop end yet");
    assert_eq!(r(&mut bus, 0x00A), 0x7FFF, "ENVX after a 3-sample attack");
    run(&mut bus, 1);
    assert_eq!(r(&mut bus, 0x340), 1, "ENDX after 3 blocks");
    assert_eq!((r(&mut bus, 0x1C4), r(&mut bus, 0x1C6)), (0, 0x5000), "LSAX from the start flag");
    assert_eq!(r(&mut bus, 0x1CA), 0x5000, "NAX back at the loop start");
    // ENDX write clears; the loop keeps playing and ends again after 84 samples.
    w(&mut bus, 0x340, 0);
    assert_eq!(r(&mut bus, 0x340), 0);
    run(&mut bus, 84);
    assert_eq!(r(&mut bus, 0x340), 1);
    // A manually written LSAX (after key-on) wins over the start flag.
    w(&mut bus, 0x1C6, 0x5008);
    run(&mut bus, 84);
    assert_eq!(r(&mut bus, 0x1C6), 0x5008);
    // Key off: release (shift 16 = rate 64: -8 every 32 samples... use the level drop).
    let before = r(&mut bus, 0x00A);
    w(&mut bus, 0x1A4, 1);
    run(&mut bus, 64);
    assert!(r(&mut bus, 0x00A) < before);
    // End without repeat: silence, ENDX, voice stops.
    let mut bus = Bus::new();
    put(&mut bus, 0x5000, &three_blocks(FLAG_END));
    setup_voice(&mut bus, 3, 0x5000, 0x1000);
    w(&mut bus, 0x1A0, 8);
    run(&mut bus, 40);
    assert_eq!(r(&mut bus, 0x03A), 0x7FFF);
    run(&mut bus, 44);
    assert_eq!(r(&mut bus, 0x340), 8);
    assert_eq!(r(&mut bus, 0x03A), 0);
    assert!(!bus.iop.spu2.mix.cores[0].voices[3].active);
    // Key on clears the voice's ENDX bit.
    w(&mut bus, 0x1A0, 8);
    run(&mut bus, 1);
    assert_eq!(r(&mut bus, 0x340), 0);
}

/// Pitch 0x1000 plays one ADPCM sample per output sample, 0x800 half speed: a 28-sample
/// period tone comes out at 48000/28 Hz resp. half that (checked by zero crossings).
#[test]
fn known_tone_through_the_mixer() {
    let mut bus = Bus::new();
    let s = sine(28 * 64, 28.0 * 4.0, 10000.0);
    put(&mut bus, 0x6000, &encode(&s, |b, n| if b == 0 { FLAG_START } else if b == n - 1 { FLAG_END | FLAG_REPEAT } else { 0 }));
    for pitch in [0x1000u16, 0x800] {
        let mut b = Bus::new();
        b.iop.spu2.sram.copy_from_slice(&bus.iop.spu2.sram);
        setup_voice(&mut b, 5, 0x6000, pitch);
        w(&mut b, 0x188, 1 << 5); // VMIXL0
        w(&mut b, 0x190, 1 << 5); // VMIXR0
        w(&mut b, 0x198, 0xC00); // core 0: voices dry
        w(&mut b, 0x760, 0x3FFF); // core 0 MVOL
        w(&mut b, 0x762, 0x3FFF);
        w(&mut b, 0x400 + 0x198, 0x00C); // core 1: external input dry
        w(&mut b, 0x790, 0x7FFF); // core 1 AVOL
        w(&mut b, 0x792, 0x7FFF);
        w(&mut b, 0x788, 0x3FFF); // core 1 MVOL
        w(&mut b, 0x78A, 0x3FFF);
        b.iop.spu2.mix.audio.enabled = true;
        w(&mut b, 0x1A0, 1 << 5);
        run(&mut b, 4800);
        let a = &mut b.iop.spu2.mix.audio;
        let n = a.take(usize::MAX);
        let l: Vec<i16> = a.staging.iter().step_by(2).copied().collect();
        assert_eq!(n, 4800);
        let tail = &l[400..];
        let peak = tail.iter().map(|x| x.unsigned_abs()).max().unwrap();
        // 10000 * voice vol 0x7FFE * MVOL * AVOL * MVOL ~= 10000 * 0.99997^4.
        assert!((9700..=10300).contains(&peak), "peak {peak}");
        let rms = (tail.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / tail.len() as f64).sqrt();
        assert!((rms - 7071.0).abs() < 7071.0 * 0.02, "rms {rms}");
        let crossings = tail.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
        let freq = crossings as f64 / 2.0 / (tail.len() as f64 / 48000.0);
        let want = 48000.0 / 112.0 * pitch as f64 / 4096.0;
        assert!((freq - want).abs() < want * 0.02, "pitch {pitch:#x}: {freq} Hz, want {want}");
        assert_eq!(a.staging.len(), 9600);
    }
}

#[test]
fn irq_address_hit_by_voice_fetch() {
    let mut bus = Bus::new();
    put(&mut bus, 0x5000, &three_blocks(FLAG_END | FLAG_REPEAT));
    setup_voice(&mut bus, 0, 0x5000, 0x1000);
    // IRQA inside block 1 on core 1 (the watch is global), IRQ enabled on core 1.
    w(&mut bus, 0x400 + 0x19C, 0);
    w(&mut bus, 0x400 + 0x19E, 0x500B);
    w(&mut bus, 0x400 + 0x19A, 0x8040);
    w(&mut bus, 0x1A0, 1);
    run(&mut bus, 27);
    assert_eq!(bus.iop.intc.stat & (1 << INT_SPU2), 0);
    run(&mut bus, 1);
    assert_ne!(bus.iop.intc.stat & (1 << INT_SPU2), 0, "IRQ when block 1 is fetched");
    assert_ne!(r(&mut bus, 0x744) & STATX_IRQ, 0);
    assert_eq!(r(&mut bus, 0x344) & STATX_IRQ, 0);
    assert_eq!(r(&mut bus, 0x7C2), 8, "SPDIF_IRQINFO: core 1");
    // Latched: the next loop raises nothing new; clearing ATTR bit 6 acknowledges.
    bus.iop.intc.stat = 0;
    run(&mut bus, 84);
    assert_eq!(bus.iop.intc.stat, 0);
    w(&mut bus, 0x400 + 0x19A, 0x8000);
    assert_eq!(r(&mut bus, 0x7C2), 0);
    assert_eq!(r(&mut bus, 0x744) & STATX_IRQ, 0);
    w(&mut bus, 0x400 + 0x19A, 0x8040);
    run(&mut bus, 84);
    assert_ne!(bus.iop.intc.stat & (1 << INT_SPU2), 0);
}

/// IOP DMA channel 4: RAM -> SPU2 at TSA, then SPU2 -> RAM, through the DMA registers.
#[test]
fn dma_write_read_round_trip() {
    let mut bus = Bus::new();
    bus.iop_write32(0x1F80_10F0, 8 << 16); // DPCR: ch4 enable
    let data: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();
    bus.iop.ram[0x10000..0x10100].copy_from_slice(&data);
    w(&mut bus, 0x1A8, 0);
    w(&mut bus, 0x1AA, 0x3000);
    bus.iop_write32(0x1F80_10C0, 0x10000);
    bus.iop_write32(0x1F80_10C4, (4 << 16) | 16);
    bus.iop_write32(0x1F80_10C8, 0x0100_0201);
    run(&mut bus, 4);
    assert_eq!(bus.iop_read32(0x1F80_10C8) & (1 << 24), 0, "completed");
    assert_eq!(&bus.iop.spu2.sram[0x6000..0x6100], &data[..]);
    w(&mut bus, 0x1AA, 0x3000);
    bus.iop_write32(0x1F80_10C0, 0x20000);
    bus.iop_write32(0x1F80_10C4, (4 << 16) | 16);
    bus.iop_write32(0x1F80_10C8, 0x0100_0200);
    run(&mut bus, 4);
    assert_eq!(&bus.iop.ram[0x20000..0x20100], &data[..]);
    assert_eq!(r(&mut bus, 0x1AA), 0x3080, "TSA advanced");
}

/// ADMA on core 0: four 0x400-byte blocks (L then R halves). Two go into the input area at
/// once, the others as playback frees halves; the DMA completes when the last block is in.
#[test]
fn adma_block_streaming() {
    let mut bus = Bus::new();
    bus.iop_write32(0x1F80_10F0, 8 << 16);
    for k in 0..4usize {
        for i in 0..256usize {
            let o = 0x10000 + k * 0x400 + i * 2;
            bus.iop.ram[o..o + 2].copy_from_slice(&(1000 * (k as i16 + 1)).to_le_bytes());
            bus.iop.ram[o + 0x200..o + 0x202].copy_from_slice(&(-1000 * (k as i16 + 1)).to_le_bytes());
        }
    }
    w(&mut bus, 0x198, 0x0C0); // core 0: input dry
    w(&mut bus, 0x76C, 0x7FFF); // BVOL
    w(&mut bus, 0x76E, 0x7FFF);
    w(&mut bus, 0x760, 0x3FFF);
    w(&mut bus, 0x762, 0x3FFF);
    w(&mut bus, 0x400 + 0x198, 0x00C);
    w(&mut bus, 0x790, 0x7FFF);
    w(&mut bus, 0x792, 0x7FFF);
    w(&mut bus, 0x788, 0x3FFF);
    w(&mut bus, 0x78A, 0x3FFF);
    w(&mut bus, 0x1B0, 1); // ADMAS core 0
    bus.iop.spu2.mix.audio.enabled = true;
    bus.iop_write32(0x1F80_10C0, 0x10000);
    bus.iop_write32(0x1F80_10C4, (4 << 16) | 0x100);
    bus.iop_write32(0x1F80_10C8, 0x0100_0201);
    assert_eq!(bus.iop.spu2.mix.cores[0].adma.queued(), 0x800, "two blocks wait");
    run(&mut bus, 300);
    assert_ne!(bus.iop_read32(0x1F80_10C8) & (1 << 24), 0, "still streaming");
    run(&mut bus, 211);
    assert_ne!(bus.iop_read32(0x1F80_10C8) & (1 << 24), 0);
    run(&mut bus, 2);
    assert_eq!(bus.iop_read32(0x1F80_10C8) & (1 << 24), 0, "done after the 4th block went in");
    run(&mut bus, 1024 - 513);
    let a = &mut bus.iop.spu2.mix.audio;
    a.take(usize::MAX);
    let s = &a.staging;
    for (k, want) in [(0usize, 1000i32), (1, 2000), (2, 3000), (3, 4000)] {
        let (l, rr) = (s[(k * 256 + 100) * 2] as i32, s[(k * 256 + 100) * 2 + 1] as i32);
        assert!((l - want).abs() < want / 100 + 5 && (rr + want).abs() < want / 100 + 5, "block {k}: {l} {rr}");
    }
    assert_eq!(bus.iop.spu2.mix.cores[0].adma.blocks, 4);
}

/// Same guest (an IOP program that programs voices, noise and reverb) in every EE mode: the
/// sample stream must be bit-identical.
#[test]
fn audio_is_identical_in_step_and_block_modes() {
    use crate::system::{EeMode, System};
    let tone = sine(28 * 32, 56.0, 9000.0);
    let data = encode(&tone, |b, n| if b == 0 { FLAG_START } else if b == n - 1 { FLAG_END | FLAG_REPEAT } else { 0 });
    // IOP program: t0 = SPU2 base; (offset, value) register writes, delays in between.
    let (t0, t1, t2) = (8u32, 9u32, 10u32);
    let lui = |rt: u32, v: u32| (0x0F << 26) | (rt << 16) | (v & 0xFFFF);
    let ori = |rt: u32, rs: u32, v: u32| (0x0D << 26) | (rs << 21) | (rt << 16) | (v & 0xFFFF);
    let sh = |rt: u32, off: u32, base: u32| (0x29 << 26) | (base << 21) | (rt << 16) | (off & 0xFFFF);
    let mut prog = vec![lui(t0, 0xBF90)];
    let wr = |p: &mut Vec<u32>, off: u32, v: u16| {
        p.push(ori(t1, 0, v as u32));
        p.push(sh(t1, off, t0));
    };
    let delay = |p: &mut Vec<u32>, n: u32| {
        p.push(lui(t2, n >> 16));
        p.push(ori(t2, t2, n));
        p.push((0x09 << 26) | (t2 << 21) | (t2 << 16) | 0xFFFF); // addiu t2, t2, -1
        p.push((0x05 << 26) | (t2 << 21) | 0xFFFE); // bne t2, zero, back to the addiu
        p.push(0);
    };
    for (off, v) in [
        (0x000, 0x3FFF), (0x002, 0x2000), (0x004, 0x0800), (0x006, 0x280F), (0x008, 0x1FCA),
        (0x1C0, 0), (0x1C2, 0x5000),
        (0x010, 0x2000), (0x012, 0x3FFF), (0x014, 0x1000), (0x016, 0x000F), (0x018, 0x1FC6),
        (0x1CC, 0), (0x1CE, 0x5000),
        (0x188, 3), (0x190, 3), (0x18C, 1), (0x194, 2), (0x198, 0xF00),
        (0x760, 0x3FFF), (0x762, 0x3FFF), (0x764, 0x3000), (0x766, 0x3000),
        (0x2E0, 1), (0x2E2, 0), (0x33C, 1),
        (0x2E6, 0x80), (0x2EA, 0x60), (0x2EE, 0x1000), (0x2F2, 0x0F00), (0x2F6, 0x0C00), (0x2FA, 0x0B00),
        (0x306, 0x0E00), (0x30A, 0x0D00), (0x30E, 0x2000), (0x312, 0x1F00), (0x32E, 0x3000), (0x332, 0x2F00),
        (0x336, 0x2800), (0x33A, 0x2700), (0x31E, 0x1800), (0x322, 0x1700),
        (0x774, 0x7000), (0x776, 0x4000), (0x77C, 0x3000), (0x77E, 0x6000), (0x780, 0x5000), (0x782, 0x4000),
        (0x784, 0x6000), (0x786, 0x6000), (0x19A, 0xC080),
        (0x400 + 0x198, 0x00C), (0x790, 0x7FFF), (0x792, 0x7FFF), (0x788, 0x3FFF), (0x78A, 0x3FFF),
        (0x1A0, 1),
    ] {
        wr(&mut prog, off, v);
    }
    delay(&mut prog, 30_000);
    wr(&mut prog, 0x004, 0x1800);
    wr(&mut prog, 0x184, 2); // voice 1 plays noise
    wr(&mut prog, 0x1A0, 2);
    delay(&mut prog, 40_000);
    wr(&mut prog, 0x180, 2); // pitch modulation of voice 1 by voice 0
    wr(&mut prog, 0x184, 0);
    wr(&mut prog, 0x1A0, 2);
    delay(&mut prog, 50_000);
    wr(&mut prog, 0x1A4, 3);
    let here = 0x1000 + 4 * prog.len() as u32;
    prog.push((2 << 26) | ((here >> 2) & 0x03FF_FFFF)); // j self
    prog.push(0);
    let mut results = Vec::new();
    for mode in [EeMode::Step, EeMode::BlockExact, EeMode::Block] {
        let mut sys = System::new();
        sys.bus.mmu.install_flat();
        sys.ee_mode = mode;
        sys.iop_enabled = true;
        sys.bus.write32(0x8000_1000, (2 << 26) | ((0x8000_1000u32 >> 2) & 0x03FF_FFFF));
        sys.bus.write32(0x8000_1004, 0);
        sys.ee.set_pc(0x8000_1000);
        sys.ee.cop0[12] = 0;
        for (k, op) in prog.iter().enumerate() {
            sys.bus.iop.ram[0x1000 + 4 * k..0x1004 + 4 * k].copy_from_slice(&op.to_le_bytes());
        }
        sys.iop.pc = 0x1000;
        sys.iop.next_pc = 0x1004;
        put(&mut sys.bus, 0x5000, &data);
        sys.bus.iop.spu2.mix.audio.enabled = true;
        let mut peak = 0;
        for _ in 0..12 {
            sys.run_frame();
            let a = &mut sys.bus.iop.spu2.mix.audio;
            a.take(usize::MAX);
            peak = a.staging.iter().fold(peak, |p, x| p.max(x.unsigned_abs()));
        }
        let m = &sys.bus.iop.spu2.mix;
        assert!(peak > 2000, "{mode:?}: audible ({peak})");
        assert_eq!(m.cores[0].keyons, 3, "{mode:?}");
        results.push((mode, m.samples, m.hash));
    }
    for (mode, n, h) in &results[1..] {
        assert_eq!((*n, *h), (results[0].1, results[0].2), "{mode:?} vs Step");
    }
}
