# PS2-Emulator im Browser

Experimenteller PlayStation-2-Emulator in Rust, der als WebAssembly im Browser läuft.

## Ziel

- Zyklengezählter Interpreter für die Emotion Engine (R5900) mit ereignisgesteuertem Scheduler
- HLE-Kernel, der Homebrew-ELF-Dateien direkt ausführt, ohne BIOS
- Software-Rasterizer für den Graphics Synthesizer (GS)

## Voraussetzungen

- Rust mit dem Target `wasm32-unknown-unknown` (`rustup target add wasm32-unknown-unknown`)
- Node.js (für den lokalen Webserver)

## Bauen

```powershell
./build.ps1
```

## Starten

```sh
node web/serve.mjs
```

Danach http://localhost:8080 im Browser öffnen.

## Tests

```sh
cargo test
```

## Projektstruktur

| Pfad                 | Inhalt                                          |
| -------------------- | ----------------------------------------------- |
| `src/ee/`            | Emotion Engine (CPU, FPU, MMI, Disassembler)    |
| `src/bus.rs`         | Speicher- und Adressbus                         |
| `src/scheduler.rs`   | Ereignisgesteuerter Scheduler                   |
| `src/system.rs`      | Gesamtsystem, verdrahtet alle Komponenten       |
| `src/intc.rs`        | Interrupt-Controller                            |
| `src/timers.rs`      | Timer-Einheiten                                 |
| `src/dmac.rs`        | DMA-Controller                                  |
| `src/gif.rs`         | GIF (Grafikpfad zum GS)                         |
| `src/gs/`            | Graphics Synthesizer und Software-Rasterizer    |
| `src/elf.rs`         | ELF-Loader                                      |
| `src/hle.rs`         | High-Level-Emulation des Kernels                |
| `src/wasm_api.rs`    | Schnittstelle zum JavaScript-Frontend           |
| `web/`               | Browser-Frontend und Entwicklungsserver         |
| `examples/gen_demo.rs` | Erzeugt eine Demo-ELF-Datei                   |
| `src/disc/`          | Disc-Abbilder (.iso, rohe .bin), ISO-9660-Leser und -Erzeuger |
| `src/iop/cdvd.rs`    | CD/DVD-Laufwerk (N-/S-Befehle, DMA, Interrupts) |
| `src/fastboot.rs`    | Schnellstart (BIOS-Intro überspringen)          |
| `src/iop/spu2/`      | SPU2-Klangerzeugung (Stimmen, Hall, Mischer)    |
| `web/audio.js`, `web/audio-worklet.js` | Tonausgabe im Browser         |
| `examples/gen_disc.rs` | Erzeugt Test-Discs (CD, DVD, DVD-9) nach `target/discs` |

## Disc-Abbilder

Mit „Disc laden“ (oder per Drag & Drop) wird ein `.iso` (2048-Byte-Sektoren) oder ein rohes
`.bin` mit einer Datenspur (2352 Bytes) eingelegt. Das Abbild bleibt auf der eigenen
Festplatte und wird nur stückweise gelesen, nichts wird hochgeladen. Mit eingelegter Disc
startet das echte BIOS deren Programm (`SYSTEM.CNF`, `BOOT2`); „Schnellstart“ überspringt
Menü und Logo. CHD, CSO und mehrspurige `.cue`-Abbilder werden nicht unterstützt.

Test-Discs: `cargo run --release --example gen_disc`; nativ z. B.
`cargo run --release --example bios -- <bios.bin> 1200 --live --disc target/discs/disctest-cd.iso`.
Hinweis: Neuere BIOS-Versionen (z. B. EU/US-Slim) prüfen das Lizenzlogo der Disc und kehren
bei selbst erstellten Discs ins Browser-Menü zurück; der Schnellstart umgeht das Menü.

## Aktueller Stand / Grenzen

- ELF-Dateien laufen über den HLE-Kernel; mit BIOS-Abbild bootet das echte BIOS (auch von Disc)
- IPU (MPEG-1/2-Videodekodierung: BDEC/IDEC/VDEC/FDEC, IDCT, Farbraumwandlung, DMA-Kanäle 3/4)
  ist implementiert; Spielvideos (PSS) laufen
- Ton: SPU2 mit beiden Kernen (48 Stimmen, ADPCM, ADSR, Hall, ADMA-Streaming), Ausgabe im Browser über ein AudioWorklet; „Ton aus“ und „Lautstärke“ werden im Browser gespeichert. Der Ton startet mit dem ersten Klick oder Tastendruck auf der Seite
- Speicherkarten (im Browser gespeichert) und DualShock 2 mit Analogsticks; der BIOS-Browser
  zeigt Karte und Disc an und kann leere Karten formatieren (Layout und ECC wie beim echten
  BIOS). Die MagicGate-Kartenauthentifizierung ist nur nachgebildet (Mechacon bestätigt jeden
  Schritt, die Karte liefert Nullwerte)
- Nicht implementiert: MagicGate-Entschlüsselung (KELF)
- Keine TLB-Emulation
- Keine kommerziellen Spiele lauffähig; das Projekt ist ein Entwicklungs- und Forschungsstand

## Rechtlicher Hinweis

Verwende ausschließlich Software, die du selbst erstellt hast oder zu deren Nutzung du berechtigt bist. BIOS-Abbilder und Spiele-Dumps aus eigenen Konsolen sind nicht Teil dieses Projekts und dürfen nicht weitergegeben werden.
