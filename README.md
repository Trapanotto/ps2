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

## Aktueller Stand / Grenzen

- Kein BIOS-Boot: Programme werden über den HLE-Kernel direkt gestartet
- Nicht implementiert: IOP, SPU2, VU0, VU1, IPU, CDVD
- Keine TLB-Emulation
- Keine kommerziellen Spiele lauffähig; das Projekt ist ein Entwicklungs- und Forschungsstand

## Rechtlicher Hinweis

Verwende ausschließlich Software, die du selbst erstellt hast oder zu deren Nutzung du berechtigt bist. BIOS-Abbilder und Spiele-Dumps aus eigenen Konsolen sind nicht Teil dieses Projekts und dürfen nicht weitergegeben werden.
