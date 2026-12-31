# physfx

`physfx` is a deterministic, headless, Rust-based procedural physics audio engine, CLI, MCP server, and real-time C/WebAssembly DSP library for generating game-ready sound effects from physical and physically derived acoustic models.

Rather than relying on static sample libraries or opaque generative models, `physfx` synthesizes sound effects from declarative patch graphs (`.physfx.json` or `.toml`) combining physical acoustic models, calibrated acoustic pressure buses (`Pa`), automatic plugin delay compensation (PDC), causal game-audio mastering, and closed-loop acoustic telemetry.

## Core Design Properties

- **Bit-Identical Determinism:** Core DSP crates (`physfx-core`, `physfx-physics`, `physfx-fx`) compile under `#![no_std]` (using `alloc` only during `prepare()`), route transcendental math through pure-Rust `libm`, flush subnormals deterministically in software, and isolate per-node `ChaCha8Rng` streams via BLAKE3 seed derivation. Identical patches, sample rates, and seeds produce bit-identical PCM output across native x86_64 and `wasm32-unknown-unknown`.
- **Zero-Allocation Real-Time Core:** Every DSP node and compiled graph strictly separates init-time `config` (`prepare()`) from runtime modulatable `params` (`process()`), enforcing zero heap allocations on the audio hot path via dedicated global-allocator tests. All offline passes (loudness normalization, silence trimming, loop splicing, file encoding) run strictly outside the DSP graph.
- **Physically Calibrated Signal Flow:** Physical generators and atmospheric/room propagation modules exchange acoustic pressure in Pascals (`1.0 == 1.0 Pa`, ~94 dB SPL RMS), terminating in a calibrated virtual microphone and causal mastering chain (`GameFeelMaster`) for line-level `dBFS` output.
- **Agent-First Ergonomics:** Discoverable Draft 2020-12 JSON Schemas (`physfx schema`), strict `deny_unknown_fields` validation with RFC 6901 JSON Pointers and typo suggestions, structured `--json` telemetry (phase-segmented spectra, transient-safe EBU R128 loudness, onset-aligned MR-STFT reference diff, PNG spectrograms), built-in deterministic CMA-ES parameter optimization (`physfx optimize`), and a sandboxed stdio MCP server (`physfx mcp`).

## Workspace Layout

```text
physfx/
├── crates/
│   ├── physfx-core/       # no_std DSP traits, Pa buffers, libm math, ChaCha8Rng, oversampling, expr VM
│   ├── physfx-physics/    # no_std physical models (blasts, ballistics, solids, engines, rotors, wind, arcs, bubbles)
│   ├── physfx-fx/         # no_std atmospheric propagation, indoor/outdoor reverb, spatial panner, mastering, utilities
│   ├── physfx-graph/      # Patch v2.0 schema, validator, expression compiler, DAG + PDC planner, real-time runtime
│   ├── physfx-analysis/   # EBU R128 telemetry, phase-segmented spectra, loop seam check, MR-STFT diff, PNG plots
│   ├── physfx-io/         # RIFF/WAV writer (fmt/data/smpl/bext/cue), symphonia decoder, rubato SRC, manifests
│   ├── physfx-engine/     # Shared render, offline post-processing, rayon batch/sweep, loop, optimizer, presets
│   ├── physfx-cli/        # Headless CLI binary (`physfx`)
│   ├── physfx-mcp/        # Sandboxed stdio MCP server (`rmcp` + `tokio`)
│   └── physfx-ffi/        # Real-time C99/C++11 ABI (`include/physfx.h`) and WebAssembly runtime bindings
├── presets/               # 14 canonical starter patches and physical material modal tables
├── schemas/               # Committed Draft 2020-12 JSON Schema (`patch.v2.schema.json`)
├── web/                   # Interactive 3D Firearms Cockpit Demo (WebAssembly + AudioWorklet + Three.js CAD)
└── physfx-technical-specification.md
```

## Built-In DSP Modules (23 Nodes)

| Domain | Modules |
| :--- | :--- |
| **Blasts & Ballistics** | `FriedlanderBlast`, `FirearmBlast`, `BallisticNWave`, `FireballTurbulence` |
| **Engines & Rotors** | `PistonEngine1D`, `RotorBladeBank`, `TurbineSpool` |
| **Solids & Contacts** | `ModalBank`, `ContactExciter`, `CoupledFrictionModal` |
| **Fluids, Wind & Electrical** | `AeolianWhoosh`, `ElectricArc`, `MinnaertBubbleStream` |
| **Environment & Space** | `AtmosphericPropagation`, `AcousticSpace`, `SpatialPanner` |
| **Game-Feel Mastering** | `GameFeelMaster` |
| **DSP Utilities** | `utility.Oscillator`, `utility.Noise`, `utility.Filter`, `utility.Envelope`, `utility.Waveshaper`, `utility.ControlMix` |

`FirearmBlast` synthesizes geometry-derived firearm muzzle blasts in calibrated `PressurePa` (precursor air-column shock, Friedlander uncorking shock + propellant jet turbulence, cooling quarter-wave hot-gas barrel tube resonance, live-switchable Bare/A2, Muzzle Brake lateral concussion lobe, and multi-baffle Suppressor acoustics with stateful Cold-Bore O₂ First-Round Pop + ejection-port blowback). `BallisticNWave` supports 24 overlapping voices across both supersonic Whitham Mach-cone cracks (`mach_number > 1.0`) and zero-shock Doppler-swept subsonic aerodynamic passby whizzes (`0.30..=1.0`).

## Starter Presets (14 Patches + Material Tables)

Run `physfx preset list` or `physfx preset init <name> -o patch.json` from any directory:

- **Blasts & Ballistics:** `assault_rifle_556_downrange`, `phase1_gunshot_core`, `explosion_artillery`, `friedlander_blast`
- **Engines & Rotors:** `v8_muscle_loop`, `v8_muscle_sweep`, `heli_rotor`, `jet_turbine_pass`
- **Solids & Contacts:** `steel_impact`, `brake_squeal`
- **Fluids, Wind & Electrical:** `pouring_water`, `sword_whoosh`, `lightning_strike`
- **Utilities & Materials:** `utility_synth_sweep`, `canonical_materials` (steel, aluminum, concrete, glass, wood, brass)

## Quick Start (CLI)

### Build

Requires Rust (edition 2024).

```bash
cargo build --release -p physfx-cli
```

Or run directly via Cargo (`cargo run --release -p physfx-cli -- ...`).

### Common Commands

```bash
# Discover built-in nodes and full per-node Draft 2020-12 schemas
physfx schema --list
physfx schema --node FriedlanderBlast
physfx schema --all

# Scaffold a starter patch
physfx preset init assault_rifle_556_downrange -o rifle.physfx.json

# Validate syntax, bounds, expressions, DAG acyclicity, and PDC latency
physfx validate rifle.physfx.json --json

# Render WAV + multi-stem dry/mech/tail exports + telemetry + spectrogram PNG
physfx render rifle.physfx.json -o rifle.wav \
  --stems dry,mech,tail \
  --set listener_distance_m=50 \
  --analyze \
  --plot rifle_spec.png \
  --json

# Generate randomized variations in parallel with game-engine manifest.json
physfx batch rifle.physfx.json -n 8 --out-dir ./sfx/rifle --seed 100 --manifest --json

# Render a cycle-locked, phase-coherent seamless loop with embedded WAV `smpl` chunk
physfx preset init v8_muscle_loop -o v8_loop.physfx.json
physfx loop v8_loop.physfx.json --duration 3.0 --warmup 1.0 --snap-cycles --crossfade-ms 60 \
  -o v8_loop.wav --analyze --json

# Render phase-aligned RTPC loop sweeps (for Wwise Blend Containers / FMOD RPM instruments)
physfx batch v8_loop.physfx.json --sweep rpm=1200,2400,3600,4800,6000 \
  --loop --duration 2.0 --warmup 0.8 --snap-cycles \
  --out-dir ./sfx/v8_sweep --manifest --json

# Analyze an audio file and compare against a reference recording (auto-resamples via rubato)
physfx analyze rifle.wav --reference ref_shot.wav --plot diff.png --json

# Fit patch macros/params to a reference audio file via deterministic parallel CMA-ES
physfx optimize rifle.physfx.json --reference ref_shot.wav \
  --params macros.* --budget 200 --seed 7 -o rifle_tuned.physfx.json --json
```

All patch-reading commands also accept `-` to read JSON or TOML patches from stdin.

### Standardized Exit Codes

| Code | Meaning |
| :--- | :--- |
| `0` | Success |
| `1` | General I/O, OS, or unexpected runtime error |
| `2` | Invalid CLI arguments |
| `3` | Patch schema, unknown field, bounds, or expression error (includes JSON Pointer and typo suggestion) |
| `4` | Graph topology error (cycle, missing port, port type mismatch, multi-writer `ControlRate`) |
| `5` | Numerical instability during render (`NaN`/`Inf` with offending `node_id` and `sample_index`) |
| `6` | Resource limit or sandbox policy violation |

## MCP Server (`physfx mcp`)

`physfx mcp` starts a sandboxed JSON-RPC stdio MCP server built on `rmcp` and `tokio`, exposing 8 tools: `schema`, `preset`, `validate`, `render`, `batch`, `loop`, `analyze`, and `optimize`.

```bash
physfx mcp \
  --sandbox-dir ./sfx_out \
  --allow-read-dir ./reference_audio \
  --max-duration-s 60 \
  --max-sample-rate 192000 \
  --max-batch 128 \
  --max-optimize-budget 1000
```

Security and runtime guarantees:

- All file writes are strictly confined inside `--sandbox-dir` (blocking `..` traversal, absolute escapes, and symlink escapes with Exit Code `6`).
- File reads are restricted to `--sandbox-dir` plus optional repeatable `--allow-read-dir` paths; patch tools also accept inline `patch` (JSON object), `patch_json`, or `patch_toml` inputs directly.
- Long-running `batch` and `optimize` calls stream MCP `notifications/progress` updates and honor `notifications/cancelled`.
- `render`, `loop`, and `analyze` optionally attach base64 PNG waveform/spectrogram (and 3-panel reference diff) images (`image/png`) for multimodal agents.

## Real-Time C-ABI & WebAssembly Runtime (`physfx-ffi`)

`physfx-ffi` packages the lean real-time runtime (`physfx-core`, `physfx-physics`, `physfx-fx`, `physfx-graph`) without offline I/O, analysis, `rayon`, or `tokio` for embedding in Godot, Unity, Unreal, Wwise/FMOD plugins, C/C++ engines, and web browsers.

- **C99 / C++11 Header:** [`crates/physfx-ffi/include/physfx.h`](crates/physfx-ffi/include/physfx.h)
- **Native Build:** `cargo build -p physfx-ffi --release` (produces `libphysfx_ffi.{a,so,dylib,dll}`)
- **Standalone WebAssembly Build (zero JS dependencies):**
  ```bash
  rustup target add wasm32-unknown-unknown
  cargo build -p physfx-ffi --target wasm32-unknown-unknown --release
  ```
- **WebAssembly with `wasm-bindgen` JS/TS Bindings:**
  ```bash
  cargo build -p physfx-ffi --target wasm32-unknown-unknown --features wasm --release
  ```

See [`crates/physfx-ffi/README.md`](crates/physfx-ffi/README.md) for C-ABI real-time contracts and `AudioWorkletProcessor` integration details.

## Interactive 3D Firearms Cockpit Demo (WebAssembly)

Try the live GitHub Pages demo at **[https://hazelnutcloud.github.io/physfx/](https://hazelnutcloud.github.io/physfx/)**.

The [`web/`](web/) directory contains a zero-sample, real-time procedural 6-firearm showcase running `physfx_ffi.wasm` inside a WebAudio `AudioWorkletProcessor` paired with interactive Three.js Tactical CAD 3D holograms (`web/firearms/<id>/model.glb`, reproducibly authored via Blender/Baku in `build_<id>.js`):

- **Complete 6-Firearm Articulated 3D Arsenal:**
  - **M4A1** (`5.56×45mm NATO`) — Direct impingement closed-bolt (`SAFE`/`SEMI`/`BURST`/`AUTO`), rotating BCG, helical buffer spring twang, STANAG 30+1, A2 / Muzzle Brake / 7-baffle Suppressor.
  - **G19** (`9×19mm Parabellum`) — Striker-fired short-recoil pistol (`SAFE`/`SEMI`), reciprocating slide with RMR optic, Browning tilting barrel, 15+1 mag, Bare Crown / Pistol Comp / 9mm Suppressor.
  - **M870** (`12 Gauge`) — Manual pump-action shotgun (`SAFE`/`PUMP`), twin action bars, interruptible shell-by-shell 6+1 tubular reload, red 12ga shotshells, Cylinder Bore / Breacher Brake / Salvo-12.
  - **AKM** (`7.62×39mm Soviet`) — Long-stroke gas piston (`SAFE`/`AUTO`/`SEMI`), translucent ribbed stamped dust cover, rock-and-lock curved 30-rd steel magazine, Slant Comp / Fighter Dual Brake / PBS-1 Suppressor.
  - **M82A1** (`.50 BMG / 12.7×99mm`) — Heavy short-recoil anti-materiel rifle (`SAFE`/`SEMI`), reciprocating 29" fluted barrel, 10+1 steel box mag, sniper scope, Bare Crown / Arrowhead Tank Brake / QDL .50 9-baffle Suppressor.
  - **M134D** (`7.62×51mm NATO`) — 6-barrel electric rotary minigun (`SAFE`/`2000`/`4000` RPM), open-bolt motor spin-up & inertia coast-down, 500-rd belt box, Flash Cage / Muzzle Clamp / Rotary Shroud.
- **Full Weapon Simulation & Mechanical Foley:** 5 per-weapon camera presets (`3/4 TAC`, `SIDE`, `EJECTION PORT`, `MUZZLE`, `SHOOTER POV`), press-and-hold firing (`Space`), empty/tactical/tube/belt reloads (`R`), manual `RACK` / `PUMP` / `SPIN TEST` (`C`), `BOLT REL` / `SLIDE REL`, and `MAG EJECT` foley, plus live peak dB SPL, oscilloscope, ballistic crack-to-blast `Δt`, rotary spin-up bar, and stateful suppressor O₂ Cold-Bore First-Round Pop (`PURGE`) telemetry.
- **Live Acoustic Spaces & Ballistic Tuning (`T`):** Click-free dual-instance crossfading across 5 acoustic environments (`Indoor Range`, `Open Valley`, `Urban Canyon`, `Forest`, `Concrete Tunnel`) and 4 brass floor surfaces (`Concrete`, `Wood`, `Steel`, `Dirt`), plus zero-recompile live RTPC modulation for 3 listener perspectives (`Shooter POV`, `Bystander / Side`, `Downrange Flyby`), per-weapon ammo loads, Mach velocity, barrel length, cyclic RPM, action mechanics, listener distance, RT60 scale, mic overload, cinematic sub-punch, 5-stem audition (`BLAST`, `MECH`, `CRACK`, `SHELLS`, `TAIL`), and shareable URL hash state (`#w=<id>&...`).
- **Data-Driven Arsenal Layout:** Driven by [`web/firearms/manifest.json`](web/firearms/manifest.json) and per-firearm `profile.json` + `patch-template.json` + `model.glb` bundles.

```bash
# Build CLI (for patch template validation) and compile web/assets/physfx_ffi.wasm
cargo build --release -p physfx-cli
./web/build.sh

# Serve locally
python3 -m http.server -d web 8080
```

Open `http://localhost:8080` in a modern browser.

## Testing & Verification

```bash
# Strict lint check across native workspace and wasm32 target
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy -p physfx-ffi --target wasm32-unknown-unknown --all-features -- -D warnings

# Build native & wasm32 FFI artifacts and run full workspace test suite
cargo build -p physfx-ffi
cargo build -p physfx-ffi --target wasm32-unknown-unknown
PHYSFX_REQUIRE_WASM_TEST=1 cargo test --workspace --all-features
```

Test coverage includes:

- Determinism and golden checksum verification (including cross-ISA bit-identity between native x86_64 Rust, linked C99 binary, and Node.js `wasm32-unknown-unknown` execution)
- Dedicated zero-allocation global-allocator guards across all 23 built-in nodes and all real-time C-ABI hot paths
- 60-second passivity and stability tests for recursive resonators, friction-modal coupling, FDNs, and 1D waveguide engines
- Physical acoustic invariant tests (Hopkinson-Cranz yield scaling, FirearmBlast barrel/muzzle-device/suppressor FRP scaling, Mach-cone arrival lead & subsonic passby whiz, ISO 9613-1 air absorption, Strouhal scaling, Minnaert inverse-radius law)
- Schema drift tests against committed `schemas/patch.v2.schema.json` and full Exit Code `0`–`6` matrix
- In-process `rmcp` and piped `physfx mcp` subprocess E2E tests (sandbox confinement, symlink escape defense, PNG image attachments, progress notifications, cancellation)

## License

Dual-licensed under `MIT OR Apache-2.0`.
