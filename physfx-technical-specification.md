# Technical Specification: `physfx` — Agent-First Procedural Physics Audio Engine (v2.0)

## 1. Overview & Design Goals

`physfx` is a deterministic, headless, Rust-based CLI, MCP server, and DSP library for generating game-ready sound effects from physical and physically derived acoustic models.

### Core Design Principles

1. **Agent-First Ergonomics:** Every capability is discoverable via JSON Schema (`physfx schema --list` for a compact catalog and `physfx schema --node <Name>` for full details), driven by strict declarative patch files (`deny_unknown_fields`), and paired with structured JSON stdout containing phase-segmented acoustic diagnostics, actionable JSON Pointer errors, optional visual spectrogram exports (`--plot`), and built-in numerical fitting (`physfx optimize`).
2. **Explicit Two-Tier Determinism Contract:**
   * **Bit-Identical Deterministic Mode (Default):** Core DSP crates (`physfx-core`, `physfx-physics`, `physfx-fx`) compile under `#![no_std]` (using `alloc` only during `prepare()`), route **all** transcendental math (`sin`, `cos`, `exp`, `ln`, `pow`) through pure-Rust `libm` rather than host OS C `libm`, prohibit FMA contraction and unordered parallel float reductions, flush subnormals deterministically in software, and isolate per-node randomness. Given the same patch, sample rate, and seed, renders are bit-identical across OSes and CPU architectures.
   * **Cross-Platform Performance Profile (Opt-In):** If native hardware-accelerated math profiles are enabled in the future, CI still enforces strict cross-ISA numerical tolerance ($\max |\Delta| < 10^{-6}$, SNR $> 120\text{ dB}$).
3. **Offline-First, Real-Time-Ready Core:** Every DSP node strictly separates `prepare()` (init-time structural configuration; heap allocation permitted) from `process()` (**zero heap allocations**, strictly causal, bounded latency, verified on every commit via `assert_no_alloc`). All offline two-pass operations (loudness normalization, silence trimming, loop splicing, file encoding) live strictly outside the DSP graph in `physfx-engine` and `physfx-io`, enabling Phase 4 C-ABI, Wwise/FMOD plugin, and WebAssembly export without rewriting the DSP kernel.
4. **Physically Calibrated Synthesis + Game-Feel Mastering:** Physical generators and propagation models exchange calibrated acoustic pressure (`Pa`) on internal buses, terminating in a calibrated virtual microphone and causal game-audio mastering chain (`GameFeelMaster`), with multi-stem dry/wet export tailored for Wwise, FMOD, Unreal, and Unity pipelines.

---

## 2. System Architecture & Rust Workspace Layout

Organize the repository as a modular Cargo workspace separating `#![no_std]` zero-alloc DSP kernels from graph compilation, offline analysis, audio container I/O, orchestration, and thin CLI/MCP frontends.

```text
physfx/
├── Cargo.toml
├── crates/
│   ├── physfx-core/        # #![no_std] (+alloc setup): DSP traits, Pa-calibrated buffers, libm math, ChaCha8Rng, HIIR/FIR oversamplers, smoothers, expr VM, utility DSP primitives
│   ├── physfx-physics/     # #![no_std] (+alloc setup): Blasts/ballistics, modal & coupled friction-modal, waveguides, rotors, turbines, turbulence, wind, arcs, liquid bubbles
│   ├── physfx-fx/          # #![no_std] (+alloc setup): Atmospheric propagation, indoor/outdoor reverb, spatial panner, causal GameFeelMaster
│   ├── physfx-graph/       # Patch schema (serde + schemars 1.0), strict validator, expr compiler, DAG compiler, PDC latency alignment, automation/event scheduler
│   ├── physfx-analysis/    # Acoustic telemetry (ebur128, realfft, phase-segmented spectra, skewness, loop seam click, MR-STFT reference diff, PNG plot)
│   ├── physfx-io/          # Custom RIFF/WAV writer (fmt/data/smpl/bext/cue), flacenc, Vorbis encoder, symphonia decoder + rubato SRC, manifest writer
│   ├── physfx-engine/      # Shared orchestrator: render, offline post-processing/norm/trim, rayon batch/sweeps, cycle-locked loop, CMA-ES optimizer
│   ├── physfx-cli/         # Thin CLI binary (clap) over physfx-engine, physfx-io, and physfx-analysis
│   ├── physfx-mcp/         # Optional MCP stdio server (rmcp + tokio) over physfx-engine with directory sandboxing & resource caps
│   └── physfx-ffi/         # (Phase 4) C-ABI and WebAssembly runtime bindings over physfx-core + physfx-physics + physfx-fx + physfx-graph
├── presets/                # Canonical physical material tables (steel, glass, concrete, wood) and starter patch templates
└── schemas/                # Auto-generated JSON Schema Draft 2020-12 files for patch validation and agent discovery
```

---

## 3. DSP & Physics Engine Architecture

### 3.1 Precision, Determinism, and Subnormal Control

* **Internal Physics Precision:** Run physical state integrators (modal resonators, biquad/SVF filters, 1D waveguide junctions, combustion pressure solvers, FDN feedback matrices) in **`f64`** to prevent numerical drift, limit cycles, and pole quantization instability at high Q-factors or low frequencies. Convert to **`f32`** at audio bus boundaries.
* **Deterministic Pure-Rust Math:** Forbid `std` floating-point transcendentals inside DSP crates. Route all transcendental calls through pure-Rust `libm` wrappers in `physfx-core`, compile DSP crates without implicit FMA contraction, and maintain strict sequential evaluation order for recursive state updates.
* **Deterministic Subnormal Flushing:** Decaying `f64` resonators and FDNs must flush tiny values in software (e.g., `if x.abs() < 1e-30 { 0.0 } else { x }`) rather than relying on platform-specific CPU FTZ/DAZ flags, preventing both x86 denormal CPU stalls and cross-CPU bit drift.
* **Block-Based Execution:** Process the outer signal graph in fixed blocks (default 64 samples) for cache locality and explicit width-fixed SIMD (`f64x4` modal banks).

### 3.2 Physical-Unit Bus Calibration, Port Types & Stereo Model

* **Calibrated Acoustic Pressure Buses (`Pa`):** All physical source nodes (`physfx-physics`) and environmental propagation nodes (`AtmosphericPropagation`, `AcousticSpace`) produce and consume **calibrated acoustic pressure in Pascals (`1.0 == 1.0 Pa`, ~94 dB SPL RMS)**. Because IEEE-754 `f32` spans $> 1,500\text{ dB}$ of dynamic range, internal buses never clip even for a 45 kPa (~187 dB SPL) muzzle blast.
* **Line-Level Conversion (`Pa -> dBFS`):** The calibrated virtual microphone input stage inside `GameFeelMaster` (or a standalone `VirtualMic` node) converts physical Pascals into normalized `[-1.0, 1.0]` audio using `mic_sensitivity_spl_db` (the peak SPL mapping to `0 dBFS`, e.g., `140.0 dB SPL`) and asymmetric capsule saturation. This makes relative loudness between a 45 kPa muzzle blast, a 1.5 kPa N-wave, and a subtle bolt click physically grounded rather than arbitrary.
* **Utility Primitive Calibration (`utility.*`):** Generic audio-generating utility nodes (`Oscillator`, `Noise`) expose an explicit `amplitude_pa` parameter (default `1.0 Pa`, ~94 dB SPL) so they mix directly onto calibrated `Pa` buses without magic scaling factors; `ControlRate` utilities (`Envelope`, `ControlMix`) operate on unitless control values. Schema metadata tags these nodes under `category: "utility"` so agents treat them as layering/UI/sci-fi helpers rather than substitutes for physical models.
* **Typed Ports & Fan-In Semantics:**
  * Port types: `AudioMono`, `AudioStereo`, `ControlRate`, `EventTrigger`.
  * **Audio fan-in:** Multiple connections into an `AudioMono` or `AudioStereo` input sum linearly (with per-edge `gain_db`).
  * **Mono-to-Stereo Upmixing:** Connecting `AudioMono` into `AudioStereo` applies an explicit `-3.01 dB` equal-power center pan law (or routes through `SpatialPanner` / `AcousticSpace` for true azimuth placement and stereo decorrelation—preventing accidental dual-mono renders).
  * **ControlRate fan-in:** Strictly **single-writer** (multiple edges into a `ControlRate` port fail validation with Exit Code `4`; use an explicit `ControlMix` node when combining modulators).

### 3.3 Init-Time `config` vs. Modulatable `params`

Every node strictly separates two parameter groups in the patch schema and Rust traits:

* **`config` (Structural / Init-Time):** Parameters that determine buffer sizes, topology, or memory allocation (`cylinders`, `firing_angles_deg`, `mode_count`, `blade_count`, `header_lengths_m`, `oversample_factor`, `material`). Evaluated once in `prepare()`. Cannot be driven by `automation` or `ControlRate` ports.
* **`params` (Continuous / Modulatable):** Real-time continuous parameters (`rpm`, `throttle`, `distance_m`, `damping_scale`, `gain_db`, `azimuth_deg`). Evaluated in `process()` with **zero allocations** and smoothed via per-parameter one-pole or per-block linear ramp smoothers (`smoothing_ms`) to prevent zipper noise during automation or live RTPC updates.

### 3.4 Localized Sub-Stepping, PDC Latency Alignment & Coupled Physical Clusters

* **Symmetric Polyphase Oversampling (`SubsteppedNode`):** Nonlinear models (waveshaping saturation, hard shock fronts, 1D exhaust manifolds, stick-slip contacts) execute inside a `SubsteppedNode` running at 2x, 4x, or 8x the graph rate. Both **upsampling (anti-imaging)** on incoming audio/control signals and **downsampling (anti-aliasing)** on outputs use dedicated zero-alloc **polyphase half-band IIR (HIIR allpass pairs)** or **half-band FIR** cascades implemented directly in `physfx-core`.
* **Automatic Node Delay Compensation (PDC):** Every node implements `latency_samples(&self) -> usize` (covering oversampling filters, lookahead limiters, etc.). During graph compilation, `physfx-graph` computes the maximum upstream latency arriving at every summing junction and automatically inserts exact static delay lines on shorter parallel paths so parallel dry/wet or multi-layer branches stay phase-coherent.
* **DAG Acyclicity vs. Two-Way Physical Coupling:** The outer signal graph is a strict **DAG** (cycles rejected with Exit Code `4`). Physical phenomena that require sample-accurate two-way feedback (such as stick-slip friction coupled to a vibrating solid, or cylinder valves coupled to an exhaust manifold) are encapsulated inside composite `SubsteppedNode` clusters (e.g., `CoupledFrictionModal`, `PistonEngine1D`) where feedback occurs sample-by-sample inside the substep loop with zero block latency.

### 3.5 Deterministic Per-Node Randomness & Variation Jitter

* **Per-Node PRNG:** Derive each node's `ChaCha8Rng` seed deterministically from:
  `blake3(global_seed || "node" || node_id || variation_index)`.
* **Deterministic Jitter Evaluation Order:**
  1. Apply CLI `--set` macro overrides.
  2. Evaluate macro expressions (strictly validated against bounds; out-of-range explicit values fail with Exit Code `3`).
  3. Apply `variations.jitter` rules using a dedicated PRNG stream per target: `blake3(global_seed || "jitter" || target_path || variation_index)`.
  4. Each jitter rule specifies a distribution (`uniform` [default], `normal_clamped`, or `log_normal`—recommended for frequencies and durations) and clamps jittered results to valid physical parameter bounds (recording exact resolved values in `manifest.json`).

### 3.6 Sample-Accurate Events, Continuous Automation & Compiled Macro Expressions

* **Sample-Accurate Event Delivery:** Discrete triggers (`events[]`) are sorted by sample index and delivered to target nodes as block-relative `(sample_offset, EventPayload)` slices (or via exact sub-block splitting), guaranteeing 1-sample timing precision regardless of block size.
* **First-Class Continuous Automation Curves:** Patches declare time-varying `automation[]` lanes targeting macros or node `params` with typed interpolation (`step`, `linear`, `exp`, `smoothstep`, `cubic`)—supporting RPM throttle ramps, pass-by trajectories, and dynamic parameter sweeps.
* **Zero-Alloc Expression VM:** Macro expressions (e.g., `"0.85 + 0.6 * macros.barrel_length_m"`) are parsed, type-checked, and compiled at graph-build time into a bounded-depth, zero-alloc stack bytecode VM supporting only deterministic `libm` primitives (`+`, `-`, `*`, `/`, `min`, `max`, `clamp`, `lerp`, `abs`, `sqrt`, `pow`, `exp`, `ln`, `sin`, `cos`, `db_to_lin`, `lin_to_db`). In JSON Schema, modulatable fields are typed via a tagged or union schema (`number | ExprString`) carrying explicit physical `min`/`max` metadata.

---

## 4. Core Physical Synthesis Modules (`physfx-physics` & `physfx-fx`)

| Domain | Module Name | Physical Mechanism & Implementation Notes | Key `config` (Init) & `params` (Runtime) |
| :--- | :--- | :--- | :--- |
| **Blasts & Ballistics** | `FriedlanderBlast` | Modified Friedlander overpressure waveform with finite viscous `rise_time_us` (band-limited against Nyquist aliasing), directional muzzle radiation lobe, and optional weak-shock nonlinear pulse broadening. Supports two mutually exclusive modes: `TntYield` (derives $P_s, t_+, \alpha$ via Hopkinson-Cranz $Z=R/W^{1/3}$ & Kinney-Graham) or `Parametric` | **config:** `mode` (`TntYield` \| `Parametric`)<br>**params:** `yield_kg`, `source_ref_m` *or* `peak_pressure_kpa`, `positive_phase_ms`, `decay_alpha`; shared: `rise_time_us`, `azimuth_deg` |
|  | `BallisticNWave` | Supersonic Mach-cone N-wave (Whitham scaling: $T \propto r^{1/4}$, $\Delta P \propto r^{-3/4}$) with finite `tanh`/Burgers shock rise-time smoothing. Evaluates Mach-cone geometry ($\theta_M = \arcsin(1/M)$) and computes exact acoustic arrival time relative to muzzle ignition (arriving *before* the muzzle blast downrange) | **config:** `caliber_mm`, `projectile_length_mm`<br>**params:** `mach_number`, `miss_distance_m`, `downrange_distance_m`, `ambient_temp_c` |
|  | `FireballTurbulence` | Multi-band turbulent thermal convection noise paired with **Ffowcs Williams acoustic crackle**—positively skewed pressure derivatives ($S > 0.4$) synthesized via Poisson-distributed micro-N-wave shocklets—plus decaying sub-bass thermal rumble | **config:** `band_count`<br>**params:** `gas_temp_k`, `expansion_rate`, `crackle_density`, `crackle_skewness`, `rumble_decay_s`, `pressure_scale_pa` |
| **Engines & Rotors** | `PistonEngine1D` | Crankshaft kinematics + firing-angle cylinder combustion impulses feeding a 1D digital waveguide exhaust manifold with passive Kelly-Lochbaum / Wave Digital scattering junctions ($|\Gamma| \le 1$), hot-gas speed of sound ($c \approx 550\text{–}650\text{ m/s}$), Helmholtz muffler chambers, intake induction filter, mechanical/valvetrain layer, and off-throttle overrun pops. Implements `PeriodicSource` | **config:** `cycle_strokes` (2\|4), `cylinders`, `firing_angles_deg[]`, `displacement_cc`, `header_lengths_m[]`, `muffler_volumes_l[]`, `oversample_factor`<br>**params:** `rpm`, `throttle`, `load`, `exhaust_temp_k`, `muffler_damping`, `intake_mix`, `mech_mix`, `overrun_pops` |
|  | `RotorBladeBank` | Ffowcs Williams–Hawkings inspired BPF thickness/loading pulse synthesis, transonic advancing-tip high-speed impulsive (HSI) steepening as $M_{\text{tip}} \to 0.9$, descent-coupled Blade-Vortex Interaction (BVI) impulsive slap, and Strouhal-scaled trailing-edge vortex noise. Implements `PeriodicSource` (compose two instances for main + tail rotor) | **config:** `blade_count`, `blade_radius_m`<br>**params:** `rpm`, `collective_pitch_deg`, `airspeed_mps`, `descent_rate_mps`, `bvi_intensity` |
|  | `TurbineSpool` | Dual-spool (`N1`/`N2`) BPF + stator interaction tones, **supersonic fan-tip buzz-saw multiple pure tones (MPTs)** at $1\times\text{ N1}$ shaft orders when `fan_tip_mach > 1`, compressor surge modulation, Lighthill/Tam jet shear-layer & BBSAN shock noise, and observer directivity crossfade (intake whine vs. aft jet roar). Implements `PeriodicSource` | **config:** `fan_blades`, `fan_radius_m`<br>**params:** `n1_rpm`, `n2_rpm`, `exhaust_mach`, `observer_angle_deg`, `afterburner_mix`, `surge_depth` |
| **Solids & Contacts** | `ModalBank` | Up to 256 SIMD-batched (`f64x4`) parallel 2nd-order damped resonators with material presets (`steel`, `aluminum`, `concrete`, `glass`, `wood`, `brass`), **frequency-dependent Rayleigh/viscoelastic damping** ($\gamma_k = \alpha_0 + \beta\omega_k^2$), strike-position modal participation $\phi_k(x)$, and optional high-frequency broadband contact residual | **config:** `material`, `mode_count` ($\le 256$), `modes[]`<br>**params:** `size_scale`, `damping_scale`, `inharmonicity`, `strike_position`, `residual_mix` |
|  | `ContactExciter` | Feed-forward decoupled excitation generator: Hertzian impact force pulses (strikes) and Perry Cook PhISM stochastic micro-impact streams (rolling, scraping texture, debris showers) | **config:** `exciter_mode` (`Impact` \| `StochasticStream`)<br>**params:** `impact_velocity_mps`, `contact_hardness`, `roughness`, `normal_force_n`, `scatter_rate_hz` |
|  | `CoupledFrictionModal` | Composite `SubsteppedNode` coupling a LuGre/Stribeck nonlinear stick-slip friction law directly to an internal modal bank with **sample-accurate two-way velocity feedback** (zero block delay) for authentic squeals, bowed resonance, and metal-on-metal grinding | **config:** `material`, `mode_count`, `oversample_factor`<br>**params:** `slide_velocity_mps`, `normal_force_n`, `mu_static`, `mu_kinetic`, `stribeck_vel_mps`, `size_scale`, `damping_scale` |
| **Fluids, Wind & Electrical** | `AeolianWhoosh` | Strouhal vortex-shedding flow synthesis ($f_s = \text{St}\cdot v / d$) with modulated resonant bandpass & optional Helmholtz cavity whistle plus velocity-scaled dipole broadband turbulence ($v^3\text{–}v^6$) for wind gusts, storms, melee sword swings, and projectile flybys | **config:** `cavity_mode` (`None` \| `Helmholtz`), `strouhal_number`<br>**params:** `airspeed_mps`, `object_diameter_m`, `turbulence`, `cavity_freq_hz`, `pressure_scale_pa` |
|  | `ElectricArc` | `SubsteppedNode`-backed spark-gap plasma breakdown impulse train with band-limited air-snap pops, ionized broadband hiss, and nonlinear mains/transformer hum for lightning strikes (pairs with `FriedlanderBlast` thunder), tasers, Tesla coils, and sci-fi arcs | **config:** `arc_mode` (`AcMains` \| `HighVoltagePulse` \| `SingleBolt`), `oversample_factor`<br>**params:** `pulse_rate_hz`, `voltage_kv`, `gap_mm`, `stability`, `hum_mix`, `pressure_scale_pa` |
|  | `MinnaertBubbleStream` | Fixed-capacity zero-alloc voice pool ($\le 128$ active voices allocated in `prepare()`) synthesizing Minnaert bubble resonances ($f_0 \approx 3.26/R_{\text{mm}}\text{ kHz}$ with thermal/viscous/radiation damping and rising pitch chirp $\xi$) driven by power-law radius distributions, paired with surface droplet cavity impulses and a turbulent flow bed for rain, pouring, splashes, rivers, and underwater beds | **config:** `max_voices` ($\le 128$), `fluid_density_kg_m3`, `surface_tension`<br>**params:** `bubble_rate_hz`, `radius_min_mm`, `radius_max_mm`, `radius_exponent`, `chirp_rate`, `flow_turbulence`, `submersion_depth_m`, `pressure_scale_pa` |
| **Environment & Space** | `AtmosphericPropagation` | Temperature-dependent speed of sound $c(T) = 331.3\sqrt{1 + T/273.15}$, spherical $1/r$ spreading, ISO 9613-1 frequency-dependent air absorption filter (cascaded parametric biquads), fractional-delay Doppler driven by time-varying `distance_m` automation, and Delany-Bazley/Miki porous ground reflection. Supports `apply_propagation_delay: bool` (default `false` for zero-latency game assets; `true` for scenes/flybys) while always reporting `physical_arrival_delay_s` | **config:** `apply_propagation_delay`, `max_distance_m`<br>**params:** `distance_m`, `source_height_m`, `listener_height_m`, `ground_flow_resistivity`, `temp_c`, `humidity_pct`, `pressure_kpa` |
|  | `AcousticSpace` | Dual-mode stereo spatial reverberator (`AudioMono`/`AudioStereo` $\to$ `AudioStereo`): `IndoorShoebox` (image-source early reflections + modulated lossless Householder/Hadamard FDN) or `OutdoorTerrain` (sparse velvet-noise terrain reflector taps + air-absorbed diffuse horizon tail) | **config:** `space_mode` (`IndoorShoebox` \| `OutdoorTerrain`), `room_dimensions_m` / `terrain_preset`<br>**params:** `wall_absorption`, `rt60_s`, `early_mix`, `wet_mix` |
|  | `SpatialPanner` | Converts `AudioMono` to `AudioStereo` via equal-power azimuth panning, subtle ITD/ILD micro-delay, and stereo width control | **config:** `enable_itd`<br>**params:** `azimuth_deg`, `width` |
| **Game-Feel Mastering** | `GameFeelMaster` | **Strictly causal, zero-alloc** mastering node converting `Pa -> dBFS`: calibrated virtual microphone input (`mic_sensitivity_spl_db`) with asymmetric capsule overload saturation, transient shaper, **pitch-swept sub-harmonic punch generator**, multiband dynamics, and lookahead true-peak limiter (reports exact lookahead latency for PDC). *No offline LUFS pass inside the node* | **config:** `oversample_factor`, `lookahead_ms`<br>**params:** `mic_sensitivity_spl_db`, `mic_overload`, `transient_attack`, `sub_punch_db`, `sub_start_hz`, `sub_end_hz`, `sub_decay_ms`, `true_peak_dbtp` |
| **DSP Utilities (`utility.*`)** | `Oscillator` | Band-limited waveform generator (`Sine`, PolyBLEP `Saw`/`Square`/`Triangle`) with linear FM / phase-modulation input for UI tones, sci-fi synth layers, alarms, and anti-aliasing test sweeps | **config:** `waveform`, `oversample_factor`<br>**params:** `freq_hz`, `fm_depth_hz`, `phase_offset`, `amplitude_pa` |
|  | `Noise` | Deterministic seeded noise source (`White`, `Pink`, `Brown`, `Velvet`) for general layering and acoustic test excitation | **config:** `color`<br>**params:** `density_hz` (velvet), `amplitude_pa` |
|  | `Filter` | Zero-delay-feedback `f64` State Variable Filter (`LowPass`, `HighPass`, `BandPass`, `Notch`, `Peak`, `LowShelf`, `HighShelf`) for spectral sculpting | **config:** `filter_type`, `slope_db_oct`<br>**params:** `cutoff_hz`, `q`, `gain_db` |
|  | `Envelope` | Sample-accurate event-triggered `ADSR` or exponential decay envelope outputting `ControlRate` (or gating an inline audio input) | **config:** `curve_mode` (`Linear` \| `Exponential`)<br>**params:** `attack_ms`, `decay_ms`, `sustain`, `release_ms` |
|  | `Waveshaper` | `SubsteppedNode`-capable nonlinear shaper (`Tanh`, `AsymmetricClip`, `Wavefold`, `RingMod`) for stylized sci-fi, distortion, and telemetry tests | **config:** `shape_mode`, `oversample_factor`<br>**params:** `drive_db`, `asymmetry`, `mix` |
|  | `ControlMix` | Explicit single-writer combiner (`Sum`, `Multiply`, `Clamp`, `Lerp`) for combining multiple `ControlRate` modulators or automation lanes | **config:** `op`, `input_count`<br>**params:** `weights[]`, `bias`, `min_out`, `max_out` |

---

## 5. Declarative Patch Format (`.physfx.json`)

Patches are versioned JSON (TOML also accepted) validated with `#[serde(deny_unknown_fields)]` against JSON Schema Draft 2020-12.

### 5.1 Physically Coherent Rifle Gunshot Patch (Multi-Stem, Calibrated `Pa` Buses)

Notice how `nwave` models its own Mach-cone arrival geometry (arriving *before* the muzzle blast downrange without double-propagation through `blast_air`), `bolt_body` attenuates naturally with distance through `bolt_air`, `outdoor_tail` provides open-air stereo reflections, `master` runs strictly causally, and `render.post_process` handles offline normalization and trimming:

```json
{
  "schema_version": "2.0",
  "meta": {
    "name": "assault_rifle_556_downrange",
    "category": "weapon.gunshot",
    "description": "Supersonic 5.56mm rifle shot with Mach-cone crack arrival lead, distance-attenuated bolt action, and outdoor terrain tail"
  },
  "render": {
    "sample_rate": 48000,
    "channels": 2,
    "bit_depth": "pcm24",
    "duration_s": 1.8,
    "seed": 42019,
    "post_process": {
      "trim_leading_silence": false,
      "auto_trim_tail_db": -72.0,
      "tail_fade_out_ms": 15.0,
      "normalize": {
        "mode": "momentary_max_lufs",
        "target_lufs": -14.0,
        "true_peak_ceiling_dbtp": -1.0
      }
    }
  },
  "macros": {
    "listener_distance_m": { "default": 25.0, "min": 1.0, "max": 500.0 },
    "miss_distance_m": { "default": 4.0, "min": 0.5, "max": 100.0 },
    "barrel_length_m": { "default": 0.40, "min": 0.15, "max": 0.75 },
    "cinematic_punch": { "default": 0.65, "min": 0.0, "max": 1.0 }
  },
  "variations": {
    "jitter": [
      { "target": "nodes.muzzle_blast.params.positive_phase_ms", "distribution": "log_normal", "range_pct": 0.08 },
      { "target": "nodes.bolt_body.params.size_scale", "distribution": "uniform", "range_pct": 0.03 },
      { "target": "events.bolt_return.time_s", "distribution": "normal_clamped", "range_abs": 0.005 }
    ]
  },
  "events": [
    { "id": "firing_pin", "time_s": 0.000, "target": "bolt_exciter", "velocity": 0.7 },
    { "id": "ignition", "time_s": 0.002, "target": "muzzle_blast", "velocity": 1.0 },
    { "id": "bullet_launch", "time_s": 0.002, "target": "nwave", "velocity": 1.0 },
    { "id": "bolt_return", "time_s": 0.068, "target": "bolt_exciter", "velocity": 0.9 }
  ],
  "nodes": {
    "muzzle_blast": {
      "type": "FriedlanderBlast",
      "config": { "mode": "Parametric" },
      "params": {
        "peak_pressure_kpa": 45.0,
        "positive_phase_ms": "0.85 + 0.6 * macros.barrel_length_m",
        "decay_alpha": 1.8,
        "rise_time_us": 45.0,
        "azimuth_deg": 15.0
      }
    },
    "blast_air": {
      "type": "AtmosphericPropagation",
      "config": { "apply_propagation_delay": true, "max_distance_m": 600.0 },
      "params": {
        "distance_m": "macros.listener_distance_m",
        "source_height_m": 1.5,
        "listener_height_m": 1.6,
        "ground_flow_resistivity": 200.0,
        "temp_c": 20.0,
        "humidity_pct": 50.0
      }
    },
    "nwave": {
      "type": "BallisticNWave",
      "config": { "caliber_mm": 5.56, "projectile_length_mm": 23.0 },
      "params": {
        "mach_number": 2.7,
        "miss_distance_m": "macros.miss_distance_m",
        "downrange_distance_m": "macros.listener_distance_m",
        "ambient_temp_c": 20.0
      }
    },
    "bolt_exciter": {
      "type": "ContactExciter",
      "config": { "exciter_mode": "Impact" },
      "params": { "contact_hardness": 0.92, "impact_velocity_mps": 4.2 }
    },
    "bolt_body": {
      "type": "ModalBank",
      "config": { "material": "steel", "mode_count": 32 },
      "params": { "size_scale": 0.22, "damping_scale": 1.4, "strike_position": 0.35 }
    },
    "bolt_air": {
      "type": "AtmosphericPropagation",
      "config": { "apply_propagation_delay": true, "max_distance_m": 600.0 },
      "params": {
        "distance_m": "macros.listener_distance_m",
        "source_height_m": 1.5,
        "listener_height_m": 1.6,
        "ground_flow_resistivity": 200.0
      }
    },
    "dry_pan": {
      "type": "SpatialPanner",
      "config": { "enable_itd": true },
      "params": { "azimuth_deg": 0.0, "width": 1.0 }
    },
    "outdoor_tail": {
      "type": "AcousticSpace",
      "config": { "space_mode": "OutdoorTerrain", "terrain_preset": "open_valley" },
      "params": { "rt60_s": 1.15, "early_mix": 0.4, "wet_mix": 1.0 }
    },
    "master": {
      "type": "GameFeelMaster",
      "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
      "params": {
        "mic_sensitivity_spl_db": 138.0,
        "mic_overload": 0.45,
        "transient_attack": 0.35,
        "sub_punch_db": "6.0 * macros.cinematic_punch",
        "sub_start_hz": 92.0,
        "sub_end_hz": 42.0,
        "sub_decay_ms": 75.0,
        "true_peak_dbtp": -1.0
      }
    }
  },
  "connections": [
    { "from": "bolt_exciter.out", "to": "bolt_body.in", "gain_db": 0.0 },
    { "from": "bolt_body.out", "to": "bolt_air.in", "gain_db": 0.0 },
    { "from": "muzzle_blast.out", "to": "blast_air.in", "gain_db": 0.0 },
    { "from": "blast_air.out", "to": "dry_pan.in", "gain_db": 0.0 },
    { "from": "nwave.out", "to": "dry_pan.in", "gain_db": 0.0 },
    { "from": "bolt_air.out", "to": "dry_pan.in", "gain_db": 0.0 },
    { "from": "blast_air.out", "to": "outdoor_tail.in", "gain_db": -6.0 },
    { "from": "dry_pan.out", "to": "master.in", "gain_db": 0.0 },
    { "from": "outdoor_tail.out", "to": "master.in", "gain_db": -8.0 }
  ],
  "outputs": {
    "main": "master.out",
    "dry": "dry_pan.out",
    "mech": "bolt_body.out",
    "tail": "outdoor_tail.out"
  }
}
```

### 5.2 Continuous Automation Curve Syntax

Patches driving time-varying parameters (e.g., engine RPM sweeps or Doppler flybys) include an `automation` array evaluated smoothly at control rate:

```json
"automation": [
  {
    "target": "macros.rpm",
    "points": [
      { "time_s": 0.0, "value": 1200.0, "curve": "smoothstep" },
      { "time_s": 2.8, "value": 7500.0, "curve": "exp" },
      { "time_s": 4.0, "value": 2400.0, "curve": "linear" }
    ]
  }
]
```

---

## 6. CLI Interface & Agent Contract (`physfx-cli` & `physfx-mcp`)

All commands support `--json` for machine-readable output, strict exit codes, and stdin patch piping (`-`). When `--json` is set, stdout is reserved exclusively for valid JSON (diagnostics/warnings go to JSON fields or stderr, never corrupting stdout).

### Subcommands

| Command | Purpose | Example Usage |
| :--- | :--- | :--- |
| `physfx render` | Render a patch to audio (`.wav`, `.flac`, `.ogg`), optionally exporting named stems, telemetry, and spectrogram PNG | `physfx render patch.json -o out.wav --stems dry,tail --set listener_distance_m=50 --analyze --plot spec.png --json` |
| `physfx batch` | Generate N randomized variations or RTPC sweeps in parallel (`rayon`) + `manifest.json` | `physfx batch patch.json -n 8 --out-dir ./sfx/rifle --seed 100 --manifest --json` |
| `physfx loop` | Render continuous physics sources into phase-coherent, click-free loops using cycle-period snapping + equal-power splice + `smpl` embedding | `physfx loop heli_rotor.json --duration 4.0 --warmup 1.5 --snap-cycles --crossfade-ms 60 -o rotor_loop.wav --json` |
| `physfx validate` | Validate syntax (`deny_unknown_fields`), graph acyclicity, port types, `config`/`params` bounds, PDC latency, and expressions without rendering | `physfx validate patch.json --json` |
| `physfx analyze` | Run acoustic telemetry on any `.wav`/`.flac`/`.ogg`/`.mp3` file (auto-resampling `--reference` via `rubato` if sample rates differ) | `physfx analyze target.wav --reference ref_gunshot.wav --plot diff.png --json` |
| `physfx optimize` | Deterministic derivative-free optimization (CMA-ES / Powell via `rayon`) tuning specified macros/params to minimize `--reference` perceptual loss | `physfx optimize patch.json --reference ref.wav --params macros.* --budget 200 --seed 7 -o tuned.json --json` |
| `physfx schema` | Emit a compact node catalog (`--list`) or full JSON Schema Draft 2020-12 for the patch format, a specific node, or material presets | `physfx schema --list`, `physfx schema --node FriedlanderBlast`, or `physfx schema --all` |
| `physfx preset` | List or scaffold starter patches and physical material modal tables | `physfx preset init explosion_artillery -o blast.json` |
| `physfx mcp` | Start a sandboxed stdio MCP server exposing `schema`, `validate`, `render`, `batch`, `loop`, `analyze`, and `optimize` | `physfx mcp --sandbox-dir ./sfx_out --max-duration-s 30 --max-batch 64` |

### Seamless Loop Algorithm (`physfx loop`)

To prevent harmonic **comb filtering** on periodic engines, rotors, and turbines:

1. Warm up the graph for `--warmup` seconds (discarding transient startup state).
2. Determine the fundamental cycle period $T_{\text{cycle}}$ by querying upstream `PeriodicSource` nodes (or running autocorrelation lag search around `--duration` when mixed/inharmonic).
3. Snap loop duration $D$ to the nearest integer multiple $k \cdot T_{\text{cycle}}$ (unless `--no-snap-cycles` is explicitly passed for purely stochastic sources like wind or fire).
4. Render $D + T_{\text{xfade}}$ seconds and apply an equal-power cosine crossfade over $T_{\text{xfade}}$ (phase-aligned because $D = k \cdot T_{\text{cycle}}$).
5. Measure `loop_seam_click_db` across the wrap boundary and embed exact loop bounds + `fundamental_hz` / MIDI unity note into the WAV `smpl` chunk.

### Standardized Exit Codes

* `0`: Success
* `1`: General I/O, OS, or unexpected runtime error
* `2`: Invalid CLI arguments
* `3`: Patch schema, unknown field, bounds, or expression error (JSON includes exact JSON Pointer path, e.g., `/nodes/muzzle_blast/params/decay_alpha`, and nearest-field typo suggestions)
* `4`: Graph topology error (cycle detected, missing port, type mismatch, multi-writer `ControlRate`)
* `5`: Numerical instability during render (`NaN`/`Inf` detected; JSON reports exact offending `node_id` and `sample_index`)
* `6`: Resource limit exceeded (`duration_s`, `sample_rate`, `batch` count, or sandbox path violation)

### MCP Server Guardrails (`physfx mcp`)

* All file writes are restricted to `--sandbox-dir` (rejecting path traversal with Exit Code `6` / structured MCP error).
* Default operational limits (`--max-duration-s 60`, `--max-sample-rate 192000`, `--max-batch 128`, `--max-optimize-budget 1000`) prevent agent typos from causing OOMs or runaway CPU usage.
* Long-running `batch` and `optimize` calls emit MCP progress notifications and honor cancellation tokens.
* `render` and `analyze` optionally attach compact PNG spectrogram/waveform images as MCP image content for multimodal agents.

---

## 7. Acoustic Telemetry & Closed-Loop Agent Feedback (`physfx-analysis`)

Whenever `--analyze --json` is passed, `physfx` returns phase-segmented, transient-safe diagnostics:

```json
{
  "status": "ok",
  "output_path": "out.wav",
  "render_time_ms": 21.6,
  "duration_s": 1.42,
  "pdc_total_latency_samples": 128,
  "sanity": {
    "has_nan_or_inf": false,
    "is_silent": false,
    "clipped_samples": 0,
    "dc_offset": 0.0001,
    "loop_seam_click_db": null,
    "physical_arrival_delay_s": 0.0729
  },
  "loudness": {
    "momentary_max_lufs": -14.0,
    "peak_rms_50ms_dbfs": -8.9,
    "integrated_lufs": -21.4,
    "short_term_max_lufs": null,
    "true_peak_dbtp": -1.01,
    "crest_factor_db": 15.9
  },
  "temporal": {
    "attack_10_to_90_ms": 0.9,
    "peak_time_ms": 34.8,
    "trimmed_peak_time_ms": 34.8,
    "effective_decay_t60_ms": 840.0,
    "pressure_derivative_skewness": 1.42,
    "envelope_rms_db_100ms_bins": [-4.1, -11.8, -20.2, -28.5, -36.1, -44.0, -52.3]
  },
  "spectral": {
    "fundamental_hz": null,
    "harmonicity": 0.08,
    "segments": {
      "onset_0_50ms": {
        "centroid_hz": 4120.0,
        "rolloff_85_hz": 9850.0,
        "flatness": 0.52,
        "band_energy_ratio": { "sub": 0.08, "bass": 0.18, "mid": 0.31, "high": 0.29, "air": 0.14 }
      },
      "body_50_250ms": {
        "centroid_hz": 680.0,
        "rolloff_85_hz": 2410.0,
        "flatness": 0.31,
        "band_energy_ratio": { "sub": 0.24, "bass": 0.41, "mid": 0.26, "high": 0.07, "air": 0.02 }
      },
      "tail_250ms_plus": {
        "centroid_hz": 390.0,
        "rolloff_85_hz": 1280.0,
        "flatness": 0.27,
        "band_energy_ratio": { "sub": 0.22, "bass": 0.48, "mid": 0.25, "high": 0.04, "air": 0.01 }
      }
    }
  },
  "reference_diff": {
    "enabled": true,
    "onset_alignment_offset_ms": 2.4,
    "mr_stft_loss": 0.418,
    "log_mel_distance": 0.294,
    "envelope_l1_db": 2.1,
    "signed_deltas": {
      "momentary_lufs_delta": -0.4,
      "attack_ms_delta": -0.3,
      "decay_t60_ms_delta": 85.0,
      "onset_band_delta_db": { "sub": -1.2, "bass": 0.5, "mid": -0.8, "high": 2.4, "air": 3.1 },
      "body_band_delta_db": { "sub": -3.6, "bass": -1.1, "mid": 0.4, "high": 0.9, "air": 0.2 }
    }
  }
}
```

### Metric Definitions & Hybrid Agent Optimization

* **Transient-Safe Loudness:** `short_term_max_lufs` returns `null` when clip duration $< 3.0\text{ s}$; `integrated_lufs` returns `null` if BS.1770 gating blocks fail. Agents tune short SFX using `momentary_max_lufs` (400 ms) and `peak_rms_50ms_dbfs`.
* **`loop_seam_click_db`:** Defined as $20 \log_{10}(E_{\text{seam}} / E_{\text{interior}})$ where $E$ is the RMS of the 2nd finite difference $x[n] - 2x[n-1] + x[n-2]$ measured across a 32-sample window centered on the loop wrap boundary versus the median interior window (values $\le 3\text{ dB}$ indicate click-free wrap).
* **Reference Diff (`--reference`):** Automatically aligns primary onset peaks before scoring (reporting `onset_alignment_offset_ms`), computes **Multi-Resolution STFT loss** (FFT sizes 256, 1024, 4096 combining log-magnitude L1 and spectral convergence), and emits **signed directional deltas** so an LLM knows immediately *which direction* to adjust parameters.
* **Hybrid LLM + CMA-ES Loop:** Agents choose patch topology, physical priors, and macro bounds semantically, then invoke `physfx optimize` (native Rust CMA-ES / Powell minimizing `mr_stft_loss + log_mel_distance + envelope_l1_db` over bounded macros in parallel with `rayon`) rather than burning dozens of sequential LLM turns on scalar knob-turning.

---

## 8. Game Engine Asset Pipeline Features

* **Multi-Stem Dry/Wet Export (`--stems`):** Export separated dry layers, mechanical transients, and spatial tails (e.g., `rifle_dry.wav`, `rifle_mech.wav`, `rifle_tail.wav`) in one render pass so Wwise, FMOD, and Unreal MetaSounds can randomize layers independently and apply live 3D spatialization/reverb without double-wet artifacts.
* **Variation & Sweep Manifests (`--manifest`):** Writes `manifest.json` alongside rendered files recording patch SHA-256 hash, seed, resolved macro/jitter values, `original_peak_time_s` and `trimmed_peak_time_s` (for VFX sync), `physical_arrival_delay_s`, momentary/integrated loudness, `fundamental_hz` / RPM, and loop sample bounds.
* **Phase-Consistent RTPC Sweeps (`--sweep`):** Sweeps macros across discrete steps (e.g., `--sweep rpm=1000,2000,3000,4000,5000,6000 --loop --snap-cycles`) with phase-aligned cycle starts, consistent loudness targets, and embedded pitch metadata so Wwise Blend Containers and FMOD RPM parameter instruments crossfade cleanly without comb filtering.
* **Configurable Mastering & Export Precision:** Supports `44100`, `48000`, and `96000` Hz (for pitch-down headroom in middleware), `pcm16` (with TPDF dithering), `pcm24`, and `f32` IEEE float WAV outputs, plus explicit leading vs. tail trimming controls.
* **Custom RIFF/WAV Metadata Embedding (`physfx-io`):** Writes standard chunks directly into `.wav` files:
  * `smpl`: Exact loop start/end sample offsets, MIDI unity note, and fine pitch fraction.
  * `cue `: Peak/transient sync markers for muzzle flash and impact VFX alignment in Reaper, Wwise, FMOD, and Unreal.
  * `bext` (BWF): Patch hash, seed, originator metadata, and loudness summary.

---

## 9. Recommended Rust Crate Stack

| Responsibility | Recommended Crates | Rationale |
| :--- | :--- | :--- |
| **CLI & Args** | `clap` (derive) | Industry standard; clean subcommands, shell completions |
| **Serialization & Schemas** | `serde`, `serde_json`, `toml`, `schemars = "1"` | Generates Draft 2020-12 JSON Schemas directly from Rust structs; aligns with `rmcp` |
| **Deterministic Math & RNG** | `libm`, `rand_chacha`, `blake3` | Pure-Rust cross-platform transcendentals + version-stable `ChaCha8Rng` (no `fastrand`, no OS `libm`) |
| **Macro Expressions** | Custom parser + zero-alloc stack bytecode VM (in `physfx-core`/`physfx-graph`) | Guaranteed determinism, bounded AST safety, zero heap allocations on real-time path |
| **DSP, FFT & Oversampling** | In-crate polyphase half-band HIIR/FIR (`physfx-core`), `realfft`, `rustfft` | Zero-alloc 2x/4x/8x oversampling with exact PDC latency; pure-Rust FFT for telemetry |
| **Offline Audio I/O & SRC** | Custom RIFF/WAV writer (`physfx-io`), `flacenc`, `vorbis_rs` (or `rusty_vorbis`), `symphonia`, `rubato` | Full `smpl`/`bext`/`cue ` WAV writing (replacing `hound`); unified `symphonia` decoding (replacing decoder-only `claxon`/`lewton`); `rubato` strictly for offline `--reference` SRC |
| **Loudness & Plots** | `ebur128` (pure-Rust port by Sebastian Dröge), lightweight PNG encoder (`png`) | Compliant EBU Tech 3341/3342 metering in `physfx-analysis`; optional visual spectrograms |
| **Parallelism & Optimization** | `rayon`, `cmaes` (or pure-Rust deterministic CMA-ES / Powell) | Fast multi-core batch variations, RTPC sweeps, and reference-matching parameter search |
| **MCP Server** | `rmcp` (official Rust MCP SDK) + `tokio` (isolated in `physfx-mcp`) | Native stdio MCP tools, progress notifications, and `schemars` integration |
| **Errors & Testing** | `thiserror`, `miette`, `proptest`, `assert_no_alloc` | Structured JSON Pointer diagnostics; automated fuzzing and zero-alloc CI enforcement |

---

## 10. Phased Implementation Roadmap

### Phase 1: Deterministic Core, Calibration & Agent Loop (MVP)

* Set up the Cargo workspace (`physfx-core`, `physfx-physics`, `physfx-fx`, `physfx-graph`, `physfx-analysis`, `physfx-io`, `physfx-engine`, `physfx-cli`).
* Implement `#![no_std]` + `libm` deterministic DSP core, Pa-calibrated bus contract, `config`/`params` separation, per-node `ChaCha8Rng`, zero-alloc expression bytecode VM, automation curve scheduler, 2x/4x `SubsteppedNode` (HIIR/FIR), and **PDC latency alignment**.
* Enforce `assert_no_alloc` hot-path tests in CI from Day 1.
* Build foundational nodes: `FriedlanderBlast`, `ModalBank`, `ContactExciter`, causal `GameFeelMaster`, and the 6 `utility.*` primitives (`Oscillator`, `Noise`, `Filter`, `Envelope`, `Waveshaper`, `ControlMix`), plus offline `render.post_process` (trimming + transient-safe normalization) and custom RIFF/WAV writer (`fmt`/`data`/`smpl`/`bext`/`cue `).
* Ship `physfx render --analyze --json`, `physfx validate`, and `physfx schema` (`--list`, `--node`, `--all`).

### Phase 2: Ballistics, Wind/Arcs, Acoustics & Game Pipeline

* Add `BallisticNWave`, `FireballTurbulence` (with Ffowcs Williams skewed crackle), `AeolianWhoosh` (wind/melee swings/flybys), `ElectricArc` (lightning/tasers/sci-fi arcs), `AtmosphericPropagation` (ISO 9613-1 + Delany-Bazley ground reflection + Doppler + `apply_propagation_delay`), `AcousticSpace` (`IndoorShoebox` + `OutdoorTerrain`), `SpatialPanner`, and `CoupledFrictionModal`.
* Implement `physfx batch` (`rayon`), `--stems` multi-bus export, jitter rules, and game-engine `manifest.json`.
* Ship `physfx analyze --reference` (onset-aligned MR-STFT + signed directional deltas) and `--plot` PNG spectrogram output.

### Phase 3A: Aeroacoustics, Liquids, Seamless Loops & Reference Optimization

* Build `RotorBladeBank` (BPF + HSI + descent BVI), `TurbineSpool` (dual-spool + buzz-saw MPTs + observer directivity + jet noise), and `MinnaertBubbleStream` (fixed-pool bubble resonance + droplet impulses + turbulent flow bed for rain/splashes/water).
* Ship cycle-locked `physfx loop` (`PeriodicSource` snapping + autocorrelation fallback + `loop_seam_click_db` check + `smpl` embedding) and phase-aligned `--sweep` RTPC stem export.
* Ship `physfx optimize` (deterministic CMA-ES / Powell fitting against `--reference` audio).

### Phase 3B: Waveguide Combustion Engines

* Build `PistonEngine1D` inside `SubsteppedNode` with crank firing angles, hot-gas speed of sound, passive Kelly-Lochbaum / WDF exhaust manifold junctions, Helmholtz muffler chambers, intake induction, mechanical noise, and overrun pops.

### Phase 4: Native Agent MCP & Real-Time Runtime Export

* Ship `physfx mcp` (`rmcp` stdio server with `--sandbox-dir`, resource caps, progress updates, and optional spectrogram image payloads).
* Ship `physfx-ffi` exposing C-ABI and WebAssembly bindings over `physfx-core` + `physfx-physics` + `physfx-fx` + `physfx-graph` so patches prototyped in the CLI run live inside Godot, Unity, Unreal, Wwise/FMOD plugins, or web browsers.

---

## 11. Testing & Verification Strategy

* **Determinism & Golden Hash Tests:** Render canonical patches (downrange rifle, artillery blast, V8 sweep, helicopter descent, steel impact, coupled brake squeal, sword whoosh, lightning strike, pouring water) and assert exact SHA-256 checksums of PCM buffers on CI (plus cross-OS/ISA bit-identity verification in deterministic `libm` mode).
* **Zero-Allocation Hot-Path Tests (`assert_no_alloc`):** Execute every `DspNode::process()` and compiled graph tick under a panicking allocation guard in CI to guarantee real-time safety continuously (including `MinnaertBubbleStream` under voice-pool saturation).
* **Fuzz & Stability Property Tests (`proptest`):** Randomly sample extreme valid `config`, `params`, macro, and automation combinations across every node and assert zero `NaN`/`Inf`, bounded amplitudes, and finite runtime.
* **Long-Horizon Passivity Tests:** Excite recursive nodes (`ModalBank`, `CoupledFrictionModal`, `AcousticSpace` FDN, `PistonEngine1D` waveguides, `Filter`) with impulses and bounded white noise over 60+ seconds to verify monotonic decay and absence of runaway energy or limit cycles.
* **Anti-Aliasing Sweep Tests:** Drive nonlinear and sharp-transient modules (`FriedlanderBlast`, `BallisticNWave`, `ElectricArc`, `GameFeelMaster`, `Oscillator`, `Waveshaper`, `SubsteppedNode`) with logarithmic sine sweeps and assert Nyquist foldback alias energy stays below $-60\text{ dB}$.
* **Acoustic Invariant Tests:** Verify physical laws automatically—for example:
  * Doubling `distance_m` in `AtmosphericPropagation` (with `apply_propagation_delay: true`) increases arrival delay by $\Delta d / c(T)$ (using temperature-dependent $c(T)$, never hardcoded `343.0`) and strictly lowers energy above 4 kHz per ISO 9613-1.
  * For supersonic `BallisticNWave` downrange inside the Mach cone, the crack peak precedes the muzzle blast peak by the exact geometric arrival lead time.
  * Scaling `yield_kg` by $8\times$ in `FriedlanderBlast` (`TntYield` mode) doubles positive phase duration $t_+$ at identical scaled distance $Z$ (Hopkinson-Cranz cube-root law).
  * Doubling `airspeed_mps` (or halving `object_diameter_m`) in `AeolianWhoosh` doubles the spectral peak frequency per the Strouhal relation $f_s = \text{St}\cdot v/d$.
  * Doubling bubble radius bounds in `MinnaertBubbleStream` halves the spectral centroid per the Minnaert inverse-radius law $f_0 \propto 1/R$.
* **Loop Continuity & Phase-Coherence Tests:** Verify `physfx loop` outputs achieve `loop_seam_click_db <= 3.0` and show no spectral comb-filter notch across the crossfade zone.
* **Schema Drift, Error-Code Matrix & Audition Pack:** Assert committed `schemas/*.json` match live `physfx schema --all`, test every Exit Code (`1`–`6`) and JSON Pointer diagnostic, and publish rendered WAV + spectrogram CI artifacts for periodic perceptual review.
