---
name: physfx-firearm-design
description: >-
  End-to-end procedural firearm acoustics, reference-matched mechanical foley,
  and Blender 5.3 (baku) articulated 3D .glb authoring workflow for the physfx
  web firearms showcase. Use when adding a new firearm (e.g., G19, M870, AKM,
  M82, M134) or tuning gunshot, suppressor, ballistic crack, or reload/handling
  acoustics in physfx.
---

# Designing & Adding Firearms in `physfx`

Follow this workflow whenever adding a new firearm to `web/firearms/` or tuning firearm DSP acoustics so every weapon hits realistic high-SPL acoustics and crisp mechanical handling on the first pass.

## 1. High-SPL Gunshot Acoustics (`FirearmBlast` + `BallisticNWave` + `GameFeelMaster`)

Avoid the 5 classic synthetic-gunshot traps:
1. **Tight bare propellant jet**: Bare small-arms jets collapse in ~`3–19 ms` (`~36%` of shock peak), letting `AcousticSpace` carry the tail; keep elongated turbulent bleed strictly in the suppressor baffle stage or large-bore calibers (`12ga`, `.50 BMG`).
2. **Subtle, damped bore resonance**: Keep quarter-wave hot-gas bore resonators low-Q (`Q ≈ 1.8–2.6`), short (`5–7 ms`), and subtle (`~13%` of shock peak) so barrel length shifts timbre physically without sounding like a tonal laser/pipe sweep.
3. **Clean virtual mic headroom (no `+30..42 dB` limiter pumping)**: Calibrate physical SPL against `mic_sensitivity_spl_db` (`~156 dB SPL` Shooter POV, `146 dB` Bystander, `140 dB` Downrange Flyby) so bare shots drive `GameFeelMaster` by only `~6–10 dB` of snappy capsule crunch and suppressed shots dynamically relax; compensate `mech` / `shells` routing gains so silent reloads sit cleanly around `-16` to `-8 dBFS`.
4. **Outdoor reflected supersonic bullet crack behind the rifle**: For supersonic rounds (`Mach > 1.0`) in outdoor environments (`open_valley`, `urban_canyon`, `forest`), schedule 4 staggered decaying terrain-reflection taps on `supersonic_refl` (`BallisticNWave` → `1.1–7.5 kHz` filter → `env_space` only) in `Shooter POV` & `Bystander`; schedule `0` taps when subsonic (`Mach <= 1.0`) or `indoor_range`, while preserving direct dry+wet `nwave` arrival lead in `Downrange Flyby`.
5. **Crisp `8–16 kHz` shock snap**: Keep gas pre-LPF near `17 kHz` (`<= 0.38 * sr`), band-limited rise floor around `~2.2` samples, and an ultra-short (`1.5–2.5 ms`) `~10 kHz` snap band on bare/brake shots.

## 2. Realistic Mechanical Foley & Reload Acoustics (Zero Chimes, Zero Static, Zero Creak)

- **Never use default `ModalBank` steel/aluminum presets for small gun parts**: At `size_scale 0.2–0.4`, their `T60` (`240–315 ms`) rings like tubular bell chimes once the muzzle blast isn't masking them.
- **Never use `ContactExciter(Impact)` for bright forged-steel snaps**: Its `0.143 ms` `sin^1.5` pulse rolls off `-13.4 dB` at `9 kHz` and nulls `-38.1 dB` at `12 kHz`, making steel clicks sound dark. Instead, trigger **`ModalBank.trigger` directly** for flat bandwidth up to `19 kHz`, using:
  - Sub-ms multi-contact collision stagger (`0 / 0.35 / 1.08 / 2.3 ms`) to tame 1-sample Dirac spikes.
  - Zero-latency `utility.Waveshaper` (`Tanh`, `oversample_factor: 1`, so graph `PDC` stays unchanged) before `mech_air` to keep active crest factor in the realistic `12–16 dB` range and prevent `GameFeelMaster` `sub_punch` false-triggers on reloads.
  - Dense `80–128`-mode non-harmonic custom tables (`inharmonicity: 0.0` so custom upper modes don't stretch past Nyquist, `t60_s: 10–52 ms`, balanced `shape_pos` polarity) plus gentle `HighPass` (~`200 Hz`) + `HighShelf` (`~5.5 kHz`) air shaping.
- **Never use wide-bandpass (`Q ≈ 1`) white noise for scrapes** (sounds like brushing/AM radio static) and **never schedule 4–6 repetitive hits spaced `20–35 ms` apart** (creates a `~40 Hz` stick-slip door-hinge creak).
  - For rail/magwell sliding travel, route a gated non-periodic PhISM `ContactExciter(StochasticStream)` (`rail_exciter` → `utility.Envelope` gate with `sustain: 0.0` → `ModalBank.in`, verified exact `0.0` idle silence).
  - Keep distinct mechanical stages cleanly separated (`>50 ms` between beats, `7–11 ms` spacing for tight 2-stage lockups like `KA-CHAK!` and `CHUCK-tik!`).

## 3. Reference-Guided Listening & Independent Critic Loop

1. Pull real close-up public reference recordings (e.g., Freesound CC0 previews) into a temporary directory **outside the repo** (e.g., `/tmp/physfx_refs/`) and slice clean 48 kHz mono WAV targets (`ref_bolt_release.wav`, `ref_rack_bolt.wav`, `ref_mag_insert.wav`, `ref_mag_eject.wav`, `ref_dry_fire.wav`).
2. Render procedural `.wav` clips at 48 kHz gain `1.0` through the actual `web/js/worklet-processor.js` + `web/assets/physfx_ffi.wasm` (including extreme stress cases in `concrete_tunnel` at `boltDamping = 0, bufferTwang = 1, rt60Scale = 2.5` to guarantee zero bell chimes).
3. Run `target/release/physfx analyze <ours.wav> --reference <ref.wav> --plot <diff.png> --json` to inspect MR-STFT, LogMel, EnvL1, band deltas, and 3-panel diff spectrograms.
4. **Listen side-by-side via `read_file`** to both the real reference WAVs and our procedural WAVs — and pass through an independent read-only listening critic until band balance, brightness (`3–16 kHz`), crest factor, and ears all pass with zero regression to gunshot stems (`0.0` bit-exact stem diff when only tuning foley).

## 4. Articulated 3D Blender (`baku`) Asset & Registry Integration

1. Author a reproducible Psychoscript generator at `web/firearms/<id>/build_<id>.js` and export `web/firearms/<id>/model.glb` via `baku`:
   - **Metric scale (`1.0 = 1.0 m`)** centered near receiver/magwell origin.
   - **Blender axes** (so standard glTF Y-up export yields `+X` muzzle, `+Y` up, `+Z` ejection port facing camera): muzzle `+X`, top rail/optic `+Z`, ejection port `-Y`.
   - Separate translucent CAD shells (receiver, buffer tube, suppressor shell) from opaque exterior chassis and articulated internal/moving sub-meshes with exact local hinge/slide pivots (matching `web/js/scene-3d.js` conventions: `BoltCarrierGroup`, `BufferSpring`, `ChargingHandle`, `Trigger`, `FireSelector`, `BoltCatch`, `EjectionPortCover`, `Magazine_*`, `Barrel_Assembly`, `MuzzleAnchor`, `Muzzle_*`, `EjectionPortAnchor`, `BrassCasing_*`).
   - Render multi-angle contact sheets via `baku` (`render_contact_sheet`) and visually inspect via `read_file` before exporting `.glb`.
2. Register the firearm in `web/firearms/manifest.json` (`status: "ready"`) with `web/firearms/<id>/profile.json` and `web/firearms/<id>/patch-template.json` (6 outputs: `main`, `blast`, `mech`, `crack`, `shells`, `tail`).
3. Verify end-to-end:
   - `./web/build.sh` + `node --check web/js/*.js` + `physfx validate` across all `env × surface × perspective × muzzle` combinations.
   - Local `/physfx/` subpath test in headless Chromium (0 console errors, 0 warnings, 0 404s, WebGL `model.glb` + `AudioWorklet` `LIVE`).
