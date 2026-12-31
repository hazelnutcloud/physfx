# physfx Workspace Rules

## Zero-Sample Procedural Purity & Perceptual Audio Verification
- Keep `physfx` and `web/` **100% procedural (zero bundled audio samples)**. Downloaded reference recordings used for `physfx analyze --reference` or listening comparisons must stay strictly outside the repo (e.g., `/tmp/` or scratch) and must never be committed.
- Never ship new or retuned SFX/foley based solely on spectral numbers or spectrograms: render isolated `.wav` files through the real runtime (`web/js/worklet-processor.js` + `web/assets/physfx_ffi.wasm` or `physfx render`), **listen directly via `read_file`**, and verify against real reference clips when matching physical hardware.

## Rust DSP, Schema & Verification Invariants
- Schema upgrades are permitted (the node catalog is not frozen), but any Rust node/param/config change must:
  1. Preserve `#![no_std]`, zero heap allocations on `process()` / `trigger_event()`, pure `libm` math, and `PressurePa` calibration.
  2. Regenerate `schemas/patch.v2.schema.json` via `physfx schema --all` and update schema-drift tests.
  3. Pass `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo clippy -p physfx-ffi --target wasm32-unknown-unknown --all-features -- -D warnings`, and `PHYSFX_REQUIRE_WASM_TEST=1 cargo test --workspace --all-features` (including cross-ISA native vs. `wasm32` bit-identity).
- Whenever changing `web/firearms/*/patch-template.json` or `web/js/patch-builder.js`, validate every environment × floor-surface × perspective × muzzle combination against `physfx validate` and keep `web/js/*.js` passing `node --check`.

## Web Demo & GitHub Pages Conventions
- Keep `web/` **zero-npm-build** static ES modules with offline vendored libraries in `web/vendor/` and zero external runtime CDN URLs.
- Use subpath-safe relative URLs (`./...`, never leading-slash `/...`) so the demo runs identically at `http://localhost:8080` and GitHub Pages (`https://hazelnutcloud.github.io/physfx/`).
- Never commit `web/assets/physfx_ffi.wasm` (gitignored; compiled fresh by `.github/workflows/pages.yml` and `./web/build.sh`) or untracked `samples/`.
