# `physfx-ffi` — Real-Time C-ABI & WebAssembly Runtime Bindings

`physfx-ffi` exposes the zero-allocation `physfx` DSP runtime (`physfx-core` + `physfx-physics` + `physfx-fx` + `physfx-graph`) to native game engines (Godot, Unity, Unreal), audio middleware plugins (Wwise, FMOD), C/C++ hosts, and web browsers (WebAssembly / WebAudio `AudioWorklet`) without pulling in offline I/O, analysis, `rayon`, or `tokio`.

## Native C / C++ / C# / Middleware Build

```bash
cargo build -p physfx-ffi --release
```

Artifacts:
- Header: `crates/physfx-ffi/include/physfx.h` (C99 & C++11 compatible)
- Shared library: `target/release/libphysfx_ffi.{so,dylib,dll}`
- Static library: `target/release/libphysfx_ffi.{a,lib}`

### Audio-Thread Real-Time Contract

- Call `physfx_graph_create*` / `physfx_graph_destroy` off the audio thread.
- Every hot-path call (`physfx_graph_process_block`, `physfx_graph_read_output_*`, `physfx_graph_render_*`, `physfx_graph_macro_set`, `physfx_graph_node_param_set`, `physfx_graph_trigger_event`, `physfx_graph_reset`) performs **zero heap allocations** on success.
- Use `physfx_graph_render_interleaved` or `physfx_graph_render_planar` for arbitrary host callback sizes (128, 256, 512, 1024 frames); `physfx-ffi` chunks internally at `max_block_size` with zero allocations.

## WebAssembly Builds

### 1. Standalone Linear-Memory WASM (Zero JS Dependencies / Direct `AudioWorkletProcessor`)

```bash
cargo build -p physfx-ffi --target wasm32-unknown-unknown --release
```

Exports the complete `physfx_*` C-ABI plus 8-byte-aligned `physfx_alloc(size)` / `physfx_free(ptr, size)` helpers for direct `WebAssembly.instantiate` usage (see `tests/wasm_harness.mjs`).

### 2. Ergonomic JS/TS Bindings (`wasm-bindgen`)

```bash
cargo build -p physfx-ffi --target wasm32-unknown-unknown --features wasm --release
# Or package with wasm-pack:
# wasm-pack build crates/physfx-ffi --target web -- --features wasm
```

Exposes the `PhysfxGraph` class (`fromJson`, `fromToml`, `setMacro`, `setNodeParam`, `triggerEvent`, `renderInterleaved`, `renderStereoPlanar`, `processBlock`, `copyOutputInterleaved`, `copyOutputPlanar`, `reset`) ready to run directly inside a WebAudio `AudioWorkletProcessor`:

```js
class PhysfxProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.graph = PhysfxGraph.fromJson(
      options.processorOptions.patchJson,
      sampleRate, // match WebAudio AudioContext sampleRate
      64
    );
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (out.length >= 2) {
      this.graph.renderStereoPlanar(out[0], out[1]);
    }
    return true;
  }
}
```
