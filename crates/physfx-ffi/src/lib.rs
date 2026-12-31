//! `physfx-ffi`: Real-time C-ABI and WebAssembly runtime bindings over `physfx-core`,
//! `physfx-physics`, `physfx-fx`, and `physfx-graph`.
//!
//! Designed specifically for live embedding inside Godot, Unity, Unreal, Wwise/FMOD plugins,
//! C/C++ engines, and web browsers (`WebAssembly` / WebAudio `AudioWorklet`) with:
//! - Lean dependency graph (zero offline I/O, analysis, `rayon`, or `tokio` overhead)
//! - Strictly causal, zero-allocation hot-path block rendering and RTPC control
//! - Panic-safe `extern "C"` C99 ABI paired with [`include/physfx.h`](../include/physfx.h)
//! - Optional `wasm-bindgen` JS/TS bindings (`--features wasm`) plus raw linear-memory
//!   `wasm32` C-ABI exports

pub mod c_api;
pub mod error;
#[cfg(feature = "wasm")]
pub mod wasm;

pub use c_api::*;
pub use error::PhysfxStatus;
#[cfg(feature = "wasm")]
pub use wasm::{WasmPhysfxGraph, wasm_abi_version};
