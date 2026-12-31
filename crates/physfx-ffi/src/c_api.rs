//! Panic-safe, zero-allocation hot-path C99 ABI over [`physfx_graph::CompiledGraph`].
//!
//! All `process_block`, `read_output_*`, `render_*`, `macro_set`, `node_param_set`,
//! `trigger_event`, and `reset` entry points perform **zero heap allocations** on success.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

use physfx_core::math::FRAC_1_SQRT_2;
use physfx_core::signal::{AudioSlice, ChannelCount, DEFAULT_BLOCK_SIZE};
use physfx_graph::{
    CompileOptions, CompiledGraph, NodeParamHandle, NodeRegistry, Patch, default_registry,
    parse_patch_json, parse_patch_toml,
};

use crate::error::{
    PhysfxStatus, clear_last_error, last_error_code, last_error_message_ptr, set_last_error,
    status_from_graph_error, status_from_runtime_error,
};

/// Current C-ABI version (matches Patch schema v2.0).
pub const PHYSFX_ABI_VERSION: u32 = 2;

/// Patch input format selector for [`PhysfxCompileOptions::format`].
pub const PHYSFX_FORMAT_AUTO: u8 = 0;
pub const PHYSFX_FORMAT_JSON: u8 = 1;
pub const PHYSFX_FORMAT_TOML: u8 = 2;

/// Opaque compiled audio graph handle owned by C/C++/C#/WASM callers.
pub struct PhysfxGraph {
    inner: CompiledGraph,
}

/// C-compatible compile options passed to [`physfx_graph_create`] / [`physfx_graph_create_cstr`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysfxCompileOptions {
    /// Override `patch.render.sample_rate` in Hz (`0` = use patch's declared sample rate).
    pub sample_rate_override: u32,
    /// Maximum internal processing block size in frames (`0` = default 64, max 256).
    pub max_block_size: u32,
    /// Global seed override (used only when `has_seed_override != 0`).
    pub seed_override: u64,
    /// Non-zero to override `patch.render.seed` with `seed_override`.
    pub has_seed_override: u8,
    /// Deterministic variation index for per-node PRNG & jitter derivation.
    pub variation_index: u32,
    /// Non-zero to apply `variations.jitter` rules at compile time.
    pub apply_jitter: u8,
    /// Patch format: `0` = auto-detect, `1` = JSON, `2` = TOML.
    pub format: u8,
}

impl Default for PhysfxCompileOptions {
    fn default() -> Self {
        Self {
            sample_rate_override: 0,
            max_block_size: DEFAULT_BLOCK_SIZE as u32,
            seed_override: 0,
            has_seed_override: 0,
            variation_index: 0,
            apply_jitter: 0,
            format: PHYSFX_FORMAT_AUTO,
        }
    }
}

pub(crate) fn shared_registry() -> &'static NodeRegistry {
    static REGISTRY: OnceLock<NodeRegistry> = OnceLock::new();
    REGISTRY.get_or_init(default_registry)
}

pub(crate) fn parse_patch_with_format(
    text: &str,
    format: u8,
) -> Result<Patch, physfx_graph::GraphError> {
    match format {
        PHYSFX_FORMAT_JSON => parse_patch_json(text),
        PHYSFX_FORMAT_TOML => parse_patch_toml(text),
        _ => {
            let trimmed = text.trim_start_matches('\u{feff}').trim_start();
            if trimmed.starts_with('{') {
                parse_patch_json(text)
            } else {
                parse_patch_toml(text)
            }
        }
    }
}

fn compile_from_str(
    text: &str,
    opts: PhysfxCompileOptions,
) -> Result<CompiledGraph, (PhysfxStatus, String)> {
    let patch = parse_patch_with_format(text, opts.format)
        .map_err(|e| (status_from_graph_error(&e), e.to_string()))?;

    let max_block_size = if opts.max_block_size == 0 {
        DEFAULT_BLOCK_SIZE
    } else {
        opts.max_block_size as usize
    };
    let sample_rate_override = (opts.sample_rate_override != 0).then_some(opts.sample_rate_override);
    let seed_override = (opts.has_seed_override != 0).then_some(opts.seed_override);

    let compile_opts = CompileOptions {
        macro_overrides: BTreeMap::new(),
        variation_index: opts.variation_index,
        apply_jitter: opts.apply_jitter != 0,
        seed_override,
        sample_rate_override,
        max_block_size,
    };

    CompiledGraph::compile_with_options(&patch, shared_registry(), &compile_opts)
        .map_err(|e| (status_from_graph_error(&e), e.to_string()))
}

#[inline]
fn ffi_guard_status<F: FnOnce() -> i32>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => set_last_error(
            PhysfxStatus::ErrorInternal,
            "unexpected Rust panic caught at physfx FFI boundary",
        ),
    }
}

#[inline]
unsafe fn cstr_to_str<'a>(ptr: *const c_char, arg_name: &str) -> Result<&'a str, i32> {
    if ptr.is_null() {
        return Err(set_last_error(
            PhysfxStatus::ErrorInvalidArg,
            arg_name,
        ));
    }
    // SAFETY: Caller passed a non-null NUL-terminated C string pointer.
    match unsafe { CStr::from_ptr(ptr) }.to_str() {
        Ok(s) => Ok(s),
        Err(_) => Err(set_last_error(
            PhysfxStatus::ErrorInvalidArg,
            "string argument is not valid UTF-8",
        )),
    }
}

/// Copies a Rust `&str` into a C buffer as a NUL-terminated string, returning the full UTF-8 byte
/// length (excluding NUL) as a non-negative `i32` (standard `snprintf`-style length query when
/// `out_buf` is NULL or `out_buf_len == 0`).
unsafe fn write_c_string_buf(s: &str, out_buf: *mut c_char, out_buf_len: usize) -> i32 {
    let bytes = s.as_bytes();
    if !out_buf.is_null() && out_buf_len > 0 {
        let copy_len = bytes.len().min(out_buf_len - 1);
        // SAFETY: `out_buf` is valid for `out_buf_len` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), copy_len);
            *out_buf.add(copy_len) = 0;
        }
    }
    i32::try_from(bytes.len()).unwrap_or(i32::MAX)
}

#[inline]
pub(crate) fn copy_slice_to_planar(
    slice: AudioSlice<'_>,
    out_left: &mut [f32],
    out_right: Option<&mut [f32]>,
) {
    let frames = slice.frames();
    match (slice, out_right) {
        (AudioSlice::Mono(src), None) => {
            out_left[..frames].copy_from_slice(src);
        }
        (AudioSlice::Mono(src), Some(dst_r)) => {
            let g = FRAC_1_SQRT_2 as f32;
            for ((l, r), &x) in out_left[..frames]
                .iter_mut()
                .zip(dst_r[..frames].iter_mut())
                .zip(src.iter())
            {
                let v = x * g;
                *l = v;
                *r = v;
            }
        }
        (AudioSlice::Stereo(src_l, src_r), Some(dst_r)) => {
            out_left[..frames].copy_from_slice(src_l);
            dst_r[..frames].copy_from_slice(src_r);
        }
        (AudioSlice::Stereo(src_l, src_r), None) => {
            for (dst, (&l, &r)) in out_left[..frames]
                .iter_mut()
                .zip(src_l.iter().zip(src_r.iter()))
            {
                *dst = 0.5 * (l + r);
            }
        }
    }
}

#[inline]
pub(crate) fn copy_slice_to_interleaved(
    slice: AudioSlice<'_>,
    out_interleaved: &mut [f32],
    out_channels: ChannelCount,
) {
    let frames = slice.frames();
    match (slice, out_channels) {
        (AudioSlice::Mono(src), ChannelCount::Mono) => {
            out_interleaved[..frames].copy_from_slice(src);
        }
        (AudioSlice::Mono(src), ChannelCount::Stereo) => {
            let g = FRAC_1_SQRT_2 as f32;
            for (i, &x) in src.iter().enumerate() {
                let v = x * g;
                let base = i * 2;
                out_interleaved[base] = v;
                out_interleaved[base + 1] = v;
            }
        }
        (AudioSlice::Stereo(src_l, src_r), ChannelCount::Stereo) => {
            for (i, (&l, &r)) in src_l.iter().zip(src_r.iter()).enumerate() {
                let base = i * 2;
                out_interleaved[base] = l;
                out_interleaved[base + 1] = r;
            }
        }
        (AudioSlice::Stereo(src_l, src_r), ChannelCount::Mono) => {
            for (dst, (&l, &r)) in out_interleaved[..frames]
                .iter_mut()
                .zip(src_l.iter().zip(src_r.iter()))
            {
                *dst = 0.5 * (l + r);
            }
        }
    }
}

// ============================================================================
// Version & Thread-Local Diagnostics
// ============================================================================

#[unsafe(no_mangle)]
pub extern "C" fn physfx_abi_version() -> u32 {
    PHYSFX_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn physfx_compile_options_default() -> PhysfxCompileOptions {
    PhysfxCompileOptions::default()
}

#[unsafe(no_mangle)]
pub extern "C" fn physfx_last_error_code() -> i32 {
    last_error_code()
}

#[unsafe(no_mangle)]
pub extern "C" fn physfx_last_error_message() -> *const c_char {
    last_error_message_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn physfx_clear_last_error() {
    clear_last_error();
}

// ============================================================================
// Graph Lifecycle
// ============================================================================

/// Compiles a UTF-8 JSON or TOML patch buffer into an opaque [`PhysfxGraph`] handle.
///
/// # Safety
/// - `patch_utf8` must point to at least `patch_len` readable bytes (or be null, which returns `PHYSFX_ERROR_INVALID_ARG`).
/// - `options`, if non-null, must point to a readable [`PhysfxCompileOptions`].
/// - `out_graph` must be a valid writable pointer to receive the allocated handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_create(
    patch_utf8: *const u8,
    patch_len: usize,
    options: *const PhysfxCompileOptions,
    out_graph: *mut *mut PhysfxGraph,
) -> i32 {
    ffi_guard_status(|| {
        if out_graph.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_graph pointer must not be NULL",
            );
        }
        // SAFETY: `out_graph` was verified non-null.
        unsafe { *out_graph = std::ptr::null_mut() };

        if patch_utf8.is_null() || patch_len == 0 {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "patch_utf8 must be non-NULL and patch_len must be > 0",
            );
        }
        // SAFETY: Caller guarantees `patch_utf8` points to `patch_len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(patch_utf8, patch_len) };
        let Ok(text) = std::str::from_utf8(bytes) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "patch source is not valid UTF-8",
            );
        };

        let opts = if options.is_null() {
            PhysfxCompileOptions::default()
        } else {
            // SAFETY: Caller passed a valid readable `PhysfxCompileOptions` pointer.
            unsafe { *options }
        };

        match compile_from_str(text, opts) {
            Ok(inner) => {
                clear_last_error();
                let boxed = Box::new(PhysfxGraph { inner });
                // SAFETY: `out_graph` was verified non-null.
                unsafe { *out_graph = Box::into_raw(boxed) };
                PhysfxStatus::Ok.as_i32()
            }
            Err((status, msg)) => set_last_error(status, &msg),
        }
    })
}

/// Compiles a NUL-terminated UTF-8 C string patch into an opaque [`PhysfxGraph`] handle.
///
/// # Safety
/// - `patch_cstr` must be a valid NUL-terminated C string (or null, which returns `PHYSFX_ERROR_INVALID_ARG`).
/// - `options`, if non-null, must point to a readable [`PhysfxCompileOptions`].
/// - `out_graph` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_create_cstr(
    patch_cstr: *const c_char,
    options: *const PhysfxCompileOptions,
    out_graph: *mut *mut PhysfxGraph,
) -> i32 {
    ffi_guard_status(|| {
        if out_graph.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_graph pointer must not be NULL",
            );
        }
        // SAFETY: `out_graph` was verified non-null.
        unsafe { *out_graph = std::ptr::null_mut() };

        // SAFETY: Validated inside `cstr_to_str`.
        let text = match unsafe { cstr_to_str(patch_cstr, "patch_cstr must not be NULL") } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let opts = if options.is_null() {
            PhysfxCompileOptions::default()
        } else {
            // SAFETY: Caller passed a valid readable `PhysfxCompileOptions` pointer.
            unsafe { *options }
        };

        match compile_from_str(text, opts) {
            Ok(inner) => {
                clear_last_error();
                let boxed = Box::new(PhysfxGraph { inner });
                // SAFETY: `out_graph` was verified non-null.
                unsafe { *out_graph = Box::into_raw(boxed) };
                PhysfxStatus::Ok.as_i32()
            }
            Err((status, msg)) => set_last_error(status, &msg),
        }
    })
}

/// Flat-argument variant of [`physfx_graph_create`] tailored for C# P/Invoke, ctypes, and raw
/// linear-memory WebAssembly callers avoiding struct padding rules.
///
/// # Safety
/// - `patch_utf8` must point to `patch_len` readable bytes.
/// - `out_graph` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_create_ex(
    patch_utf8: *const u8,
    patch_len: usize,
    sample_rate_override: u32,
    max_block_size: u32,
    seed_override: u64,
    has_seed_override: u8,
    variation_index: u32,
    apply_jitter: u8,
    format: u8,
    out_graph: *mut *mut PhysfxGraph,
) -> i32 {
    let opts = PhysfxCompileOptions {
        sample_rate_override,
        max_block_size,
        seed_override,
        has_seed_override,
        variation_index,
        apply_jitter,
        format,
    };
    // SAFETY: Forwarded directly with valid stack `opts` pointer.
    unsafe { physfx_graph_create(patch_utf8, patch_len, &opts, out_graph) }
}

/// Destroys a [`PhysfxGraph`] created by `physfx_graph_create*` (no-op if null).
///
/// # Safety
/// `graph` must be null or a live pointer returned by `physfx_graph_create*` that has not
/// previously been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_destroy(graph: *mut PhysfxGraph) {
    if graph.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `graph` was allocated by `Box::into_raw` in `physfx_graph_create*`.
        drop(unsafe { Box::from_raw(graph) });
    }));
}

/// Resets all DSP states, PDC delays, event cursors, and live params back to sample 0 (zero-alloc).
///
/// # Safety
/// `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_reset(graph: *mut PhysfxGraph) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        g.inner.reset();
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

// ============================================================================
// Graph Metadata & Introspection
// ============================================================================

/// Returns the compiled sample rate in Hz (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_sample_rate(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.sample_rate().as_u32())
}

/// Returns the configured render channel count (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_channels(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.channels().as_usize() as u32)
}

/// Returns the nominal patch duration in seconds (`0.0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_duration_s(graph: *const PhysfxGraph) -> f64 {
    unsafe { graph.as_ref() }.map_or(0.0, |g| g.inner.duration_s())
}

/// Returns the compiled maximum internal block size in frames (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_max_block_size(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.max_block_size() as u32)
}

/// Returns the total PDC output latency in samples (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_pdc_latency_samples(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.total_pdc_latency_samples() as u32)
}

/// Returns the current sample cursor (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_sample_cursor(graph: *const PhysfxGraph) -> u64 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.sample_cursor())
}

/// Returns the maximum fundamental period in seconds across periodic nodes (`0.0` if none).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_fundamental_period_s(graph: *const PhysfxGraph) -> f64 {
    unsafe { graph.as_ref() }
        .and_then(|g| g.inner.fundamental_period_s())
        .unwrap_or(0.0)
}

/// Returns the maximum physical acoustic arrival delay in seconds (`-1.0` if none).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_physical_arrival_delay_s(graph: *const PhysfxGraph) -> f64 {
    unsafe { graph.as_ref() }
        .and_then(|g| g.inner.physical_arrival_delay_s())
        .unwrap_or(-1.0)
}

// ============================================================================
// Real-Time Macro RTPC Controls (Zero-Alloc Hot Path)
// ============================================================================

/// Returns the number of declared macros (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_macro_count(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.macro_count() as u32)
}

/// Copies the NUL-terminated UTF-8 name of macro `slot` into `out_buf`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - If `out_buf` is non-null, it must be writable for `out_buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_macro_name(
    graph: *const PhysfxGraph,
    slot: u16,
    out_buf: *mut c_char,
    out_buf_len: usize,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some(name) = g.inner.macro_name(slot) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "macro slot out of bounds",
            );
        };
        clear_last_error();
        unsafe { write_c_string_buf(name, out_buf, out_buf_len) }
    })
}

/// Resolves a macro name C string to its compact `u16` slot index.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `name_cstr` must be a valid NUL-terminated C string; `out_slot` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_macro_slot(
    graph: *const PhysfxGraph,
    name_cstr: *const c_char,
    out_slot: *mut u16,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        if out_slot.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_slot pointer must not be NULL",
            );
        }
        let name = match unsafe { cstr_to_str(name_cstr, "name_cstr must not be NULL") } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let Some(slot) = g.inner.macro_slot(name) else {
            return set_last_error(PhysfxStatus::ErrorInvalidArg, "unknown macro name");
        };
        unsafe { *out_slot = slot };
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Writes the validated `[min, max]` bounds of macro `slot`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - Non-null `out_min` / `out_max` pointers must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_macro_bounds(
    graph: *const PhysfxGraph,
    slot: u16,
    out_min: *mut f64,
    out_max: *mut f64,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some((min, max)) = g.inner.macro_bounds(slot) else {
            return set_last_error(PhysfxStatus::ErrorInvalidArg, "macro slot out of bounds");
        };
        if !out_min.is_null() {
            unsafe { *out_min = min };
        }
        if !out_max.is_null() {
            unsafe { *out_max = max };
        }
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Reads the current runtime value of macro `slot`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `out_value` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_macro_get(
    graph: *const PhysfxGraph,
    slot: u16,
    out_value: *mut f64,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        if out_value.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_value pointer must not be NULL",
            );
        }
        let Some(val) = g.inner.macro_value(slot) else {
            return set_last_error(PhysfxStatus::ErrorInvalidArg, "macro slot out of bounds");
        };
        unsafe { *out_value = val };
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Updates macro `slot` with zero heap allocations on success.
///
/// # Safety
/// `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_macro_set(
    graph: *mut PhysfxGraph,
    slot: u16,
    value: f64,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        match g.inner.set_macro_by_slot(slot, value) {
            Ok(()) => {
                clear_last_error();
                PhysfxStatus::Ok.as_i32()
            }
            Err(err) => set_last_error(status_from_runtime_error(&err), &err.to_string()),
        }
    })
}

// ============================================================================
// Real-Time Direct Node Parameter Handles & Live Event Triggers (Zero-Alloc)
// ============================================================================

/// Returns the number of compiled nodes (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_count(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.node_count() as u32)
}

/// Copies the NUL-terminated UTF-8 ID of `node_index` into `out_buf`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - If `out_buf` is non-null, it must be writable for `out_buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_name(
    graph: *const PhysfxGraph,
    node_index: u32,
    out_buf: *mut c_char,
    out_buf_len: usize,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some(name) = g.inner.node_name(node_index as usize) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "node_index out of bounds",
            );
        };
        clear_last_error();
        unsafe { write_c_string_buf(name, out_buf, out_buf_len) }
    })
}

/// Resolves a node ID C string to its topological `node_index`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `node_id_cstr` must be a valid NUL-terminated C string; `out_node_index` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_index(
    graph: *const PhysfxGraph,
    node_id_cstr: *const c_char,
    out_node_index: *mut u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        if out_node_index.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_node_index pointer must not be NULL",
            );
        }
        let id = match unsafe { cstr_to_str(node_id_cstr, "node_id_cstr must not be NULL") } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let Some(idx) = g.inner.node_index(id) else {
            return set_last_error(PhysfxStatus::ErrorInvalidArg, "unknown node id");
        };
        unsafe { *out_node_index = idx as u32 };
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Returns the number of directly addressable modulatable node parameters (`0` if null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_count(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.node_param_count() as u32)
}

/// Resolves `(node_id, param_name)` to a compact `u32` handle for O(1) zero-alloc updates.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `node_id_cstr` and `param_name_cstr` must be valid NUL-terminated C strings.
/// - `out_handle` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_handle(
    graph: *const PhysfxGraph,
    node_id_cstr: *const c_char,
    param_name_cstr: *const c_char,
    out_handle: *mut u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        if out_handle.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_handle pointer must not be NULL",
            );
        }
        let node_id = match unsafe { cstr_to_str(node_id_cstr, "node_id_cstr must not be NULL") } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let param_name =
            match unsafe { cstr_to_str(param_name_cstr, "param_name_cstr must not be NULL") } {
                Ok(s) => s,
                Err(code) => return code,
            };
        let Some(handle) = g.inner.node_param_handle(node_id, param_name) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "unknown node_id or modulatable param_name",
            );
        };
        unsafe { *out_handle = handle.as_u32() };
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Copies the NUL-terminated UTF-8 owning node ID of direct node parameter `handle` into `out_buf`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - If `out_buf` is non-null, it must be writable for `out_buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_node_name(
    graph: *const PhysfxGraph,
    handle: u32,
    out_buf: *mut c_char,
    out_buf_len: usize,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some((node_id, _, _, _)) = g.inner.node_param_info(NodeParamHandle::from_raw(handle))
        else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "node param handle out of bounds",
            );
        };
        clear_last_error();
        unsafe { write_c_string_buf(node_id, out_buf, out_buf_len) }
    })
}

/// Copies the NUL-terminated UTF-8 parameter name of direct node parameter `handle` into `out_buf`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - If `out_buf` is non-null, it must be writable for `out_buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_name(
    graph: *const PhysfxGraph,
    handle: u32,
    out_buf: *mut c_char,
    out_buf_len: usize,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some((_, param_name, _, _)) =
            g.inner.node_param_info(NodeParamHandle::from_raw(handle))
        else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "node param handle out of bounds",
            );
        };
        clear_last_error();
        unsafe { write_c_string_buf(param_name, out_buf, out_buf_len) }
    })
}

/// Writes the validated `[min, max]` bounds of a direct node parameter `handle`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - Non-null `out_min` / `out_max` pointers must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_bounds(
    graph: *const PhysfxGraph,
    handle: u32,
    out_min: *mut f64,
    out_max: *mut f64,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some((min, max)) = g
            .inner
            .node_param_bounds(NodeParamHandle::from_raw(handle))
        else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "node param handle out of bounds",
            );
        };
        if !out_min.is_null() {
            unsafe { *out_min = min };
        }
        if !out_max.is_null() {
            unsafe { *out_max = max };
        }
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Reads the last set/initial runtime value of a direct node parameter `handle`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `out_value` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_get(
    graph: *const PhysfxGraph,
    handle: u32,
    out_value: *mut f64,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        if out_value.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_value pointer must not be NULL",
            );
        }
        let Some(val) = g
            .inner
            .node_param_value(NodeParamHandle::from_raw(handle))
        else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "node param handle out of bounds",
            );
        };
        unsafe { *out_value = val };
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Updates a modulatable node parameter by handle with zero heap allocations on success.
///
/// # Safety
/// `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_node_param_set(
    graph: *mut PhysfxGraph,
    handle: u32,
    value: f64,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        match g
            .inner
            .set_node_param_by_handle(NodeParamHandle::from_raw(handle), value)
        {
            Ok(()) => {
                clear_last_error();
                PhysfxStatus::Ok.as_i32()
            }
            Err(err) => set_last_error(status_from_runtime_error(&err), &err.to_string()),
        }
    })
}

/// Schedules a sample-accurate live event on `node_index` at `sample_offset` (zero-alloc).
///
/// # Safety
/// `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_trigger_event(
    graph: *mut PhysfxGraph,
    node_index: u32,
    sample_offset: u32,
    velocity: f64,
    tag: u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        match g
            .inner
            .trigger_event(node_index as usize, sample_offset as usize, velocity, tag)
        {
            Ok(()) => {
                clear_last_error();
                PhysfxStatus::Ok.as_i32()
            }
            Err(err) => set_last_error(status_from_runtime_error(&err), &err.to_string()),
        }
    })
}

// ============================================================================
// Outputs & Real-Time Audio Rendering (Zero-Alloc Hot Path)
// ============================================================================

/// Returns the number of declared output buses (`0` if `graph` is null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_output_count(graph: *const PhysfxGraph) -> u32 {
    unsafe { graph.as_ref() }.map_or(0, |g| g.inner.output_count() as u32)
}

/// Copies the NUL-terminated UTF-8 name of `output_index` into `out_buf`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - If `out_buf` is non-null, it must be writable for `out_buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_output_name(
    graph: *const PhysfxGraph,
    output_index: u32,
    out_buf: *mut c_char,
    out_buf_len: usize,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let Some(name) = g.inner.output_name(output_index as usize) else {
            return -set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "output_index out of bounds",
            );
        };
        clear_last_error();
        unsafe { write_c_string_buf(name, out_buf, out_buf_len) }
    })
}

/// Resolves a declared output bus name C string to its compact `output_index`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `output_name_cstr` must be a valid NUL-terminated C string; `out_index` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_output_index(
    graph: *const PhysfxGraph,
    output_name_cstr: *const c_char,
    out_index: *mut u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        if out_index.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_index pointer must not be NULL",
            );
        }
        let name =
            match unsafe { cstr_to_str(output_name_cstr, "output_name_cstr must not be NULL") } {
                Ok(s) => s,
                Err(code) => return code,
            };
        let Some(idx) = g.inner.output_index(name) else {
            return set_last_error(PhysfxStatus::ErrorInvalidArg, "unknown output bus name");
        };
        unsafe { *out_index = idx as u32 };
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Returns the channel count (`1` or `2`) of `output_index` (`0` if invalid/null).
///
/// # Safety
/// `graph` must be null or a valid [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_output_channels(
    graph: *const PhysfxGraph,
    output_index: u32,
) -> u32 {
    unsafe { graph.as_ref() }
        .and_then(|g| g.inner.output_channels(output_index as usize))
        .map_or(0, |ch| ch.as_usize() as u32)
}

/// Processes one DSP block (`0 < frames <= max_block_size`) with zero heap allocations.
///
/// # Safety
/// `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_process_block(
    graph: *mut PhysfxGraph,
    frames: u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        match g.inner.process_block(frames as usize) {
            Ok(()) => {
                clear_last_error();
                PhysfxStatus::Ok.as_i32()
            }
            Err(err) => set_last_error(status_from_runtime_error(&err), &err.to_string()),
        }
    })
}

/// Copies the last processed block from `output_index` into planar `out_left` / optional `out_right`.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `out_left` (and `out_right` when non-null) must be writable for at least `frames` `f32` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_read_output_planar(
    graph: *const PhysfxGraph,
    output_index: u32,
    out_left: *mut f32,
    out_right: *mut f32,
    frames: u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let n = frames as usize;
        if n == 0 {
            clear_last_error();
            return PhysfxStatus::Ok.as_i32();
        }
        if out_left.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_left pointer must not be NULL",
            );
        }
        let Some(slice) = g.inner.output_by_index(output_index as usize) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "output_index out of bounds",
            );
        };
        if n != slice.frames() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "frames does not match last processed block frame count",
            );
        }
        // SAFETY: Caller guarantees `out_left` (and optional `out_right`) hold `n` writable `f32`s.
        let left_mut = unsafe { std::slice::from_raw_parts_mut(out_left, n) };
        let right_mut = if out_right.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts_mut(out_right, n) })
        };
        copy_slice_to_planar(slice, left_mut, right_mut);
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Copies the last processed block from `output_index` into interleaved `f32` samples.
///
/// # Safety
/// - `graph` must be null or a valid [`PhysfxGraph`] handle.
/// - `out_interleaved` must be writable for at least `frames * out_channels` `f32` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_read_output_interleaved(
    graph: *const PhysfxGraph,
    output_index: u32,
    out_interleaved: *mut f32,
    out_channels: u32,
    frames: u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_ref() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let ch = match out_channels {
            1 => ChannelCount::Mono,
            2 => ChannelCount::Stereo,
            _ => {
                return set_last_error(
                    PhysfxStatus::ErrorInvalidArg,
                    "out_channels must be 1 (mono) or 2 (stereo)",
                );
            }
        };
        let n = frames as usize;
        if n == 0 {
            clear_last_error();
            return PhysfxStatus::Ok.as_i32();
        }
        if out_interleaved.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_interleaved pointer must not be NULL",
            );
        }
        let Some(slice) = g.inner.output_by_index(output_index as usize) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "output_index out of bounds",
            );
        };
        if n != slice.frames() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "frames does not match last processed block frame count",
            );
        }
        let Some(total_samples) = n.checked_mul(ch.as_usize()) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "interleaved sample count overflow",
            );
        };
        // SAFETY: Caller guarantees `out_interleaved` holds `frames * out_channels` writable `f32`s.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_interleaved, total_samples) };
        copy_slice_to_interleaved(slice, dst, ch);
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Processes `total_frames` of arbitrary host callback size (chunked internally by
/// `max_block_size` with **zero heap allocations**) and writes the `"main"` output bus
/// directly into `out_interleaved`.
///
/// # Safety
/// - `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
/// - `out_interleaved` must be writable for at least `total_frames * out_channels` `f32` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_render_interleaved(
    graph: *mut PhysfxGraph,
    out_interleaved: *mut f32,
    out_channels: u32,
    total_frames: u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let ch = match out_channels {
            1 => ChannelCount::Mono,
            2 => ChannelCount::Stereo,
            _ => {
                return set_last_error(
                    PhysfxStatus::ErrorInvalidArg,
                    "out_channels must be 1 (mono) or 2 (stereo)",
                );
            }
        };
        let total = total_frames as usize;
        if total == 0 {
            clear_last_error();
            return PhysfxStatus::Ok.as_i32();
        }
        if out_interleaved.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_interleaved pointer must not be NULL",
            );
        }
        let ch_usize = ch.as_usize();
        let Some(total_samples) = total.checked_mul(ch_usize) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "interleaved sample count overflow",
            );
        };
        // SAFETY: Caller guarantees `out_interleaved` holds `total_frames * out_channels` `f32`s.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_interleaved, total_samples) };
        let max_blk = g.inner.max_block_size();
        let mut rendered = 0usize;
        while rendered < total {
            let chunk = max_blk.min(total - rendered);
            if let Err(err) = g.inner.process_block(chunk) {
                return set_last_error(status_from_runtime_error(&err), &err.to_string());
            }
            let sample_offset = rendered * ch_usize;
            copy_slice_to_interleaved(
                g.inner.main_output(),
                &mut dst[sample_offset..sample_offset + chunk * ch_usize],
                ch,
            );
            rendered += chunk;
        }
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

/// Processes `total_frames` of arbitrary host callback size (chunked internally by
/// `max_block_size` with **zero heap allocations**) and writes the `"main"` output bus
/// directly into planar `out_left` (and optional `out_right`).
///
/// # Safety
/// - `graph` must be null or a valid, exclusively borrowed [`PhysfxGraph`] handle.
/// - `out_left` (and `out_right` when non-null) must be writable for at least `total_frames` `f32` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_graph_render_planar(
    graph: *mut PhysfxGraph,
    out_left: *mut f32,
    out_right: *mut f32,
    total_frames: u32,
) -> i32 {
    ffi_guard_status(|| {
        let Some(g) = (unsafe { graph.as_mut() }) else {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "graph handle must not be NULL",
            );
        };
        let total = total_frames as usize;
        if total == 0 {
            clear_last_error();
            return PhysfxStatus::Ok.as_i32();
        }
        if out_left.is_null() {
            return set_last_error(
                PhysfxStatus::ErrorInvalidArg,
                "out_left pointer must not be NULL",
            );
        }
        // SAFETY: Caller guarantees `out_left` (and optional `out_right`) hold `total_frames` `f32`s.
        let dst_l = unsafe { std::slice::from_raw_parts_mut(out_left, total) };
        let mut dst_r = if out_right.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts_mut(out_right, total) })
        };
        let max_blk = g.inner.max_block_size();
        let mut rendered = 0usize;
        while rendered < total {
            let chunk = max_blk.min(total - rendered);
            if let Err(err) = g.inner.process_block(chunk) {
                return set_last_error(status_from_runtime_error(&err), &err.to_string());
            }
            let r_slice = dst_r
                .as_deref_mut()
                .map(|r| &mut r[rendered..rendered + chunk]);
            copy_slice_to_planar(
                g.inner.main_output(),
                &mut dst_l[rendered..rendered + chunk],
                r_slice,
            );
            rendered += chunk;
        }
        clear_last_error();
        PhysfxStatus::Ok.as_i32()
    })
}

// ============================================================================
// Raw Linear-Memory Allocator Exports for Standalone WebAssembly Hosts
// ============================================================================

#[cfg(target_arch = "wasm32")]
const WASM_ALLOC_ALIGN: usize = 8;

/// Allocates `size` bytes (8-byte aligned) in WebAssembly linear memory for raw
/// `WebAssembly.instantiate` / AudioWorklet hosts.
///
/// # Safety
/// Returned non-null pointer must later be released with [`physfx_free`] using the exact same `size`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = std::alloc::Layout::from_size_align(size, WASM_ALLOC_ALIGN) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `size > 0` and alignment is a valid power of two.
    unsafe { std::alloc::alloc(layout) }
}

/// Frees a buffer previously allocated by [`physfx_alloc`].
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by [`physfx_alloc`] with the exact same `size`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn physfx_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    if let Ok(layout) = std::alloc::Layout::from_size_align(size, WASM_ALLOC_ALIGN) {
        // SAFETY: `ptr` and `size` match a live allocation from `physfx_alloc`.
        unsafe { std::alloc::dealloc(ptr, layout) };
    }
}
