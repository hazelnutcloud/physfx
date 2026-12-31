/*
 * physfx.h — Real-Time C99/C++11 ABI for the `physfx` Procedural Physics Audio Engine
 *
 * ABI Version: 2 (Patch Schema v2.0)
 *
 * Threading & Real-Time Audio Safety Contract:
 *   - Graph creation (`physfx_graph_create*`) and destruction (`physfx_graph_destroy`) allocate
 *     and free heap memory; invoke them off the real-time audio thread.
 *   - All real-time control and rendering functions (`physfx_graph_process_block`,
 *     `physfx_graph_read_output_*`, `physfx_graph_render_*`, `physfx_graph_macro_set`,
 *     `physfx_graph_node_param_set`, `physfx_graph_trigger_event`, `physfx_graph_reset`)
 *     perform ZERO heap allocations on success and are safe for real-time audio callbacks.
 *   - A single `PhysfxGraph*` instance is NOT concurrently re-entrant across threads; synchronize
 *     calls on a given handle (or use lock-free parameter queues on the host side). Independent
 *     `PhysfxGraph*` handles may run concurrently on separate threads with zero shared mutable state.
 */

#ifndef PHYSFX_H
#define PHYSFX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PHYSFX_ABI_VERSION 2u

/* Standardized status codes matching `physfx` CLI / MCP exit codes (0..6). */
typedef enum PhysfxStatus {
    PHYSFX_OK                  = 0,
    PHYSFX_ERROR_INTERNAL      = 1,
    PHYSFX_ERROR_INVALID_ARG   = 2,
    PHYSFX_ERROR_SCHEMA        = 3,
    PHYSFX_ERROR_TOPOLOGY      = 4,
    PHYSFX_ERROR_NUMERICAL     = 5,
    PHYSFX_ERROR_LIMIT         = 6
} PhysfxStatus;

/* Patch input syntax selector for `PhysfxCompileOptions::format`. */
#define PHYSFX_FORMAT_AUTO 0u
#define PHYSFX_FORMAT_JSON 1u
#define PHYSFX_FORMAT_TOML 2u

/* Opaque compiled DSP graph handle. */
typedef struct PhysfxGraph PhysfxGraph;

/* Compile-time options for `physfx_graph_create` / `physfx_graph_create_cstr`. */
typedef struct PhysfxCompileOptions {
    uint32_t sample_rate_override; /* 0 = use patch.render.sample_rate */
    uint32_t max_block_size;       /* 0 = default (64), max 256 */
    uint64_t seed_override;        /* ignored unless has_seed_override != 0 */
    uint8_t  has_seed_override;    /* 0 = patch seed, non-zero = override */
    uint32_t variation_index;      /* per-node PRNG & jitter variation index */
    uint8_t  apply_jitter;         /* 0 = nominal, non-zero = apply variations.jitter */
    uint8_t  format;               /* PHYSFX_FORMAT_AUTO / JSON / TOML */
} PhysfxCompileOptions;

/* ============================================================================
 * Version & Thread-Local Diagnostics
 * ============================================================================ */

uint32_t physfx_abi_version(void);
PhysfxCompileOptions physfx_compile_options_default(void);

int32_t physfx_last_error_code(void);
/* Returns a NUL-terminated UTF-8 string valid until the next `physfx_*` call on this thread. */
const char *physfx_last_error_message(void);
void physfx_clear_last_error(void);

/* ============================================================================
 * Lifecycle (Init/Teardown — call off the real-time audio thread)
 * ============================================================================ */

int32_t physfx_graph_create(
    const uint8_t *patch_utf8,
    size_t patch_len,
    const PhysfxCompileOptions *options, /* NULL for defaults */
    PhysfxGraph **out_graph
);

int32_t physfx_graph_create_cstr(
    const char *patch_cstr,
    const PhysfxCompileOptions *options, /* NULL for defaults */
    PhysfxGraph **out_graph
);

/* Flat-argument creation helper avoiding struct alignment issues in FFI/P-Invoke/WASM hosts. */
int32_t physfx_graph_create_ex(
    const uint8_t *patch_utf8,
    size_t patch_len,
    uint32_t sample_rate_override,
    uint32_t max_block_size,
    uint64_t seed_override,
    uint8_t has_seed_override,
    uint32_t variation_index,
    uint8_t apply_jitter,
    uint8_t format,
    PhysfxGraph **out_graph
);

/* Null-safe handle destructor. */
void physfx_graph_destroy(PhysfxGraph *graph);

/* Zero-allocation deterministic state reset back to sample 0. */
int32_t physfx_graph_reset(PhysfxGraph *graph);

/* ============================================================================
 * Metadata & Introspection
 * ============================================================================ */

uint32_t physfx_graph_sample_rate(const PhysfxGraph *graph);
uint32_t physfx_graph_channels(const PhysfxGraph *graph);
double   physfx_graph_duration_s(const PhysfxGraph *graph);
uint32_t physfx_graph_max_block_size(const PhysfxGraph *graph);
uint32_t physfx_graph_pdc_latency_samples(const PhysfxGraph *graph);
uint64_t physfx_graph_sample_cursor(const PhysfxGraph *graph);
/* Returns 0.0 when no PeriodicSource node exists in the graph. */
double   physfx_graph_fundamental_period_s(const PhysfxGraph *graph);
/* Returns -1.0 when no AtmosphericPropagation node exists in the graph. */
double   physfx_graph_physical_arrival_delay_s(const PhysfxGraph *graph);

/* ============================================================================
 * Real-Time Macro RTPC Controls (Zero-Alloc Hot Path)
 * ============================================================================ */

uint32_t physfx_graph_macro_count(const PhysfxGraph *graph);
/* Writes NUL-terminated UTF-8 macro name; returns full UTF-8 byte length or negative status. */
int32_t  physfx_graph_macro_name(const PhysfxGraph *graph, uint16_t slot, char *out_buf, size_t out_buf_len);
int32_t  physfx_graph_macro_slot(const PhysfxGraph *graph, const char *name_cstr, uint16_t *out_slot);
int32_t  physfx_graph_macro_bounds(const PhysfxGraph *graph, uint16_t slot, double *out_min, double *out_max);
int32_t  physfx_graph_macro_get(const PhysfxGraph *graph, uint16_t slot, double *out_value);
int32_t  physfx_graph_macro_set(PhysfxGraph *graph, uint16_t slot, double value);

/* ============================================================================
 * Real-Time Direct Node Parameter Handles & Live Event Triggers (Zero-Alloc)
 * ============================================================================ */

uint32_t physfx_graph_node_count(const PhysfxGraph *graph);
int32_t  physfx_graph_node_name(const PhysfxGraph *graph, uint32_t node_index, char *out_buf, size_t out_buf_len);
int32_t  physfx_graph_node_index(const PhysfxGraph *graph, const char *node_id_cstr, uint32_t *out_node_index);

uint32_t physfx_graph_node_param_count(const PhysfxGraph *graph);
int32_t  physfx_graph_node_param_handle(
    const PhysfxGraph *graph,
    const char *node_id_cstr,
    const char *param_name_cstr,
    uint32_t *out_handle
);
int32_t  physfx_graph_node_param_node_name(
    const PhysfxGraph *graph,
    uint32_t handle,
    char *out_buf,
    size_t out_buf_len
);
int32_t  physfx_graph_node_param_name(
    const PhysfxGraph *graph,
    uint32_t handle,
    char *out_buf,
    size_t out_buf_len
);
int32_t  physfx_graph_node_param_bounds(const PhysfxGraph *graph, uint32_t handle, double *out_min, double *out_max);
int32_t  physfx_graph_node_param_get(const PhysfxGraph *graph, uint32_t handle, double *out_value);
int32_t  physfx_graph_node_param_set(PhysfxGraph *graph, uint32_t handle, double value);

/* Schedules a sample-accurate live event at `sample_offset` frames from `sample_cursor`. */
int32_t  physfx_graph_trigger_event(
    PhysfxGraph *graph,
    uint32_t node_index,
    uint32_t sample_offset,
    double velocity,
    uint32_t tag
);

/* ============================================================================
 * Outputs & Real-Time Audio Processing (Zero-Alloc Hot Path)
 * ============================================================================ */

uint32_t physfx_graph_output_count(const PhysfxGraph *graph);
int32_t  physfx_graph_output_name(const PhysfxGraph *graph, uint32_t output_index, char *out_buf, size_t out_buf_len);
int32_t  physfx_graph_output_index(const PhysfxGraph *graph, const char *output_name_cstr, uint32_t *out_index);
uint32_t physfx_graph_output_channels(const PhysfxGraph *graph, uint32_t output_index);

/* Processes one block (0 < frames <= max_block_size) updating all declared output buses. */
int32_t  physfx_graph_process_block(PhysfxGraph *graph, uint32_t frames);

/* Copies the last processed block from `output_index` into planar `out_left` / optional `out_right`. */
int32_t  physfx_graph_read_output_planar(
    const PhysfxGraph *graph,
    uint32_t output_index,
    float *out_left,
    float *out_right, /* NULL for mono destination */
    uint32_t frames
);

/* Copies the last processed block from `output_index` into interleaved `f32` samples (`out_channels` = 1 or 2). */
int32_t  physfx_graph_read_output_interleaved(
    const PhysfxGraph *graph,
    uint32_t output_index,
    float *out_interleaved,
    uint32_t out_channels,
    uint32_t frames
);

/* Arbitrary-length host callback helpers (internally chunked by `max_block_size`, zero-alloc). */
int32_t  physfx_graph_render_interleaved(
    PhysfxGraph *graph,
    float *out_interleaved,
    uint32_t out_channels,
    uint32_t total_frames
);

int32_t  physfx_graph_render_planar(
    PhysfxGraph *graph,
    float *out_left,
    float *out_right, /* NULL for mono destination */
    uint32_t total_frames
);

#ifdef __cplusplus
}
#endif

#endif /* PHYSFX_H */
