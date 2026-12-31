//! Dedicated single-test binary enforcing **ZERO heap allocations** across ALL real-time
//! C-ABI hot-path entry points in `physfx-ffi`:
//! - `physfx_graph_process_block`
//! - `physfx_graph_read_output_planar` & `physfx_graph_read_output_interleaved`
//! - `physfx_graph_render_interleaved` & `physfx_graph_render_planar` (arbitrary host quantum)
//! - `physfx_graph_macro_set`, `physfx_graph_macro_get`, `physfx_graph_macro_slot`
//! - `physfx_graph_node_index`, `physfx_graph_node_param_handle`, `physfx_graph_node_param_set`, `physfx_graph_node_param_get`
//! - `physfx_graph_trigger_event`
//! - `physfx_graph_reset`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_ffi::*;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs<F: FnOnce()>(label: &str, f: F) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "C-ABI hot path `{label}` performed {count} heap allocations"
    );
}

#[test]
fn c_abi_realtime_hot_path_performs_zero_heap_allocations() {
    let patch_json = include_str!("../../../presets/assault_rifle_556_downrange.physfx.json");
    let opts = physfx_compile_options_default();

    let mut graph: *mut PhysfxGraph = std::ptr::null_mut();
    let status = unsafe {
        physfx_graph_create(
            patch_json.as_ptr(),
            patch_json.len(),
            &opts,
            &mut graph,
        )
    };
    assert_eq!(status, PhysfxStatus::Ok.as_i32());
    assert!(!graph.is_null());

    let mut punch_slot: u16 = 0;
    assert_eq!(
        unsafe { physfx_graph_macro_slot(graph, c"cinematic_punch".as_ptr(), &mut punch_slot) },
        0
    );
    let mut blast_node_idx: u32 = 0;
    assert_eq!(
        unsafe { physfx_graph_node_index(graph, c"muzzle_blast".as_ptr(), &mut blast_node_idx) },
        0
    );
    let mut master_sub_handle: u32 = 0;
    assert_eq!(
        unsafe {
            physfx_graph_node_param_handle(
                graph,
                c"master".as_ptr(),
                c"sub_punch_db".as_ptr(),
                &mut master_sub_handle,
            )
        },
        0
    );
    let mut main_out_idx: u32 = 0;
    let mut dry_out_idx: u32 = 0;
    assert_eq!(
        unsafe { physfx_graph_output_index(graph, c"main".as_ptr(), &mut main_out_idx) },
        0
    );
    assert_eq!(
        unsafe { physfx_graph_output_index(graph, c"dry".as_ptr(), &mut dry_out_idx) },
        0
    );

    // Pre-allocated host callback buffers (stack/pre-init).
    let mut left_64 = [0.0f32; 64];
    let mut right_64 = [0.0f32; 64];
    let mut inter_64 = [0.0f32; 128];
    let mut inter_128 = [0.0f32; 256];
    let mut left_128 = [0.0f32; 128];
    let mut right_128 = [0.0f32; 128];
    let mut val_out = 0.0f64;

    assert_zero_allocs("physfx-ffi C-ABI hot path", || unsafe {
        for block in 0..32u32 {
            if block == 4 {
                assert_eq!(physfx_graph_macro_set(graph, punch_slot, 0.9), 0);
                assert_eq!(physfx_graph_macro_get(graph, punch_slot, &mut val_out), 0);
                assert_eq!(
                    physfx_graph_node_param_set(graph, master_sub_handle, 5.0),
                    0
                );
                assert_eq!(
                    physfx_graph_node_param_get(graph, master_sub_handle, &mut val_out),
                    0
                );
                assert_eq!(
                    physfx_graph_trigger_event(graph, blast_node_idx, 12, 0.85, 7),
                    0
                );
            }
            assert_eq!(physfx_graph_process_block(graph, 64), 0);
            assert_eq!(
                physfx_graph_read_output_planar(
                    graph,
                    main_out_idx,
                    left_64.as_mut_ptr(),
                    right_64.as_mut_ptr(),
                    64,
                ),
                0
            );
            assert_eq!(
                physfx_graph_read_output_interleaved(
                    graph,
                    dry_out_idx,
                    inter_64.as_mut_ptr(),
                    2,
                    64,
                ),
                0
            );
        }

        // Arbitrary 128-frame AudioWorklet / middleware callbacks (internally chunked at 64 frames).
        assert_eq!(
            physfx_graph_trigger_event(graph, blast_node_idx, 90, 0.7, 8),
            0
        );
        assert_eq!(
            physfx_graph_render_interleaved(graph, inter_128.as_mut_ptr(), 2, 128),
            0
        );
        assert_eq!(
            physfx_graph_render_planar(
                graph,
                left_128.as_mut_ptr(),
                right_128.as_mut_ptr(),
                128,
            ),
            0
        );

        // Deterministic reset + re-tick.
        assert_eq!(physfx_graph_reset(graph), 0);
        assert_eq!(physfx_graph_process_block(graph, 64), 0);
    });

    unsafe { physfx_graph_destroy(graph) };
}
