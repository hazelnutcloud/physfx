//! Dedicated single-test binary enforcing **zero heap allocations** on every
//! `physfx-physics` Phase 1 `DspNode::process` and `set_param_by_id` hot path
//! under heavy overlapping triggers, 256-mode excitation, voice-pool saturation,
//! and live parameter modulation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_core::prelude::*;
use physfx_physics::blasts::{
    FriedlanderBlast, FriedlanderBlastConfig, FriedlanderBlastParams, FriedlanderMode,
};
use physfx_physics::solids::{
    ContactExciter, ContactExciterConfig, ContactExciterParams, ExciterMode, MaterialKind,
    ModalBank, ModalBankConfig, ModalBankParams,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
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
        "hot path `{label}` performed {count} heap allocations"
    );
}

fn prep_ctx(node_id: &str) -> PrepareContext {
    PrepareContext {
        sample_rate: SampleRate::HZ_48000,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: 42_019,
        variation_index: 0,
        node_id: String::from(node_id),
    }
}

#[test]
fn all_phase1_physics_nodes_perform_zero_hot_path_allocations() {
    let sr = SampleRate::HZ_48000;
    let block_frames = DEFAULT_BLOCK_SIZE;

    // 1. FriedlanderBlast (Parametric & TntYield)
    let mut blast_param = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::Parametric,
        },
        FriedlanderBlastParams::default(),
    )
    .unwrap();
    blast_param.prepare(&prep_ctx("blast_param")).unwrap();

    let mut blast_tnt = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::TntYield,
        },
        FriedlanderBlastParams::default(),
    )
    .unwrap();
    blast_tnt.prepare(&prep_ctx("blast_tnt")).unwrap();

    // 2. ModalBank (full 256-mode bank + broadband contact residual)
    let mut modal = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Steel,
            mode_count: 256,
            modes: Vec::new(),
        },
        ModalBankParams {
            residual_mix: 0.35,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    modal.prepare(&prep_ctx("modal_256")).unwrap();

    // 3. ContactExciter (Impact & StochasticStream)
    let mut exc_impact = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::Impact,
        },
        ContactExciterParams::default(),
    )
    .unwrap();
    exc_impact.prepare(&prep_ctx("exc_impact")).unwrap();

    let mut exc_stream = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::StochasticStream,
        },
        ContactExciterParams {
            scatter_rate_hz: 12_000.0,
            roughness: 0.85,
            normal_force_n: 40.0,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    exc_stream.prepare(&prep_ctx("exc_stream")).unwrap();

    // Pre-allocated audio buffers and dense event arrays (zero alloc inside guard).
    let mut buf_blast = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_exc = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_modal = [0.0f32; DEFAULT_BLOCK_SIZE];
    let dense_events: [BlockEvent; 12] = core::array::from_fn(|i| BlockEvent {
        sample_offset: (i * 5) % block_frames,
        payload: EventPayload {
            velocity: 0.4 + 0.05 * (i as f64),
            tag: i as u32,
        },
    });

    // Resolve param IDs before entering hot path.
    let blast_az_id = blast_param.param_id("azimuth_deg").unwrap();
    let blast_yield_id = blast_tnt.param_id("yield_kg").unwrap();
    let modal_size_id = modal.param_id("size_scale").unwrap();
    let modal_damp_id = modal.param_id("damping_scale").unwrap();
    let modal_pos_id = modal.param_id("strike_position").unwrap();
    let exc_hard_id = exc_impact.param_id("contact_hardness").unwrap();
    let exc_rate_id = exc_stream.param_id("scatter_rate_hz").unwrap();

    assert_zero_allocs("FriedlanderBlast (Parametric + TntYield)", || {
        for block in 0..64u64 {
            let az = -180.0 + (block as f64) * 5.0;
            blast_param.set_param_by_id(blast_az_id, az).unwrap();
            let mut out_slices = [AudioSliceMut::Mono(&mut buf_blast)];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames,
                sample_cursor: block * (block_frames as u64),
                audio_in: &[],
                audio_out: &mut out_slices,
                control_in: &[],
                control_out: &mut [],
                events: &dense_events,
            };
            blast_param.process(&mut ctx).unwrap();

            let yield_kg = 0.5 + (block as f64) * 0.25;
            blast_tnt.set_param_by_id(blast_yield_id, yield_kg).unwrap();
            let mut out_slices_tnt = [AudioSliceMut::Mono(&mut buf_blast)];
            let mut ctx_tnt = ProcessContext {
                sample_rate: sr,
                block_frames,
                sample_cursor: block * (block_frames as u64),
                audio_in: &[],
                audio_out: &mut out_slices_tnt,
                control_in: &[],
                control_out: &mut [],
                events: &dense_events,
            };
            blast_tnt.process(&mut ctx_tnt).unwrap();
        }
    });

    assert_zero_allocs(
        "ContactExciter (Impact + StochasticStream) -> ModalBank (256 modes)",
        || {
            for block in 0..64u64 {
                let h = 0.1 + 0.85 * ((block % 10) as f64 / 9.0);
                exc_impact.set_param_by_id(exc_hard_id, h).unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_exc)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &[],
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &dense_events,
                    };
                    exc_impact.process(&mut ctx).unwrap();
                }

                // Feed exciter output + live param automation + triggers into 256-mode ModalBank.
                let size = 0.3 + 0.02 * (block as f64);
                let damp = 0.8 + 0.03 * (block as f64);
                let pos = ((block * 7) % 100) as f64 / 100.0;
                modal.set_param_by_id(modal_size_id, size).unwrap();
                modal.set_param_by_id(modal_damp_id, damp).unwrap();
                modal.set_param_by_id(modal_pos_id, pos).unwrap();
                {
                    let in_slices = [AudioSlice::Mono(&buf_exc)];
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_modal)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &in_slices,
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &dense_events[..2],
                    };
                    modal.process(&mut ctx).unwrap();
                }

                // Stochastic PhISM stream under extreme scatter rate modulation.
                let rate = if block % 8 == 0 {
                    0.0
                } else {
                    5_000.0 + (block as f64) * 200.0
                };
                exc_stream.set_param_by_id(exc_rate_id, rate).unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_exc)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &[],
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &dense_events[..1],
                    };
                    exc_stream.process(&mut ctx).unwrap();
                }
            }
        },
    );

    // Verify outputs actually produced real finite physical audio during hot-path runs.
    assert!(validate_block_finite(&buf_blast).is_ok());
    assert!(validate_block_finite(&buf_exc).is_ok());
    assert!(validate_block_finite(&buf_modal).is_ok());
    assert!(buf_modal.iter().any(|&s| s.abs() > 1.0e-3));
}
