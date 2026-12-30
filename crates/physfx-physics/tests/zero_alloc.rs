//! Dedicated single-test binary enforcing **zero heap allocations** on EVERY
//! `physfx-physics` (Phase 1 + Phase 2 = all 8 nodes) `DspNode::process` and
//! `set_param_by_id` hot path under heavy overlapping triggers, 256-mode excitation,
//! voice-pool saturation, substepped oversampling, and live parameter modulation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_core::prelude::*;
use physfx_physics::blasts::{
    BallisticNWave, BallisticNWaveConfig, BallisticNWaveParams, FireballTurbulence,
    FireballTurbulenceConfig, FireballTurbulenceParams, FriedlanderBlast, FriedlanderBlastConfig,
    FriedlanderBlastParams, FriedlanderMode,
};
use physfx_physics::fluids_wind_electric::{
    AeolianWhoosh, AeolianWhooshConfig, AeolianWhooshParams, ArcMode, CavityMode, ElectricArc,
    ElectricArcConfig, ElectricArcParams,
};
use physfx_physics::solids::{
    ContactExciter, ContactExciterConfig, ContactExciterParams, CoupledFrictionModal,
    CoupledFrictionModalConfig, CoupledFrictionModalParams, ExciterMode, MaterialKind, ModalBank,
    ModalBankConfig, ModalBankParams,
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
fn all_physics_nodes_perform_zero_hot_path_allocations() {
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

    // 4. BallisticNWave (short delay so voices emit actively during test blocks)
    let mut nwave = BallisticNWave::new(
        BallisticNWaveConfig::default(),
        BallisticNWaveParams {
            mach_number: 2.7,
            miss_distance_m: 1.0,
            downrange_distance_m: 2.0,
            ambient_temp_c: 20.0,
        },
    )
    .unwrap();
    nwave.prepare(&prep_ctx("nwave")).unwrap();

    // 5. FireballTurbulence (8 bands + saturated 32-voice crackle pool)
    let mut fireball = FireballTurbulence::new(
        FireballTurbulenceConfig { band_count: 8 },
        FireballTurbulenceParams {
            crackle_density: 3_500.0,
            crackle_skewness: 0.85,
            ..FireballTurbulenceParams::default()
        },
    )
    .unwrap();
    fireball.prepare(&prep_ctx("fireball")).unwrap();

    // 6. CoupledFrictionModal (64 modes, X4 oversampled two-way stick-slip)
    let mut friction = CoupledFrictionModal::new(
        CoupledFrictionModalConfig {
            material: MaterialKind::Steel,
            mode_count: 64,
            oversample_factor: OversampleFactor::X4,
        },
        CoupledFrictionModalParams::default(),
    )
    .unwrap();
    friction.prepare(&prep_ctx("friction_64")).unwrap();

    // 7. AeolianWhoosh (Helmholtz cavity + live airspeed/diameter/cavity updates)
    let mut whoosh = AeolianWhoosh::new(
        AeolianWhooshConfig {
            cavity_mode: CavityMode::Helmholtz,
            strouhal_number: 0.21,
        },
        AeolianWhooshParams::default(),
    )
    .unwrap();
    whoosh.prepare(&prep_ctx("whoosh")).unwrap();

    // 8. ElectricArc (AcMains, HighVoltagePulse, and SingleBolt at X4 oversampling)
    let mut arc_ac = ElectricArc::new(
        ElectricArcConfig {
            arc_mode: ArcMode::AcMains,
            oversample_factor: OversampleFactor::X4,
        },
        ElectricArcParams::default(),
    )
    .unwrap();
    arc_ac.prepare(&prep_ctx("arc_ac")).unwrap();

    let mut arc_hv = ElectricArc::new(
        ElectricArcConfig {
            arc_mode: ArcMode::HighVoltagePulse,
            oversample_factor: OversampleFactor::X4,
        },
        ElectricArcParams {
            pulse_rate_hz: 600.0,
            stability: 0.35,
            ..ElectricArcParams::default()
        },
    )
    .unwrap();
    arc_hv.prepare(&prep_ctx("arc_hv")).unwrap();

    let mut arc_bolt = ElectricArc::new(
        ElectricArcConfig {
            arc_mode: ArcMode::SingleBolt,
            oversample_factor: OversampleFactor::X4,
        },
        ElectricArcParams {
            stability: 0.2,
            ..ElectricArcParams::default()
        },
    )
    .unwrap();
    arc_bolt.prepare(&prep_ctx("arc_bolt")).unwrap();

    // Pre-allocated audio buffers and dense event arrays (zero alloc inside guard).
    let mut buf_blast = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_exc = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_modal = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_nwave = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_fireball = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_friction = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_whoosh = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_arc = [0.0f32; DEFAULT_BLOCK_SIZE];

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

    let nwave_mach_id = nwave.param_id("mach_number").unwrap();
    let nwave_miss_id = nwave.param_id("miss_distance_m").unwrap();
    let nwave_temp_id = nwave.param_id("ambient_temp_c").unwrap();

    let fb_temp_id = fireball.param_id("gas_temp_k").unwrap();
    let fb_crackle_id = fireball.param_id("crackle_density").unwrap();
    let fb_skew_id = fireball.param_id("crackle_skewness").unwrap();

    let fr_vel_id = friction.param_id("slide_velocity_mps").unwrap();
    let fr_force_id = friction.param_id("normal_force_n").unwrap();
    let fr_size_id = friction.param_id("size_scale").unwrap();
    let fr_damp_id = friction.param_id("damping_scale").unwrap();

    let wh_speed_id = whoosh.param_id("airspeed_mps").unwrap();
    let wh_diam_id = whoosh.param_id("object_diameter_m").unwrap();
    let wh_turb_id = whoosh.param_id("turbulence").unwrap();
    let wh_cav_id = whoosh.param_id("cavity_freq_hz").unwrap();

    let arc_rate_id = arc_hv.param_id("pulse_rate_hz").unwrap();
    let arc_kv_id = arc_hv.param_id("voltage_kv").unwrap();
    let arc_gap_id = arc_hv.param_id("gap_mm").unwrap();
    let arc_hum_id = arc_ac.param_id("hum_mix").unwrap();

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

    assert_zero_allocs("BallisticNWave + FireballTurbulence", || {
        for block in 0..64u64 {
            let mach = 1.5 + (block as f64) * 0.05;
            let miss = 0.5 + ((block % 10) as f64) * 0.2;
            let temp = -20.0 + (block as f64) * 1.0;
            nwave.set_param_by_id(nwave_mach_id, mach).unwrap();
            nwave.set_param_by_id(nwave_miss_id, miss).unwrap();
            nwave.set_param_by_id(nwave_temp_id, temp).unwrap();
            {
                let mut out_slices = [AudioSliceMut::Mono(&mut buf_nwave)];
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
                nwave.process(&mut ctx).unwrap();
            }

            let gas_k = 1000.0 + (block as f64) * 50.0;
            let density = if block % 16 == 0 { 0.0 } else { 2500.0 };
            let skew = ((block % 11) as f64) * 0.1;
            fireball.set_param_by_id(fb_temp_id, gas_k).unwrap();
            fireball.set_param_by_id(fb_crackle_id, density).unwrap();
            fireball.set_param_by_id(fb_skew_id, skew).unwrap();
            {
                let mut out_slices = [AudioSliceMut::Mono(&mut buf_fireball)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames,
                    sample_cursor: block * (block_frames as u64),
                    audio_in: &[],
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &dense_events[..3],
                };
                fireball.process(&mut ctx).unwrap();
            }
        }
    });

    assert_zero_allocs("CoupledFrictionModal (64 modes, X4 oversampled)", || {
        for block in 0..32u64 {
            let v = 0.2 + 0.05 * ((block % 8) as f64);
            let f_n = 30.0 + 5.0 * (block as f64);
            let sz = 0.8 + 0.02 * (block as f64);
            let damp = 0.9 + 0.05 * (block as f64);
            friction.set_param_by_id(fr_vel_id, v).unwrap();
            friction.set_param_by_id(fr_force_id, f_n).unwrap();
            friction.set_param_by_id(fr_size_id, sz).unwrap();
            friction.set_param_by_id(fr_damp_id, damp).unwrap();
            let mut out_slices = [AudioSliceMut::Mono(&mut buf_friction)];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames,
                sample_cursor: block * (block_frames as u64),
                audio_in: &[],
                audio_out: &mut out_slices,
                control_in: &[],
                control_out: &mut [],
                events: &[],
            };
            friction.process(&mut ctx).unwrap();
        }
    });

    assert_zero_allocs(
        "AeolianWhoosh + ElectricArc (all 3 modes, X4 oversampled)",
        || {
            for block in 0..64u64 {
                let speed = 5.0 + 2.5 * (block as f64);
                let diam = 0.01 + 0.002 * ((block % 12) as f64);
                let turb = ((block % 10) as f64) * 0.1;
                let cav = 400.0 + 40.0 * (block as f64);
                whoosh.set_param_by_id(wh_speed_id, speed).unwrap();
                whoosh.set_param_by_id(wh_diam_id, diam).unwrap();
                whoosh.set_param_by_id(wh_turb_id, turb).unwrap();
                whoosh.set_param_by_id(wh_cav_id, cav).unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_whoosh)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &[],
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &[],
                    };
                    whoosh.process(&mut ctx).unwrap();
                }

                arc_ac
                    .set_param_by_id(arc_hum_id, ((block % 10) as f64) * 0.1)
                    .unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_arc)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &[],
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &dense_events[..2],
                    };
                    arc_ac.process(&mut ctx).unwrap();
                }

                arc_hv
                    .set_param_by_id(arc_rate_id, 100.0 + 20.0 * (block as f64))
                    .unwrap();
                arc_hv
                    .set_param_by_id(arc_kv_id, 20.0 + 10.0 * (block as f64))
                    .unwrap();
                arc_hv
                    .set_param_by_id(arc_gap_id, 5.0 + 2.0 * (block as f64))
                    .unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_arc)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &[],
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &dense_events[..2],
                    };
                    arc_hv.process(&mut ctx).unwrap();
                }

                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_arc)];
                    let mut ctx = ProcessContext {
                        sample_rate: sr,
                        block_frames,
                        sample_cursor: block * (block_frames as u64),
                        audio_in: &[],
                        audio_out: &mut out_slices,
                        control_in: &[],
                        control_out: &mut [],
                        events: &dense_events[..4],
                    };
                    arc_bolt.process(&mut ctx).unwrap();
                }
            }
        },
    );

    // Verify outputs actually produced real finite physical audio during hot-path runs.
    assert!(validate_block_finite(&buf_blast).is_ok());
    assert!(validate_block_finite(&buf_exc).is_ok());
    assert!(validate_block_finite(&buf_modal).is_ok());
    assert!(validate_block_finite(&buf_nwave).is_ok());
    assert!(validate_block_finite(&buf_fireball).is_ok());
    assert!(validate_block_finite(&buf_friction).is_ok());
    assert!(validate_block_finite(&buf_whoosh).is_ok());
    assert!(validate_block_finite(&buf_arc).is_ok());
    assert!(buf_modal.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_fireball.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_whoosh.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_arc.iter().any(|&s| s.abs() > 1.0e-3));
}
