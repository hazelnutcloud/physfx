//! Dedicated single-test binary enforcing **zero heap allocations** on EVERY
//! `physfx-physics` (Phase 1 + Phase 2 + Phase 3A + Phase 3B + Firearms = all 13 nodes) `DspNode::process`
//! and `set_param_by_id` hot path under heavy overlapping triggers, 256-mode excitation,
//! full 128-voice bubble pool saturation, 8-cylinder 4x oversampled waveguide piston engine with
//! active modulation & overrun pops, substepped oversampling, and live parameter modulation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_core::prelude::*;
use physfx_physics::blasts::{
    BallisticNWave, BallisticNWaveConfig, BallisticNWaveParams, FirearmBlast, FirearmBlastConfig,
    FirearmBlastParams, FireballTurbulence, FireballTurbulenceConfig, FireballTurbulenceParams,
    FriedlanderBlast, FriedlanderBlastConfig, FriedlanderBlastParams, FriedlanderMode,
};
use physfx_physics::engines::{
    PistonEngine1D, PistonEngine1DConfig, PistonEngine1DParams, RotorBladeBank,
    RotorBladeBankConfig, RotorBladeBankParams, TurbineSpool, TurbineSpoolConfig,
    TurbineSpoolParams,
};
use physfx_physics::fluids_wind_electric::{
    AeolianWhoosh, AeolianWhooshConfig, AeolianWhooshParams, ArcMode, CavityMode, ElectricArc,
    ElectricArcConfig, ElectricArcParams, MinnaertBubbleStream, MinnaertBubbleStreamConfig,
    MinnaertBubbleStreamParams,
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
            wake_mix: 0.5,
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

    // 9. RotorBladeBank (12 blades, transonic HSI + descent BVI slap)
    let mut rotor = RotorBladeBank::new(
        RotorBladeBankConfig {
            blade_count: 12,
            blade_radius_m: 6.5,
        },
        RotorBladeBankParams {
            rpm: 440.0,
            collective_pitch_deg: 14.0,
            airspeed_mps: 65.0,
            descent_rate_mps: 6.0,
            bvi_intensity: 0.9,
        },
    )
    .unwrap();
    rotor.prepare(&prep_ctx("rotor_12")).unwrap();

    // 10. TurbineSpool (supersonic buzz-saw MPTs + surge + BBSAN + afterburner)
    let mut turbine = TurbineSpool::new(
        TurbineSpoolConfig {
            fan_blades: 32,
            fan_radius_m: 1.0,
        },
        TurbineSpoolParams {
            n1_rpm: 4_500.0,
            n2_rpm: 14_000.0,
            exhaust_mach: 1.6,
            observer_angle_deg: 75.0,
            afterburner_mix: 0.75,
            surge_depth: 0.65,
        },
    )
    .unwrap();
    turbine.prepare(&prep_ctx("turbine_supersonic")).unwrap();

    // 11. MinnaertBubbleStream (full 128-voice pool saturation at 2000 Hz bubble rate)
    let mut bubbles = MinnaertBubbleStream::new(
        MinnaertBubbleStreamConfig {
            max_voices: 128,
            fluid_density_kg_m3: 998.0,
            surface_tension: 0.0728,
        },
        MinnaertBubbleStreamParams {
            bubble_rate_hz: 2_000.0,
            radius_min_mm: 1.2,
            radius_max_mm: 12.0,
            radius_exponent: 2.0,
            chirp_rate: 0.35,
            flow_turbulence: 0.6,
            submersion_depth_m: 0.25,
            pressure_scale_pa: 2.0,
        },
    )
    .unwrap();
    bubbles.prepare(&prep_ctx("bubbles_sat_128")).unwrap();

    // 12. PistonEngine1D (8-cylinder 4x oversampled crossplane V8 with active overrun pops)
    let mut engine = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 4,
            cylinders: 8,
            firing_angles_deg: Vec::new(),
            displacement_cc: 5_000.0,
            header_lengths_m: Vec::new(),
            muffler_volumes_l: vec![6.0, 10.0],
            oversample_factor: OversampleFactor::X4,
        },
        PistonEngine1DParams {
            rpm: 4_800.0,
            throttle: 0.85,
            load: 0.70,
            exhaust_temp_k: 950.0,
            muffler_damping: 0.35,
            intake_mix: 0.40,
            mech_mix: 0.25,
            overrun_pops: 1.0,
        },
    )
    .unwrap();
    engine.prepare(&prep_ctx("piston_v8_x4")).unwrap();

    // 13. FirearmBlast (24-voice pool, 12-baffle max stack, bare/brake/suppressor + FRP + O2 purge)
    let mut firearm = FirearmBlast::new(
        FirearmBlastConfig {
            caliber_mm: 5.56,
            baffle_count: 12,
        },
        FirearmBlastParams {
            muzzle_device: 2.0,
            azimuth_deg: 170.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    firearm.prepare(&prep_ctx("firearm_m4a1")).unwrap();

    // Pre-allocated audio buffers and dense event arrays (zero alloc inside guard).
    let mut buf_blast = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_exc = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_modal = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_nwave = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_fireball = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_friction = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_whoosh = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_arc = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_rotor = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_turbine = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_bubbles = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_engine = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut buf_firearm = [0.0f32; DEFAULT_BLOCK_SIZE];

    let firearm_events: [BlockEvent; 6] = [
        BlockEvent {
            sample_offset: 0,
            payload: EventPayload { velocity: 1.0, tag: 0 },
        },
        BlockEvent {
            sample_offset: 10,
            payload: EventPayload { velocity: 0.9, tag: 0 },
        },
        BlockEvent {
            sample_offset: 20,
            payload: EventPayload { velocity: 0.0, tag: 1 },
        },
        BlockEvent {
            sample_offset: 30,
            payload: EventPayload { velocity: 1.0, tag: 0 },
        },
        BlockEvent {
            sample_offset: 40,
            payload: EventPayload { velocity: 0.85, tag: 0 },
        },
        BlockEvent {
            sample_offset: 50,
            payload: EventPayload { velocity: 0.95, tag: 0 },
        },
    ];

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

    let rot_rpm_id = rotor.param_id("rpm").unwrap();
    let rot_pitch_id = rotor.param_id("collective_pitch_deg").unwrap();
    let rot_air_id = rotor.param_id("airspeed_mps").unwrap();
    let rot_desc_id = rotor.param_id("descent_rate_mps").unwrap();
    let rot_bvi_id = rotor.param_id("bvi_intensity").unwrap();

    let turb_n1_id = turbine.param_id("n1_rpm").unwrap();
    let turb_n2_id = turbine.param_id("n2_rpm").unwrap();
    let turb_mach_id = turbine.param_id("exhaust_mach").unwrap();
    let turb_angle_id = turbine.param_id("observer_angle_deg").unwrap();
    let turb_ab_id = turbine.param_id("afterburner_mix").unwrap();
    let turb_surge_id = turbine.param_id("surge_depth").unwrap();

    let bub_rate_id = bubbles.param_id("bubble_rate_hz").unwrap();
    let bub_rmin_id = bubbles.param_id("radius_min_mm").unwrap();
    let bub_rmax_id = bubbles.param_id("radius_max_mm").unwrap();
    let bub_chirp_id = bubbles.param_id("chirp_rate").unwrap();
    let bub_turb_id = bubbles.param_id("flow_turbulence").unwrap();
    let bub_depth_id = bubbles.param_id("submersion_depth_m").unwrap();

    let eng_rpm_id = engine.param_id("rpm").unwrap();
    let eng_thr_id = engine.param_id("throttle").unwrap();
    let eng_load_id = engine.param_id("load").unwrap();
    let eng_temp_id = engine.param_id("exhaust_temp_k").unwrap();
    let eng_muf_id = engine.param_id("muffler_damping").unwrap();
    let eng_in_id = engine.param_id("intake_mix").unwrap();
    let eng_mech_id = engine.param_id("mech_mix").unwrap();
    let eng_pop_id = engine.param_id("overrun_pops").unwrap();

    let fa_barrel_id = firearm.param_id("barrel_length_m").unwrap();
    let fa_press_id = firearm.param_id("muzzle_pressure_mpa").unwrap();
    let fa_dev_id = firearm.param_id("muzzle_device").unwrap();
    let fa_az_id = firearm.param_id("azimuth_deg").unwrap();
    let fa_brk_id = firearm.param_id("brake_port_redirect").unwrap();
    let fa_supp_id = firearm.param_id("suppressor_damping").unwrap();
    let fa_frp_id = firearm.param_id("frp_intensity").unwrap();
    let fa_port_id = firearm.param_id("port_pop_mix").unwrap();
    let fa_bore_id = firearm.param_id("bore_resonance_mix").unwrap();
    let fa_turb_id = firearm.param_id("gas_turbulence").unwrap();
    let fa_var_id = firearm.param_id("shot_variance").unwrap();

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

    assert_zero_allocs("BallisticNWave (supersonic + subsonic) + FireballTurbulence", || {
        for block in 0..64u64 {
            // Exercise both subsonic passby (0.30..=1.0) and supersonic Whitham N-wave (> 1.0)
            let mach = if block < 32 {
                0.35 + (block as f64) * 0.02
            } else {
                1.5 + ((block - 32) as f64) * 0.08
            };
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

    assert_zero_allocs(
        "Phase 3A: RotorBladeBank + TurbineSpool + MinnaertBubbleStream (128-voice saturation)",
        || {
            // Run 256 blocks (~341 ms at 2000 Hz => ~680 bubbles spawned) to guarantee full
            // 128-voice saturation and active voice stealing inside MinnaertBubbleStream!
            for block in 0..256u64 {
                let b_mod = (block % 32) as f64;
                rotor
                    .set_param_by_id(rot_rpm_id, 280.0 + 12.0 * b_mod)
                    .unwrap();
                rotor
                    .set_param_by_id(rot_pitch_id, 4.0 + 0.5 * b_mod)
                    .unwrap();
                rotor
                    .set_param_by_id(rot_air_id, 10.0 + 3.0 * b_mod)
                    .unwrap();
                rotor
                    .set_param_by_id(rot_desc_id, -4.0 + 0.5 * b_mod)
                    .unwrap();
                rotor
                    .set_param_by_id(rot_bvi_id, (block % 11) as f64 * 0.1)
                    .unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_rotor)];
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
                    rotor.process(&mut ctx).unwrap();
                }

                turbine
                    .set_param_by_id(turb_n1_id, 3_000.0 + 90.0 * b_mod)
                    .unwrap();
                turbine
                    .set_param_by_id(turb_n2_id, 10_000.0 + 250.0 * b_mod)
                    .unwrap();
                turbine
                    .set_param_by_id(turb_mach_id, 0.6 + 0.05 * b_mod)
                    .unwrap();
                turbine.set_param_by_id(turb_angle_id, 5.0 * b_mod).unwrap();
                turbine
                    .set_param_by_id(turb_ab_id, (block % 11) as f64 * 0.1)
                    .unwrap();
                turbine
                    .set_param_by_id(turb_surge_id, (block % 11) as f64 * 0.1)
                    .unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_turbine)];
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
                    turbine.process(&mut ctx).unwrap();
                }

                // Keep bubble_rate_hz pinned at max 2000.0 Hz while modulating radius/chirp/depth!
                bubbles.set_param_by_id(bub_rate_id, 2_000.0).unwrap();
                bubbles
                    .set_param_by_id(bub_rmin_id, 1.0 + 0.05 * b_mod)
                    .unwrap();
                bubbles
                    .set_param_by_id(bub_rmax_id, 8.0 + 0.3 * b_mod)
                    .unwrap();
                bubbles
                    .set_param_by_id(bub_chirp_id, 0.1 + 0.04 * b_mod)
                    .unwrap();
                bubbles
                    .set_param_by_id(bub_turb_id, (block % 11) as f64 * 0.1)
                    .unwrap();
                bubbles
                    .set_param_by_id(bub_depth_id, 0.05 + 0.5 * b_mod)
                    .unwrap();
                {
                    let mut out_slices = [AudioSliceMut::Mono(&mut buf_bubbles)];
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
                    bubbles.process(&mut ctx).unwrap();
                }
            }
        },
    );

    // Confirm MinnaertBubbleStream actually saturated its 128-voice pool with 0 allocations!
    assert_eq!(bubbles.voice_capacity(), 128);
    assert_eq!(
        bubbles.active_voice_count(),
        128,
        "expected full 128-voice pool saturation at bubble_rate_hz = 2000.0"
    );

    assert_zero_allocs(
        "Phase 3B: PistonEngine1D (8-cyl 4x oversampled V8 with modulation & overrun pops)",
        || {
            // Run 128 blocks (~170 ms): first 32 blocks on-throttle high-RPM charging fuel film,
            // next 96 blocks off-throttle deceleration triggering live overrun pops + sweeps!
            for block in 0..128u64 {
                let on_throttle = block < 32;
                let rpm = if on_throttle {
                    4_200.0 + 40.0 * (block as f64)
                } else {
                    5_480.0 - 20.0 * ((block - 32) as f64)
                };
                let throttle = if on_throttle { 0.85 } else { 0.02 };
                let load = if on_throttle { 0.75 } else { 0.05 };
                let temp = 820.0 + 2.5 * ((block % 40) as f64);
                let damp = 0.25 + 0.015 * ((block % 30) as f64);
                let intake = 0.20 + 0.02 * ((block % 25) as f64);
                let mech = 0.15 + 0.01 * ((block % 20) as f64);

                engine.set_param_by_id(eng_rpm_id, rpm).unwrap();
                engine.set_param_by_id(eng_thr_id, throttle).unwrap();
                engine.set_param_by_id(eng_load_id, load).unwrap();
                engine.set_param_by_id(eng_temp_id, temp).unwrap();
                engine.set_param_by_id(eng_muf_id, damp).unwrap();
                engine.set_param_by_id(eng_in_id, intake).unwrap();
                engine.set_param_by_id(eng_mech_id, mech).unwrap();
                engine.set_param_by_id(eng_pop_id, 1.0).unwrap();

                let mut out_slices = [AudioSliceMut::Mono(&mut buf_engine)];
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
                engine.process(&mut ctx).unwrap();
            }
        },
    );

    assert_zero_allocs(
        "FirearmBlast (24-voice pool, Bare/Brake/Suppressor, FRP O2 reset, live modulation)",
        || {
            for block in 0..64u64 {
                let dev = (block % 3) as f64;
                let barrel = 0.20 + 0.015 * ((block % 24) as f64);
                let az = -180.0 + 5.5 * (block as f64);
                firearm.set_param_by_id(fa_dev_id, dev).unwrap();
                firearm.set_param_by_id(fa_barrel_id, barrel).unwrap();
                firearm
                    .set_param_by_id(fa_press_id, 45.0 + 1.2 * (block as f64))
                    .unwrap();
                firearm.set_param_by_id(fa_az_id, az).unwrap();
                firearm.set_param_by_id(fa_brk_id, 0.75).unwrap();
                firearm.set_param_by_id(fa_supp_id, 0.82).unwrap();
                firearm.set_param_by_id(fa_frp_id, 0.85).unwrap();
                firearm.set_param_by_id(fa_port_id, 0.65).unwrap();
                firearm.set_param_by_id(fa_bore_id, 0.80).unwrap();
                firearm.set_param_by_id(fa_turb_id, 1.1).unwrap();
                firearm.set_param_by_id(fa_var_id, 0.08).unwrap();

                let mut out_slices = [AudioSliceMut::Mono(&mut buf_firearm)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames,
                    sample_cursor: block * (block_frames as u64),
                    audio_in: &[],
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &firearm_events,
                };
                firearm.process(&mut ctx).unwrap();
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
    assert!(validate_block_finite(&buf_rotor).is_ok());
    assert!(validate_block_finite(&buf_turbine).is_ok());
    assert!(validate_block_finite(&buf_bubbles).is_ok());
    assert!(validate_block_finite(&buf_engine).is_ok());
    assert!(validate_block_finite(&buf_firearm).is_ok());
    assert!(buf_modal.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_fireball.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_whoosh.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_arc.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_rotor.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_turbine.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_bubbles.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_engine.iter().any(|&s| s.abs() > 1.0e-3));
    assert!(buf_firearm.iter().any(|&s| s.abs() > 1.0e-3));
}
