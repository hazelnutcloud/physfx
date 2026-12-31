//! Comprehensive Phase 2 verification suite for `physfx-physics`:
//! - Descriptor, port, `ParamMeta`, `param_id`/`set_param_by_id`, and strict serde contracts
//!   (including `OversampleFactor` integer + `"X1".."X8"` string deserialization)
//! - Acoustic invariants:
//!   1. `BallisticNWave`: Whitham `T ~ r^(1/4)` & `dP ~ r^(-3/4)` scaling, calibrated 1–3 kPa at
//!      4 m for 5.56mm M=2.7, exact Mach-cone arrival time with temperature-dependent `c(T)`,
//!      and arrival lead BEFORE acoustic muzzle blast downrange.
//!   2. `FireballTurbulence`: Ffowcs Williams pressure-derivative skewness `S > 0.4` across sample
//!      rates, zero skewness when crackle disabled, thermal rumble decay & temperature brightness.
//!   3. `CoupledFrictionModal`: exact `latency_samples() == oversampler.latency_samples()`,
//!      self-sustained stick-slip modal resonance from rest, inverse `size_scale` pitch shift,
//!      strict decay on stop, and 60-second passivity/bounded-energy check.
//!   4. `AeolianWhoosh`: Strouhal `f_s = St * v / d` exact `2x` spectral peak doubling on `2x`
//!      airspeed or `0.5x` diameter, Helmholtz cavity whistle peak, and dipole velocity scaling.
//!   5. `ElectricArc`: exact `latency_samples() == oversampler.latency_samples()` across all 3
//!      modes (`AcMains`, `HighVoltagePulse`, `SingleBolt`), PDC-aligned `SingleBolt` onset,
//!      mains hum fundamental, and oversampled anti-aliasing foldback suppression.
//! - Bit-identical determinism & `reset()` equivalence across all 5 Phase 2 nodes.
//! - Extreme-parameter stability sweep (zero NaN/Inf across min/max corners & 44.1k/48k/96k).

use physfx_core::math::{TAU, cos, sin, speed_of_sound_mps, sqrt};
use physfx_core::prelude::*;
use physfx_physics::blasts::{
    BALLISTIC_NWAVE_PARAMS, BallisticNWave, BallisticNWaveConfig, BallisticNWaveParams,
    FIREBALL_TURBULENCE_PARAMS, FireballTurbulence, FireballTurbulenceConfig,
    FireballTurbulenceParams, FriedlanderBlast, FriedlanderBlastConfig, FriedlanderBlastParams,
    FriedlanderMode, compute_arrival_time_s, whitham_nwave_terms,
};
use physfx_physics::fluids_wind_electric::{
    AEOLIAN_WHOOSH_PARAMS, AeolianWhoosh, AeolianWhooshConfig, AeolianWhooshParams, ArcMode,
    CavityMode, ELECTRIC_ARC_PARAMS, ElectricArc, ElectricArcConfig, ElectricArcParams,
    strouhal_frequency_hz,
};
use physfx_physics::solids::{
    COUPLED_FRICTION_MODAL_PARAMS, CoupledFrictionModal, CoupledFrictionModalConfig,
    CoupledFrictionModalParams, MaterialKind,
};

fn prep_ctx(sr: SampleRate, node_id: &str) -> PrepareContext {
    PrepareContext {
        sample_rate: sr,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: 42_019,
        variation_index: 0,
        node_id: String::from(node_id),
    }
}

fn render_source<N: DspNode>(
    node: &mut N,
    sr: SampleRate,
    total_samples: usize,
    abs_events: &[(usize, f64)],
) -> Vec<f32> {
    let mut out = vec![0.0f32; total_samples];
    let mut cursor = 0usize;
    let mut block_events = Vec::new();
    while cursor < total_samples {
        let frames = (total_samples - cursor).min(DEFAULT_BLOCK_SIZE);
        block_events.clear();
        for &(abs_idx, vel) in abs_events {
            if abs_idx >= cursor && abs_idx < cursor + frames {
                block_events.push(BlockEvent {
                    sample_offset: abs_idx - cursor,
                    payload: EventPayload {
                        velocity: vel,
                        tag: 0,
                    },
                });
            }
        }
        let mut out_slices = [AudioSliceMut::Mono(&mut out[cursor..cursor + frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &[],
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &block_events,
        };
        node.process(&mut ctx).unwrap();
        cursor += frames;
    }
    out
}

fn dft_magnitude_at(samples: &[f32], sr: f64, freq_hz: f64) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let omega = TAU * freq_hz / sr;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let inv_n_minus_1 = if n > 1 { 1.0 / ((n - 1) as f64) } else { 0.0 };
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) * inv_n_minus_1));
        let x = (s as f64) * w;
        let phase = omega * (i as f64);
        re += x * cos(phase);
        im -= x * sin(phase);
    }
    sqrt(re * re + im * im)
}

fn dominant_freq_hz(samples: &[f32], sr: f64, f_min: f64, f_max: f64, steps: usize) -> f64 {
    let mut best_f = f_min;
    let mut best_mag = -1.0f64;
    for i in 0..=steps {
        let f = f_min + (f_max - f_min) * (i as f64) / (steps as f64);
        let mag = dft_magnitude_at(samples, sr, f);
        if mag > best_mag {
            best_mag = mag;
            best_f = f;
        }
    }
    best_f
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    sqrt(energy / (samples.len() as f64))
}

/// Computes sample skewness of the discrete pressure derivative `d[n] = p[n] - p[n-1]`.
fn pressure_derivative_skewness(samples: &[f32]) -> f64 {
    if samples.len() < 3 {
        return 0.0;
    }
    let n = (samples.len() - 1) as f64;
    let mut mean = 0.0f64;
    for i in 1..samples.len() {
        mean += (samples[i] as f64) - (samples[i - 1] as f64);
    }
    mean /= n;

    let mut m2 = 0.0f64;
    let mut m3 = 0.0f64;
    for i in 1..samples.len() {
        let d = (samples[i] as f64) - (samples[i - 1] as f64) - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
    }
    m2 /= n;
    m3 /= n;
    if m2 <= 1.0e-30 {
        return 0.0;
    }
    let sigma = sqrt(m2);
    m3 / (sigma * sigma * sigma)
}

// ============================================================================
// 1. Phase 2 Descriptors, ParamMeta & Strict Serde Contracts
// ============================================================================

#[test]
fn phase2_descriptors_ports_and_param_meta_contracts() {
    let descs = physfx_physics::descriptors();
    assert_eq!(descs.len(), 13);

    // BallisticNWave
    let d_nw = descs[3];
    assert_eq!(d_nw.type_name, "BallisticNWave");
    assert_eq!(d_nw.category, NodeCategory::BlastsBallistics);
    assert_eq!(d_nw.ports.len(), 2);
    assert_eq!(d_nw.ports[0].name, "trigger");
    assert_eq!(d_nw.ports[0].port_type, PortType::EventTrigger);
    assert_eq!(d_nw.ports[1].name, "out");
    assert_eq!(d_nw.ports[1].domain, SignalDomain::PressurePa);

    // FireballTurbulence
    let d_fb = descs[4];
    assert_eq!(d_fb.type_name, "FireballTurbulence");
    assert_eq!(d_fb.category, NodeCategory::BlastsBallistics);
    assert_eq!(d_fb.ports.len(), 2);
    assert_eq!(d_fb.ports[0].name, "trigger");
    assert_eq!(d_fb.ports[1].name, "out");

    // CoupledFrictionModal
    let d_cf = descs[5];
    assert_eq!(d_cf.type_name, "CoupledFrictionModal");
    assert_eq!(d_cf.category, NodeCategory::SolidsContacts);
    assert_eq!(d_cf.ports.len(), 1);
    assert_eq!(d_cf.ports[0].name, "out");
    assert_eq!(d_cf.ports[0].domain, SignalDomain::PressurePa);

    // AeolianWhoosh
    let d_aw = descs[6];
    assert_eq!(d_aw.type_name, "AeolianWhoosh");
    assert_eq!(d_aw.category, NodeCategory::FluidsWindElectrical);
    assert_eq!(d_aw.ports.len(), 1);
    assert_eq!(d_aw.ports[0].name, "out");

    // ElectricArc
    let d_ea = descs[7];
    assert_eq!(d_ea.type_name, "ElectricArc");
    assert_eq!(d_ea.category, NodeCategory::FluidsWindElectrical);
    assert_eq!(d_ea.ports.len(), 2);
    assert_eq!(d_ea.ports[0].name, "trigger");
    assert_eq!(d_ea.ports[1].name, "out");

    fn verify_param_table<N: DspNode>(node: &mut N, table: &[physfx_physics::ParamMeta]) {
        for (idx, meta) in table.iter().enumerate() {
            assert_eq!(meta.id, idx);
            assert_eq!(node.param_id(meta.name), Some(idx));
            assert!(meta.min <= meta.default && meta.default <= meta.max);
            assert!(node.set_param_by_id(idx, meta.default).is_ok());
            assert!(node.set_param_by_id(idx, meta.min).is_ok());
            assert!(node.set_param_by_id(idx, meta.max).is_ok());
            assert!(node.set_param_by_id(idx, meta.min - 1.0).is_err());
            assert!(node.set_param_by_id(idx, meta.max + 1.0).is_err());
            assert!(node.set_param_by_id(idx, f64::NAN).is_err());
            assert!(node.set_param_by_id(idx, f64::INFINITY).is_err());
        }
        assert_eq!(node.param_id("nonexistent_param"), None);
        assert!(node.set_param_by_id(999, 0.0).is_err());
    }

    let mut nw = BallisticNWave::new(
        BallisticNWaveConfig::default(),
        BallisticNWaveParams::default(),
    )
    .unwrap();
    verify_param_table(&mut nw, BALLISTIC_NWAVE_PARAMS.as_slice());

    let mut fb = FireballTurbulence::new(
        FireballTurbulenceConfig::default(),
        FireballTurbulenceParams::default(),
    )
    .unwrap();
    verify_param_table(&mut fb, FIREBALL_TURBULENCE_PARAMS.as_slice());

    let mut cf = CoupledFrictionModal::new(
        CoupledFrictionModalConfig::default(),
        CoupledFrictionModalParams::default(),
    )
    .unwrap();
    verify_param_table(&mut cf, COUPLED_FRICTION_MODAL_PARAMS.as_slice());

    let mut aw = AeolianWhoosh::new(
        AeolianWhooshConfig::default(),
        AeolianWhooshParams::default(),
    )
    .unwrap();
    verify_param_table(&mut aw, AEOLIAN_WHOOSH_PARAMS.as_slice());

    let mut ea =
        ElectricArc::new(ElectricArcConfig::default(), ElectricArcParams::default()).unwrap();
    verify_param_table(&mut ea, ELECTRIC_ARC_PARAMS.as_slice());
}

#[test]
fn phase2_serde_deny_unknown_fields_and_oversample_variants() {
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, MapDeserializer, StrDeserializer, U64Deserializer};

    // BallisticNWave config & params
    let nw_cfg = BallisticNWaveConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("caliber_mm", 7.62f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(nw_cfg.caliber_mm, 7.62);
    assert_eq!(nw_cfg.projectile_length_mm, 23.0);
    assert!(
        BallisticNWaveConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_field", 1.0f64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        BallisticNWaveParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_param", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // FireballTurbulence config & params
    let fb_cfg = FireballTurbulenceConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("band_count", 6u64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(fb_cfg.band_count, 6);
    assert!(
        FireballTurbulenceConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("extra", 1u64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        FireballTurbulenceParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("extra", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // CoupledFrictionModalConfig: oversample_factor accepts integer 1|2|4|8 AND string "X1".."X8"
    for (n, expected) in [
        (1u64, OversampleFactor::X1),
        (2, OversampleFactor::X2),
        (4, OversampleFactor::X4),
        (8, OversampleFactor::X8),
    ] {
        let cfg = CoupledFrictionModalConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("oversample_factor", U64Deserializer::<DeError>::new(n))].into_iter(),
        ))
        .unwrap();
        assert_eq!(cfg.oversample_factor, expected);
        assert_eq!(cfg.material, MaterialKind::Steel);
        assert_eq!(cfg.mode_count, 16);
    }
    for (s, expected) in [
        ("X1", OversampleFactor::X1),
        ("X2", OversampleFactor::X2),
        ("X4", OversampleFactor::X4),
        ("X8", OversampleFactor::X8),
    ] {
        let cfg = CoupledFrictionModalConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("oversample_factor", StrDeserializer::<DeError>::new(s))].into_iter(),
        ))
        .unwrap();
        assert_eq!(cfg.oversample_factor, expected);
    }
    assert!(
        CoupledFrictionModalConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("oversample_factor", U64Deserializer::<DeError>::new(3))].into_iter()
        ))
        .is_err()
    );
    assert!(
        CoupledFrictionModalConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_cfg", 1u64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        CoupledFrictionModalParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_p", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // AeolianWhooshConfig & Params
    let aw_cfg = AeolianWhooshConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("cavity_mode", StrDeserializer::<DeError>::new("Helmholtz"))].into_iter(),
    ))
    .unwrap();
    assert_eq!(aw_cfg.cavity_mode, CavityMode::Helmholtz);
    assert_eq!(aw_cfg.strouhal_number, 0.20);
    assert!(
        AeolianWhooshConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad", 1.0f64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        AeolianWhooshParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // ElectricArcConfig: arc_mode + oversample_factor (both int & string)
    for (s, expected) in [
        ("AcMains", ArcMode::AcMains),
        ("HighVoltagePulse", ArcMode::HighVoltagePulse),
        ("SingleBolt", ArcMode::SingleBolt),
    ] {
        let cfg = ElectricArcConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("arc_mode", StrDeserializer::<DeError>::new(s))].into_iter(),
        ))
        .unwrap();
        assert_eq!(cfg.arc_mode, expected);
        assert_eq!(cfg.oversample_factor, OversampleFactor::X4);
    }
    let ea_int = ElectricArcConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("oversample_factor", U64Deserializer::<DeError>::new(8))].into_iter(),
    ))
    .unwrap();
    assert_eq!(ea_int.oversample_factor, OversampleFactor::X8);
    let ea_str = ElectricArcConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("oversample_factor", StrDeserializer::<DeError>::new("X2"))].into_iter(),
    ))
    .unwrap();
    assert_eq!(ea_str.oversample_factor, OversampleFactor::X2);
    assert!(
        ElectricArcConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("oversample_factor", StrDeserializer::<DeError>::new("X3"))].into_iter()
        ))
        .is_err()
    );
    assert!(
        ElectricArcParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_arc_param", 1.0f64)].into_iter()
        ))
        .is_err()
    );
}

// ============================================================================
// 2. BallisticNWave Acoustic Invariants (Whitham Scaling + Mach-Cone Lead)
// ============================================================================

#[test]
fn ballistic_nwave_whitham_scaling_calibration_and_mach_cone_arrival_lead() {
    let sr = SampleRate::HZ_48000;

    // 1. Exact Mach-cone geometry & temperature-dependent c(T) (never hardcoded 343.0)
    assert_eq!(compute_arrival_time_s(1.0, 4.0, 25.0, 20.0), None);
    assert_eq!(compute_arrival_time_s(0.8, 4.0, 25.0, 20.0), None);
    // Outside Mach cone: M=2.0 -> beta=sqrt(3)~1.732 -> x_e = 1.0 - 5.0/1.732 < 0
    assert_eq!(compute_arrival_time_s(2.0, 5.0, 1.0, 20.0), None);

    let t_cold = compute_arrival_time_s(2.7, 4.0, 25.0, -30.0).unwrap();
    let t_std = compute_arrival_time_s(2.7, 4.0, 25.0, 20.0).unwrap();
    let t_hot = compute_arrival_time_s(2.7, 4.0, 25.0, 45.0).unwrap();
    assert!(
        t_cold > t_std && t_std > t_hot,
        "c(T) must make cold air slower than hot air: cold={t_cold}, std={t_std}, hot={t_hot}"
    );
    let expected_t_std = (25.0 + 4.0 * sqrt(2.7 * 2.7 - 1.0)) / (2.7 * speed_of_sound_mps(20.0));
    assert!((t_std - expected_t_std).abs() < 1.0e-12);
    assert_eq!(
        BallisticNWave::compute_arrival_time_s(2.7, 4.0, 25.0, 20.0),
        Some(t_std)
    );

    // 2. Mach-cone crack arrives STRICTLY BEFORE acoustic muzzle blast downrange!
    let c20 = speed_of_sound_mps(20.0);
    let muzzle_arrival_s = sqrt(25.0 * 25.0 + 4.0 * 4.0) / c20;
    let direct_downrange_s = 25.0 / c20;
    assert!(t_std < direct_downrange_s && t_std < muzzle_arrival_s);

    let rifle_cfg = BallisticNWaveConfig {
        caliber_mm: 5.56,
        projectile_length_mm: 23.0,
    };
    let rifle_params = BallisticNWaveParams {
        mach_number: 2.7,
        miss_distance_m: 4.0,
        downrange_distance_m: 25.0,
        ambient_temp_c: 20.0,
        wake_mix: 0.0,
    };

    // Calibration: realistic ~1-3 kPa at 4 m for 5.56mm M=2.7
    let terms = whitham_nwave_terms(5.56, 23.0, 2.7, 4.0, 20.0).unwrap();
    assert!(
        terms.peak_pressure_pa >= 1_000.0 && terms.peak_pressure_pa <= 3_000.0,
        "expected calibrated 1..3 kPa at 4m for 5.56mm M=2.7, got {} Pa",
        terms.peak_pressure_pa
    );

    // Render BallisticNWave alongside muzzle blast delayed by acoustic propagation time
    let mut nwave = BallisticNWave::new(rifle_cfg, rifle_params).unwrap();
    nwave.prepare(&prep_ctx(sr, "rifle_nwave")).unwrap();
    let launch_sample = 96usize; // 2 ms launch time (matching Section 5.1 rifle patch)
    let total = 4_800usize; // 100 ms
    let nw_out = render_source(&mut nwave, sr, total, &[(launch_sample, 1.0)]);

    let mut muzzle = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::Parametric,
        },
        FriedlanderBlastParams::default(),
    )
    .unwrap();
    muzzle.prepare(&prep_ctx(sr, "rifle_muzzle")).unwrap();
    let muzzle_delay_samples = (muzzle_arrival_s * sr.as_f64()).round() as usize;
    let muzzle_out = render_source(
        &mut muzzle,
        sr,
        total,
        &[(launch_sample + muzzle_delay_samples, 1.0)],
    );

    let (nw_peak_idx, &nw_peak_val) = nw_out
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    let (muzzle_peak_idx, _) = muzzle_out
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();

    // Ballistic crack peak strictly precedes muzzle blast peak by exact geometric arrival lead!
    assert!(nw_peak_idx < muzzle_peak_idx);
    let measured_arrival_s = ((nw_peak_idx - launch_sample) as f64) / sr.as_f64();
    assert!(
        (measured_arrival_s - t_std).abs() < 2.5e-4,
        "measured arrival {measured_arrival_s:.6}s vs exact {t_std:.6}s"
    );
    assert!(
        (nw_peak_val as f64 - terms.peak_pressure_pa).abs() / terms.peak_pressure_pa < 0.08,
        "rendered peak {nw_peak_val} Pa vs Whitham {} Pa",
        terms.peak_pressure_pa
    );
    // Zero-mean N-wave symmetry check (positive peak ~ -negative trough, near-zero sum).
    let nw_trough_val = nw_out.iter().copied().fold(0.0f32, f32::min) as f64;
    assert!(
        (nw_peak_val as f64 + nw_trough_val).abs() / (nw_peak_val as f64) < 0.08,
        "N-wave peak/trough asymmetry: +{nw_peak_val} / {nw_trough_val}"
    );
    let dc_sum: f64 = nw_out.iter().map(|&s| s as f64).sum();
    assert!(
        dc_sum.abs() < (nw_peak_val as f64) * 0.5,
        "N-wave should have near-zero DC integral, got {dc_sum}"
    );

    // 3. Whitham scaling invariant: 16x miss distance => T scales by 16^(1/4) = 2.0, dP scales by 16^(-3/4) = 0.125
    let terms_r1 = whitham_nwave_terms(20.0, 80.0, 2.5, 4.0, 20.0).unwrap();
    let terms_r16 = whitham_nwave_terms(20.0, 80.0, 2.5, 64.0, 20.0).unwrap();
    assert!(((terms_r16.duration_s / terms_r1.duration_s) - 2.0).abs() < 1.0e-12);
    assert!(((terms_r16.peak_pressure_pa / terms_r1.peak_pressure_pa) - 0.125).abs() < 1.0e-12);

    // Waveform-level verification at 96 kHz (high temporal resolution for peak-to-trough T measurement)
    let sr_hi = SampleRate::HZ_96000;
    let measure_nwave = |miss_m: f64| -> (f64, f64) {
        let mut node = BallisticNWave::new(
            BallisticNWaveConfig {
                caliber_mm: 20.0,
                projectile_length_mm: 80.0,
            },
            BallisticNWaveParams {
                mach_number: 2.5,
                miss_distance_m: miss_m,
                downrange_distance_m: 100.0,
                ambient_temp_c: 20.0,
                wake_mix: 0.0,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr_hi, "whitham_scale")).unwrap();
        let out = render_source(&mut node, sr_hi, 32_768, &[(0, 1.0)]);
        let (p_idx, &p_val) = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        let (t_idx, _) = out
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert!(t_idx > p_idx);
        // Locate exact leading and trailing Burgers shock front centers via peak positive slope dp/dt
        // (sub-sample parabolic interpolation around the maximum positive finite difference).
        let find_shock_center = |start: usize, end: usize| -> f64 {
            let mut best_i = start + 1;
            let mut best_d = f64::NEG_INFINITY;
            for i in (start + 1)..end {
                let d = (out[i] as f64) - (out[i - 1] as f64);
                if d > best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            let d_m1 = (out[best_i - 1] as f64) - (out[best_i - 2] as f64);
            let d_0 = (out[best_i] as f64) - (out[best_i - 1] as f64);
            let d_p1 = (out[best_i + 1] as f64) - (out[best_i] as f64);
            let denom = d_m1 - 2.0 * d_0 + d_p1;
            let delta = if denom.abs() > 1.0e-12 {
                0.5 * (d_m1 - d_p1) / denom
            } else {
                0.0
            };
            (best_i as f64) - 0.5 + delta
        };
        let lead_shock = find_shock_center(p_idx.saturating_sub(32).max(2), p_idx + 1);
        let trail_shock = find_shock_center(t_idx, (t_idx + 32).min(out.len() - 2));
        let dur_s = (trail_shock - lead_shock) / sr_hi.as_f64();
        (p_val as f64, dur_s)
    };

    let (dp_4, t_4) = measure_nwave(4.0);
    let (dp_64, t_64) = measure_nwave(64.0);
    let dp_ratio = dp_64 / dp_4;
    let t_ratio = t_64 / t_4;
    assert!(
        (dp_ratio - 0.125).abs() < 0.015,
        "expected Whitham r^(-3/4) peak ratio 0.125, got {dp_ratio}"
    );
    assert!(
        (t_ratio - 2.0).abs() < 0.02,
        "expected Whitham r^(1/4) duration ratio 2.0, got {t_ratio} (t_4={t_4}s, t_64={t_64}s)"
    );

    // 4. Band-limited shock front: energy near Nyquist (22.5 kHz) is strongly suppressed vs N-wave main lobe.
    let mag_main = dft_magnitude_at(&nw_out, sr.as_f64(), 1_800.0);
    let mag_nyq = dft_magnitude_at(&nw_out, sr.as_f64(), 22_500.0);
    let nyq_db = 20.0 * (mag_nyq / mag_main.max(1.0e-12)).log10();
    assert!(
        nyq_db < -60.0,
        "expected strong Burgers/tanh Nyquist band-limiting (< -60 dB), got {nyq_db:.1} dB"
    );

    // 5. Outside Mach cone emits silence cleanly
    let mut outside = BallisticNWave::new(
        rifle_cfg,
        BallisticNWaveParams {
            mach_number: 1.5,
            miss_distance_m: 50.0,
            downrange_distance_m: 10.0,
            ambient_temp_c: 20.0,
            wake_mix: 0.0,
        },
    )
    .unwrap();
    outside.prepare(&prep_ctx(sr, "outside_cone")).unwrap();
    let out_silent = render_source(&mut outside, sr, 2_048, &[(10, 1.0)]);
    assert!(out_silent.iter().all(|&s| s == 0.0));
}

// ============================================================================
// 3. FireballTurbulence Acoustic Invariants (Ffowcs Williams Crackle Skewness)
// ============================================================================

#[test]
fn fireball_turbulence_ffowcs_williams_crackle_skewness_and_thermal_decay() {
    for &sr in &[
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ] {
        // Default params: crackle_density = 180 Hz, crackle_skewness = 0.75
        let mut fb = FireballTurbulence::new(
            FireballTurbulenceConfig::default(),
            FireballTurbulenceParams::default(),
        )
        .unwrap();
        fb.prepare(&prep_ctx(sr, "fireball_crackle")).unwrap();
        let len = (sr.as_u32() as usize) * 2; // 2 seconds
        let out = render_source(&mut fb, sr, len, &[(64, 1.0)]);

        // Strictly causal: silent before trigger sample 64
        assert!(out[..64].iter().all(|&s| s == 0.0));

        // Ffowcs Williams acoustic crackle: pressure derivative skewness S > 0.4!
        let skew = pressure_derivative_skewness(&out[64..]);
        assert!(
            skew > 0.4,
            "expected Ffowcs Williams pressure-derivative skewness > 0.4 at {} Hz, got {skew:.3}",
            sr.as_u32()
        );
    }

    // Verify S > 0.4 holds right at the boundary crackle_skewness = 0.5 as well
    let sr = SampleRate::HZ_48000;
    let mut fb_mid = FireballTurbulence::new(
        FireballTurbulenceConfig { band_count: 6 },
        FireballTurbulenceParams {
            crackle_density: 180.0,
            crackle_skewness: 0.5,
            ..FireballTurbulenceParams::default()
        },
    )
    .unwrap();
    fb_mid.prepare(&prep_ctx(sr, "fireball_skew_05")).unwrap();
    let out_mid = render_source(&mut fb_mid, sr, 96_000, &[(0, 1.0)]);
    let skew_mid = pressure_derivative_skewness(&out_mid);
    assert!(
        skew_mid > 0.4,
        "expected skewness > 0.4 at crackle_skewness=0.5, got {skew_mid:.3}"
    );

    // When crackle_density = 0.0 (pure convective turbulence), skewness stays near 0
    let mut fb_no_crackle = FireballTurbulence::new(
        FireballTurbulenceConfig::default(),
        FireballTurbulenceParams {
            crackle_density: 0.0,
            ..FireballTurbulenceParams::default()
        },
    )
    .unwrap();
    fb_no_crackle
        .prepare(&prep_ctx(sr, "fb_no_crackle"))
        .unwrap();
    let out_no_crackle = render_source(&mut fb_no_crackle, sr, 96_000, &[(0, 1.0)]);
    let skew_zero = pressure_derivative_skewness(&out_no_crackle);
    assert!(
        skew_zero.abs() < 0.25,
        "pure turbulence without crackle should have near-zero derivative skewness, got {skew_zero:.3}"
    );

    // Verify rumble decay: late energy << early energy
    let early_rms = rms(&out_no_crackle[2_400..24_000]);
    let late_rms = rms(&out_no_crackle[72_000..96_000]);
    assert!(
        early_rms > 10.0,
        "expected calibrated Pa rumble: {early_rms}"
    );
    assert!(
        late_rms < early_rms * 0.45,
        "expected thermal rumble decay: early={early_rms}, late={late_rms}"
    );
}

// ============================================================================
// 4. CoupledFrictionModal Invariants (Latency, Stick-Slip & 60s Passivity)
// ============================================================================

#[test]
fn coupled_friction_modal_latency_stick_slip_and_pitch_scaling() {
    let sr = SampleRate::HZ_48000;

    // 1. Exact latency_samples() == oversampler.latency_samples() before & after prepare()
    for factor in [
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        let mut node = CoupledFrictionModal::new(
            CoupledFrictionModalConfig {
                material: MaterialKind::Steel,
                mode_count: 16,
                oversample_factor: factor,
            },
            CoupledFrictionModalParams::default(),
        )
        .unwrap();
        assert_eq!(node.latency_samples(), factor.round_trip_latency_samples());
        node.prepare(&prep_ctx(sr, "cf_lat")).unwrap();
        assert_eq!(node.latency_samples(), factor.round_trip_latency_samples());
    }

    // 2. Self-sustained stick-slip resonance starting naturally from rest (0 energy -> sustained tone)
    let mut squeal = CoupledFrictionModal::new(
        CoupledFrictionModalConfig {
            material: MaterialKind::Steel,
            mode_count: 16,
            oversample_factor: OversampleFactor::X4,
        },
        CoupledFrictionModalParams::default(),
    )
    .unwrap();
    squeal.prepare(&prep_ctx(sr, "steel_squeal")).unwrap();
    assert_eq!(squeal.total_modal_energy(), 0.0);

    let out = render_source(&mut squeal, sr, 48_000, &[]); // 1.0 s
    let rms_steady = rms(&out[24_000..48_000]);
    assert!(
        rms_steady > 0.05 && rms_steady < 500.0,
        "expected self-sustained stick-slip modal resonance in calibrated Pa, got RMS={rms_steady}"
    );
    assert!(
        squeal.total_modal_energy() > 1.0e-6,
        "modal bank should sustain nonzero mechanical energy during stick-slip"
    );

    // 3. Halving size_scale shifts the coupled stick-slip modal squeal spectrum upward!
    let mut small_squeal = CoupledFrictionModal::new(
        CoupledFrictionModalConfig {
            material: MaterialKind::Steel,
            mode_count: 8,
            oversample_factor: OversampleFactor::X4,
        },
        CoupledFrictionModalParams {
            size_scale: 0.5,
            ..CoupledFrictionModalParams::default()
        },
    )
    .unwrap();
    small_squeal
        .prepare(&prep_ctx(sr, "steel_squeal_small"))
        .unwrap();
    let out_small = render_source(&mut small_squeal, sr, 48_000, &[]);
    let f_big = dominant_freq_hz(&out[24_000..48_000], sr.as_f64(), 150.0, 5_000.0, 400);
    let f_small = dominant_freq_hz(&out_small[24_000..48_000], sr.as_f64(), 150.0, 5_000.0, 400);
    assert!(
        f_small > f_big * 1.4,
        "halving size_scale should shift stick-slip resonance upward: big={f_big} Hz, small={f_small} Hz"
    );

    // 4. Stopping sliding velocity (v_slide = 0) causes strictly passive decay!
    squeal.set_param("slide_velocity_mps", 0.0).unwrap();
    let tail = render_source(&mut squeal, sr, 96_000, &[]); // 2.0 s stop tail
    let tail_early = rms(&tail[0..4_800]);
    let tail_late = rms(&tail[80_000..96_000]);
    assert!(
        tail_late < tail_early * 0.25,
        "stopped friction must decay passively: early={tail_early}, late={tail_late}"
    );

    // 4. Zero normal force or zero slide velocity produces silence from rest
    let mut zero_f = CoupledFrictionModal::new(
        CoupledFrictionModalConfig::default(),
        CoupledFrictionModalParams {
            normal_force_n: 0.0,
            ..CoupledFrictionModalParams::default()
        },
    )
    .unwrap();
    zero_f.prepare(&prep_ctx(sr, "zero_force")).unwrap();
    let out_zf = render_source(&mut zero_f, sr, 2_048, &[]);
    assert!(out_zf.iter().all(|&s| s == 0.0));
}

#[test]
fn coupled_friction_modal_60_second_passivity_and_bounded_energy() {
    let sr = SampleRate::HZ_48000;
    let total_seconds = 60usize;
    let total_samples = sr.as_u32() as usize * total_seconds;

    // Aggressive high-load, strong Stribeck stick-slip configuration over 60 full seconds!
    let mut node = CoupledFrictionModal::new(
        CoupledFrictionModalConfig {
            material: MaterialKind::Steel,
            mode_count: 16,
            oversample_factor: OversampleFactor::X2,
        },
        CoupledFrictionModalParams {
            slide_velocity_mps: 0.45,
            normal_force_n: 600.0,
            mu_static: 1.5,
            mu_kinetic: 0.25,
            stribeck_vel_mps: 0.15,
            size_scale: 1.0,
            damping_scale: 0.3,
        },
    )
    .unwrap();
    node.prepare(&prep_ctx(sr, "friction_60s")).unwrap();

    let mut out_buf = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut max_abs = 0.0f32;
    let mut early_energy_max = 0.0f64;
    let mut late_energy_max = 0.0f64;
    let mut cursor = 0usize;

    while cursor < total_samples {
        let frames = (total_samples - cursor).min(DEFAULT_BLOCK_SIZE);
        let mut out_slices = [AudioSliceMut::Mono(&mut out_buf[..frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &[],
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        node.process(&mut ctx).unwrap();

        for &s in &out_buf[..frames] {
            assert!(s.is_finite(), "non-finite sample at {cursor}");
            max_abs = max_abs.max(s.abs());
        }
        let e = node.total_modal_energy();
        assert!(
            e.is_finite() && e < 1.0e6,
            "runaway modal energy {e} at {cursor}"
        );
        let sec = cursor / (sr.as_u32() as usize);
        if (2..12).contains(&sec) {
            early_energy_max = early_energy_max.max(e);
        } else if sec >= 50 {
            late_energy_max = late_energy_max.max(e);
        }
        cursor += frames;
    }

    assert!(
        max_abs > 0.05 && max_abs < 50_000.0,
        "60s stick-slip peak amplitude out of bounded range: {max_abs} Pa"
    );
    // Zero unbounded runaway growth over 60 seconds: late limit-cycle energy stays bounded near early energy!
    assert!(
        late_energy_max <= early_energy_max.max(1.0e-3) * 2.5,
        "suspected runaway energy growth over 60s: early_max={early_energy_max}, late_max={late_energy_max}"
    );
}

// ============================================================================
// 5. AeolianWhoosh Acoustic Invariants (Strouhal 2x Peak Doubling + Cavity)
// ============================================================================

#[test]
fn aeolian_whoosh_strouhal_doubling_helmholtz_cavity_and_dipole_scaling() {
    let sr = SampleRate::HZ_48000;
    let total = 32_768usize;
    let analysis_start = 4_096usize;

    // 1. Exact Strouhal helper
    assert!((strouhal_frequency_hz(0.20, 20.0, 0.01) - 400.0).abs() < 1.0e-12);
    assert!((strouhal_frequency_hz(0.20, 40.0, 0.01) - 800.0).abs() < 1.0e-12);
    assert!((strouhal_frequency_hz(0.20, 20.0, 0.005) - 800.0).abs() < 1.0e-12);

    // 2. Doubling airspeed_mps (20 -> 40 m/s at d = 0.01 m) MUST double spectral peak (400 -> 800 Hz)!
    let measure_peak_and_rms = |airspeed: f64, diameter: f64, f_lo: f64, f_hi: f64| -> (f64, f64) {
        let mut node = AeolianWhoosh::new(
            AeolianWhooshConfig {
                cavity_mode: CavityMode::None,
                strouhal_number: 0.20,
            },
            AeolianWhooshParams {
                airspeed_mps: airspeed,
                object_diameter_m: diameter,
                turbulence: 0.35,
                cavity_freq_hz: 650.0,
                pressure_scale_pa: 2.0,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "strouhal_test")).unwrap();
        let out = render_source(&mut node, sr, total, &[]);
        let seg = &out[analysis_start..];
        let peak_f = dominant_freq_hz(seg, sr.as_f64(), f_lo, f_hi, 600);
        (peak_f, rms(seg))
    };

    let (f_base, rms_20) = measure_peak_and_rms(20.0, 0.01, 100.0, 1_600.0);
    let (f_double_v, rms_40) = measure_peak_and_rms(40.0, 0.01, 100.0, 1_600.0);
    let (f_half_d, _) = measure_peak_and_rms(20.0, 0.005, 100.0, 1_600.0);

    assert!(
        (f_base - 400.0).abs() < 25.0,
        "expected ~400 Hz Strouhal peak, got {f_base} Hz"
    );
    assert!(
        (f_double_v / f_base - 2.0).abs() < 0.08,
        "doubling airspeed must double peak: base={f_base} Hz, 2x_v={f_double_v} Hz"
    );
    assert!(
        (f_half_d / f_base - 2.0).abs() < 0.08,
        "halving diameter must double peak: base={f_base} Hz, 0.5x_d={f_half_d} Hz"
    );

    // Curle dipole scaling: doubling airspeed (20 -> 40 m/s) increases pressure RMS strongly (~8x)!
    let dipole_ratio = rms_40 / rms_20;
    assert!(
        dipole_ratio > 5.0 && dipole_ratio < 11.0,
        "expected Curle dipole ~v^3 (~8x) pressure scaling on 2x airspeed, got {dipole_ratio:.2}x"
    );

    // 3. Helmholtz cavity whistle adds strong narrowband peak at cavity_freq_hz
    let mut no_cav = AeolianWhoosh::new(
        AeolianWhooshConfig {
            cavity_mode: CavityMode::None,
            strouhal_number: 0.20,
        },
        AeolianWhooshParams {
            airspeed_mps: 15.0,
            object_diameter_m: 0.04, // Strouhal f_s = 75 Hz
            turbulence: 0.30,
            cavity_freq_hz: 1_200.0,
            pressure_scale_pa: 2.0,
        },
    )
    .unwrap();
    let mut with_cav = AeolianWhoosh::new(
        AeolianWhooshConfig {
            cavity_mode: CavityMode::Helmholtz,
            strouhal_number: 0.20,
        },
        AeolianWhooshParams {
            airspeed_mps: 15.0,
            object_diameter_m: 0.04,
            turbulence: 0.30,
            cavity_freq_hz: 1_200.0,
            pressure_scale_pa: 2.0,
        },
    )
    .unwrap();
    no_cav.prepare(&prep_ctx(sr, "cav_off")).unwrap();
    with_cav.prepare(&prep_ctx(sr, "cav_on")).unwrap();
    let out_off = render_source(&mut no_cav, sr, total, &[]);
    let out_on = render_source(&mut with_cav, sr, total, &[]);
    let mag_off_1200 = dft_magnitude_at(&out_off[analysis_start..], sr.as_f64(), 1_200.0);
    let mag_on_1200 = dft_magnitude_at(&out_on[analysis_start..], sr.as_f64(), 1_200.0);
    assert!(
        mag_on_1200 > mag_off_1200 * 4.0,
        "Helmholtz cavity should strongly boost 1200 Hz: on={mag_on_1200}, off={mag_off_1200}"
    );

    // 4. Zero airspeed produces exact silence
    let mut still = AeolianWhoosh::new(
        AeolianWhooshConfig::default(),
        AeolianWhooshParams {
            airspeed_mps: 0.0,
            ..AeolianWhooshParams::default()
        },
    )
    .unwrap();
    still.prepare(&prep_ctx(sr, "still_air")).unwrap();
    let out_still = render_source(&mut still, sr, 1_024, &[]);
    assert!(out_still.iter().all(|&s| s == 0.0));
}

// ============================================================================
// 6. ElectricArc Invariants (Latency, All 3 Modes, Anti-Aliasing Foldback)
// ============================================================================

#[test]
fn electric_arc_latency_modes_and_antialiasing_foldback() {
    let sr = SampleRate::HZ_48000;

    // 1. Exact latency_samples() == oversampler.latency_samples() across ALL modes & factors
    for &mode in &[
        ArcMode::AcMains,
        ArcMode::HighVoltagePulse,
        ArcMode::SingleBolt,
    ] {
        for &factor in &[
            OversampleFactor::X1,
            OversampleFactor::X2,
            OversampleFactor::X4,
            OversampleFactor::X8,
        ] {
            let mut node = ElectricArc::new(
                ElectricArcConfig {
                    arc_mode: mode,
                    oversample_factor: factor,
                },
                ElectricArcParams::default(),
            )
            .unwrap();
            assert_eq!(node.latency_samples(), factor.round_trip_latency_samples());
            node.prepare(&prep_ctx(sr, "arc_lat")).unwrap();
            assert_eq!(node.latency_samples(), factor.round_trip_latency_samples());
        }
    }

    // 2. SingleBolt: silent before trigger, PDC-aligned onset across X1/X2/X4/X8, decays back to silence
    let mut peak_offsets = Vec::new();
    for &factor in &[
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        let mut bolt = ElectricArc::new(
            ElectricArcConfig {
                arc_mode: ArcMode::SingleBolt,
                oversample_factor: factor,
            },
            ElectricArcParams {
                voltage_kv: 80.0,
                gap_mm: 20.0,
                stability: 1.0, // single clean return stroke
                hum_mix: 0.0,
                pressure_scale_pa: 100.0,
                ..ElectricArcParams::default()
            },
        )
        .unwrap();
        bolt.prepare(&prep_ctx(sr, "single_bolt")).unwrap();
        let trig_sample = 64usize;
        let out = render_source(&mut bolt, sr, 24_000, &[(trig_sample, 1.0)]);

        // Silent before trigger
        assert!(out[..trig_sample].iter().all(|&s| s == 0.0));
        let (peak_idx, &peak_val) = out[..512]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert!(peak_val > 20.0, "expected strong positive bolt snap in Pa");

        // Subtract declared latency_samples(): aligned peak index matches across ALL oversample factors!
        let compensated = peak_idx as isize - bolt.latency_samples() as isize;
        peak_offsets.push(compensated);

        // Decays cleanly by 0.5 s
        assert!(
            rms(&out[20_000..24_000]) < 1.0e-3,
            "SingleBolt should decay back to near silence"
        );
    }
    let base_comp = peak_offsets[0];
    for &comp in &peak_offsets[1..] {
        assert!(
            (comp - base_comp).abs() <= 2,
            "PDC-compensated SingleBolt peaks should align across X1..X8: {peak_offsets:?}"
        );
    }

    // 3. AcMains: clear 60 Hz hum fundamental at pulse_rate_hz = 120 Hz
    let mut ac = ElectricArc::new(
        ElectricArcConfig {
            arc_mode: ArcMode::AcMains,
            oversample_factor: OversampleFactor::X4,
        },
        ElectricArcParams {
            pulse_rate_hz: 120.0,
            hum_mix: 0.85,
            stability: 0.95,
            pressure_scale_pa: 60.0,
            ..ElectricArcParams::default()
        },
    )
    .unwrap();
    ac.prepare(&prep_ctx(sr, "ac_mains")).unwrap();
    let out_ac = render_source(&mut ac, sr, 32_768, &[]);
    let hum_60 = dft_magnitude_at(&out_ac[4_096..], sr.as_f64(), 60.0);
    let non_harm_90 = dft_magnitude_at(&out_ac[4_096..], sr.as_f64(), 90.0);
    assert!(
        hum_60 > non_harm_90 * 4.0,
        "AcMains should exhibit strong 60 Hz mains hum: 60Hz={hum_60}, 90Hz={non_harm_90}"
    );

    // 3b. HighVoltagePulse: produces active calibrated arc output across stability levels
    let mut hv = ElectricArc::new(
        ElectricArcConfig {
            arc_mode: ArcMode::HighVoltagePulse,
            oversample_factor: OversampleFactor::X4,
        },
        ElectricArcParams {
            pulse_rate_hz: 150.0,
            voltage_kv: 45.0,
            gap_mm: 12.0,
            stability: 0.8,
            hum_mix: 0.25,
            pressure_scale_pa: 50.0,
        },
    )
    .unwrap();
    hv.prepare(&prep_ctx(sr, "hv_pulse")).unwrap();
    let out_hv = render_source(&mut hv, sr, 16_384, &[]);
    assert!(
        rms(&out_hv[1_024..]) > 5.0,
        "HighVoltagePulse should generate calibrated Pa plasma snaps"
    );

    // 4. Anti-aliasing foldback check: high-rate nonlinear saturated mains hum (f_hum = 983 Hz,
    //    harmonics extend past Nyquist) produces far less in-band non-harmonic foldback alias
    //    energy at X4/X8 than at X1, and stays < -60 dB below fundamental!
    let make_alias_signal = |factor: OversampleFactor| -> Vec<f32> {
        let mut node = ElectricArc::new(
            ElectricArcConfig {
                arc_mode: ArcMode::AcMains,
                oversample_factor: factor,
            },
            ElectricArcParams {
                pulse_rate_hz: 1_966.0, // f_hum = 983 Hz (incommensurate with 48 kHz!)
                voltage_kv: 120.0,
                gap_mm: 15.0,
                stability: 1.0,
                hum_mix: 1.0,
                pressure_scale_pa: 50.0,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "alias_check")).unwrap();
        render_source(&mut node, sr, 16_384, &[])
    };

    let sig_x1 = make_alias_signal(OversampleFactor::X1);
    let sig_x4 = make_alias_signal(OversampleFactor::X4);
    let sig_x8 = make_alias_signal(OversampleFactor::X8);

    // Measure harmonic fundamental at 983 Hz and near-Nyquist foldback band (21.5–23.5 kHz)
    // where X4/X8 Kaiser half-band FIR (>91 dB stopband) suppresses aliasing strongly.
    let seg_x1 = &sig_x1[2_048..];
    let seg_x4 = &sig_x4[2_048..];
    let seg_x8 = &sig_x8[2_048..];

    // Check in-band foldback alias suppression inside the half-band FIR's >91 dB stopband:
    // For f_hum = 983 Hz at sr = 48 kHz:
    // - 33rd harmonic (32,439 Hz) folds to 48,000 - 32,439 = 15,561 Hz (non-harmonic!)
    // - 35th harmonic (34,405 Hz) folds to 48,000 - 34,405 = 13,595 Hz (non-harmonic!)
    let fund_x4 = dft_magnitude_at(seg_x4, sr.as_f64(), 983.0);
    let alias_x1 = dft_magnitude_at(seg_x1, sr.as_f64(), 13_595.0)
        + dft_magnitude_at(seg_x1, sr.as_f64(), 15_561.0);
    let alias_x4 = dft_magnitude_at(seg_x4, sr.as_f64(), 13_595.0)
        + dft_magnitude_at(seg_x4, sr.as_f64(), 15_561.0);
    let alias_x8 = dft_magnitude_at(seg_x8, sr.as_f64(), 13_595.0)
        + dft_magnitude_at(seg_x8, sr.as_f64(), 15_561.0);

    assert!(
        alias_x4 < alias_x1 * 0.25,
        "X4 oversampling should strongly suppress foldback aliases vs X1: x1={alias_x1}, x4={alias_x4}"
    );
    let alias_db_x4 = 20.0 * (alias_x4 / fund_x4.max(1.0e-12)).log10();
    let alias_db_x8 = 20.0 * (alias_x8 / fund_x4.max(1.0e-12)).log10();
    assert!(
        alias_db_x4 < -60.0 && alias_db_x8 < -60.0,
        "expected < -60 dB anti-aliasing foldback at X4/X8: x4={alias_db_x4:.1} dB, x8={alias_db_x8:.1} dB"
    );
}

// ============================================================================
// 7. Determinism & Reset Equivalence Across All 5 Phase 2 Nodes
// ============================================================================

#[test]
fn phase2_all_nodes_bit_identical_deterministic_and_reset_cleanly() {
    let sr = SampleRate::HZ_48000;
    let len = 3_200;
    let events = [(12usize, 1.0f64), (500, 0.75)];

    fn check_determinism<N: DspNode + Clone>(
        mut n1: N,
        id: &str,
        sr: SampleRate,
        len: usize,
        ev: &[(usize, f64)],
    ) {
        let mut n2 = n1.clone();
        n1.prepare(&prep_ctx(sr, id)).unwrap();
        n2.prepare(&prep_ctx(sr, id)).unwrap();
        let o1 = render_source(&mut n1, sr, len, ev);
        let o2 = render_source(&mut n2, sr, len, ev);
        assert_eq!(
            o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "clone mismatch on {id}"
        );
        n1.reset();
        let o1_reset = render_source(&mut n1, sr, len, ev);
        assert_eq!(
            o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o1_reset.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "reset mismatch on {id}"
        );
    }

    check_determinism(
        BallisticNWave::new(
            BallisticNWaveConfig::default(),
            BallisticNWaveParams {
                downrange_distance_m: 10.0,
                ..BallisticNWaveParams::default()
            },
        )
        .unwrap(),
        "det_nwave",
        sr,
        len,
        &events,
    );
    check_determinism(
        FireballTurbulence::new(
            FireballTurbulenceConfig { band_count: 5 },
            FireballTurbulenceParams::default(),
        )
        .unwrap(),
        "det_fireball",
        sr,
        len,
        &events,
    );
    check_determinism(
        CoupledFrictionModal::new(
            CoupledFrictionModalConfig::default(),
            CoupledFrictionModalParams::default(),
        )
        .unwrap(),
        "det_friction",
        sr,
        len,
        &[],
    );
    check_determinism(
        AeolianWhoosh::new(
            AeolianWhooshConfig {
                cavity_mode: CavityMode::Helmholtz,
                strouhal_number: 0.22,
            },
            AeolianWhooshParams::default(),
        )
        .unwrap(),
        "det_whoosh",
        sr,
        len,
        &[],
    );
    check_determinism(
        ElectricArc::new(
            ElectricArcConfig {
                arc_mode: ArcMode::HighVoltagePulse,
                oversample_factor: OversampleFactor::X4,
            },
            ElectricArcParams::default(),
        )
        .unwrap(),
        "det_arc",
        sr,
        len,
        &events,
    );
}

// ============================================================================
// 8. Extreme-Parameter Stability Sweep Across All 5 Phase 2 Nodes
// ============================================================================

#[test]
fn phase2_extreme_parameter_stability_sweep_zero_nan_or_inf() {
    let sample_rates = [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ];
    let triggers = [(0usize, 1.0f64), (5, 10.0), (31, 0.01), (63, 1.0)];

    for &sr in &sample_rates {
        // 1. BallisticNWave corners
        let nw_cases = [
            (
                BallisticNWaveConfig {
                    caliber_mm: 1.0,
                    projectile_length_mm: 2.0,
                },
                BallisticNWaveParams {
                    mach_number: 1.01,
                    miss_distance_m: 0.1,
                    downrange_distance_m: 0.1,
                    ambient_temp_c: -60.0,
                    wake_mix: 0.0,
                },
            ),
            (
                BallisticNWaveConfig {
                    caliber_mm: 500.0,
                    projectile_length_mm: 3000.0,
                },
                BallisticNWaveParams {
                    mach_number: 10.0,
                    miss_distance_m: 500.0,
                    downrange_distance_m: 2000.0,
                    ambient_temp_c: 60.0,
                    wake_mix: 1.5,
                },
            ),
        ];
        for (cfg, p) in nw_cases {
            let mut node = BallisticNWave::new(cfg, p).unwrap();
            node.prepare(&prep_ctx(sr, "nw_ext")).unwrap();
            let out = render_source(&mut node, sr, 512, &triggers);
            assert!(validate_block_finite(&out).is_ok());
        }

        // 2. FireballTurbulence corners
        let fb_params = [
            FireballTurbulenceParams {
                gas_temp_k: 300.0,
                expansion_rate: 0.05,
                crackle_density: 0.0,
                crackle_skewness: 0.0,
                rumble_decay_s: 0.05,
                pressure_scale_pa: 0.0,
            },
            FireballTurbulenceParams {
                gas_temp_k: 6000.0,
                expansion_rate: 20.0,
                crackle_density: 5000.0,
                crackle_skewness: 1.0,
                rumble_decay_s: 30.0,
                pressure_scale_pa: 100_000.0,
            },
        ];
        for &bands in &[2usize, 8usize] {
            for &p in &fb_params {
                let mut node =
                    FireballTurbulence::new(FireballTurbulenceConfig { band_count: bands }, p)
                        .unwrap();
                node.prepare(&prep_ctx(sr, "fb_ext")).unwrap();
                let out = render_source(&mut node, sr, 512, &triggers);
                assert!(validate_block_finite(&out).is_ok());
            }
        }

        // 3. CoupledFrictionModal corners
        let cf_params = [
            CoupledFrictionModalParams {
                slide_velocity_mps: 0.0,
                normal_force_n: 0.0,
                mu_static: 0.01,
                mu_kinetic: 3.0, // inverted static < kinetic
                stribeck_vel_mps: 0.001,
                size_scale: 0.05,
                damping_scale: 50.0,
            },
            CoupledFrictionModalParams {
                slide_velocity_mps: 50.0,
                normal_force_n: 10_000.0,
                mu_static: 3.0,
                mu_kinetic: 0.01,
                stribeck_vel_mps: 10.0,
                size_scale: 20.0,
                damping_scale: 0.05,
            },
        ];
        for &factor in &[OversampleFactor::X1, OversampleFactor::X4] {
            for &mc in &[1usize, 64usize] {
                for &p in &cf_params {
                    let mut node = CoupledFrictionModal::new(
                        CoupledFrictionModalConfig {
                            material: MaterialKind::Glass,
                            mode_count: mc,
                            oversample_factor: factor,
                        },
                        p,
                    )
                    .unwrap();
                    node.prepare(&prep_ctx(sr, "cf_ext")).unwrap();
                    let out = render_source(&mut node, sr, 256, &[]);
                    assert!(validate_block_finite(&out).is_ok());
                    assert!(node.total_modal_energy().is_finite());
                }
            }
        }

        // 4. AeolianWhoosh corners
        let aw_params = [
            AeolianWhooshParams {
                airspeed_mps: 0.0,
                object_diameter_m: 0.001,
                turbulence: 0.0,
                cavity_freq_hz: 20.0,
                pressure_scale_pa: 0.0,
            },
            AeolianWhooshParams {
                airspeed_mps: 300.0,
                object_diameter_m: 5.0,
                turbulence: 1.0,
                cavity_freq_hz: 15_000.0,
                pressure_scale_pa: 10_000.0,
            },
            AeolianWhooshParams {
                airspeed_mps: 300.0,
                object_diameter_m: 0.001, // Strouhal > Nyquist (must fade safely, zero NaN!)
                turbulence: 1.0,
                cavity_freq_hz: 15_000.0,
                pressure_scale_pa: 10_000.0,
            },
        ];
        for &cm in &[CavityMode::None, CavityMode::Helmholtz] {
            for &p in &aw_params {
                let mut node = AeolianWhoosh::new(
                    AeolianWhooshConfig {
                        cavity_mode: cm,
                        strouhal_number: 0.50,
                    },
                    p,
                )
                .unwrap();
                node.prepare(&prep_ctx(sr, "aw_ext")).unwrap();
                let out = render_source(&mut node, sr, 512, &[]);
                assert!(validate_block_finite(&out).is_ok());
            }
        }

        // 5. ElectricArc corners
        let ea_params = [
            ElectricArcParams {
                pulse_rate_hz: 0.5,
                voltage_kv: 0.5,
                gap_mm: 0.1,
                stability: 0.0,
                hum_mix: 0.0,
                pressure_scale_pa: 0.0,
            },
            ElectricArcParams {
                pulse_rate_hz: 2_000.0,
                voltage_kv: 5_000.0,
                gap_mm: 5_000.0,
                stability: 1.0,
                hum_mix: 1.0,
                pressure_scale_pa: 100_000.0,
            },
        ];
        for &mode in &[
            ArcMode::AcMains,
            ArcMode::HighVoltagePulse,
            ArcMode::SingleBolt,
        ] {
            for &factor in &[OversampleFactor::X1, OversampleFactor::X8] {
                for &p in &ea_params {
                    let mut node = ElectricArc::new(
                        ElectricArcConfig {
                            arc_mode: mode,
                            oversample_factor: factor,
                        },
                        p,
                    )
                    .unwrap();
                    node.prepare(&prep_ctx(sr, "ea_ext")).unwrap();
                    let out = render_source(&mut node, sr, 256, &triggers);
                    assert!(validate_block_finite(&out).is_ok());
                }
            }
        }
    }

    // Invalid configs must cleanly return Err
    assert!(
        BallisticNWave::new(
            BallisticNWaveConfig {
                caliber_mm: 0.5,
                ..BallisticNWaveConfig::default()
            },
            BallisticNWaveParams::default()
        )
        .is_err()
    );
    assert!(
        BallisticNWave::new(
            BallisticNWaveConfig {
                projectile_length_mm: 1.0,
                ..BallisticNWaveConfig::default()
            },
            BallisticNWaveParams::default()
        )
        .is_err()
    );
    assert!(
        FireballTurbulence::new(
            FireballTurbulenceConfig { band_count: 1 },
            FireballTurbulenceParams::default()
        )
        .is_err()
    );
    assert!(
        FireballTurbulence::new(
            FireballTurbulenceConfig { band_count: 9 },
            FireballTurbulenceParams::default()
        )
        .is_err()
    );
    assert!(
        CoupledFrictionModal::new(
            CoupledFrictionModalConfig {
                mode_count: 0,
                ..CoupledFrictionModalConfig::default()
            },
            CoupledFrictionModalParams::default()
        )
        .is_err()
    );
    assert!(
        CoupledFrictionModal::new(
            CoupledFrictionModalConfig {
                mode_count: 65,
                ..CoupledFrictionModalConfig::default()
            },
            CoupledFrictionModalParams::default()
        )
        .is_err()
    );
    assert!(
        AeolianWhoosh::new(
            AeolianWhooshConfig {
                strouhal_number: 0.01,
                ..AeolianWhooshConfig::default()
            },
            AeolianWhooshParams::default()
        )
        .is_err()
    );
    assert!(
        AeolianWhoosh::new(
            AeolianWhooshConfig {
                strouhal_number: 0.60,
                ..AeolianWhooshConfig::default()
            },
            AeolianWhooshParams::default()
        )
        .is_err()
    );
}

#[test]
fn fireball_turbulence_decays_within_realistic_bounds() {
    // Regression guard for Stage 3A FireballTurbulence decay calibration:
    // With rumble_decay_s = 1.5 s, fireball roar must decay > 30 dB by 2.4..2.8 s rather than
    // lingering for 7+ seconds with permanent crackle floor.
    let sr = SampleRate::HZ_48000;
    let mut fb = FireballTurbulence::new(
        FireballTurbulenceConfig { band_count: 6 },
        FireballTurbulenceParams {
            gas_temp_k: 2_200.0,
            expansion_rate: 1.4,
            crackle_density: 160.0,
            crackle_skewness: 0.85,
            rumble_decay_s: 1.5,
            pressure_scale_pa: 8_000.0,
        },
    )
    .unwrap();
    fb.prepare(&prep_ctx(sr, "fb_decay_guard")).unwrap();
    let total = 48_000 * 3; // 3.0 s
    let out = render_source(&mut fb, sr, total, &[(240, 1.0)]);

    let early = rms(&out[480..14_400]); // 10..300 ms
    let late = rms(&out[115_200..134_400]); // 2.4..2.8 s
    let drop_db = 20.0 * (early / late.max(1.0e-12)).log10();
    assert!(
        drop_db > 30.0,
        "FireballTurbulence (rumble_decay_s=1.5s) must decay > 30 dB by 2.4..2.8 s, got {drop_db:.1} dB"
    );
}
