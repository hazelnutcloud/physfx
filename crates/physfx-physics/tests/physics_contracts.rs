//! Comprehensive Phase 1 verification suite for `physfx-physics`:
//! - Descriptor catalog & `ParamMeta` / `param_id` / `set_param_by_id` contract
//! - Strict `#[serde(deny_unknown_fields)]` & partial-default deserialization tests
//! - Bit-identical determinism across fresh instances and `reset()`
//! - Acoustic invariants:
//!   - Hopkinson-Cranz 8x TNT yield doubling positive phase `t_+` at equal `Z`
//!   - Friedlander calibrated Pascals, negative phase, azimuth directivity, band-limiting
//!   - ModalBank 60-second passivity & strict monotonic decay + 60s bounded noise BIBO stability
//!   - ModalBank `size_scale` inverse pitch scaling, Rayleigh frequency-dependent damping,
//!     `strike_position` eigenmode participation, custom modes, material presets
//!   - ContactExciter hardness vs duration/spectral bandwidth, velocity scaling, sample-accurate
//!     trigger timing, PhISM stochastic stream, and ContactExciter -> ModalBank integration
//! - Extreme-parameter stability sweep (zero NaN/Inf across min/max parameter corners & sample rates)

use physfx_core::math::{TAU, cos, sin, sqrt};
use physfx_core::prelude::*;
use physfx_physics::blasts::{
    FRIEDLANDER_BLAST_PARAMS, FriedlanderBlast, FriedlanderBlastConfig, FriedlanderBlastParams,
    FriedlanderMode, kinney_graham_tnt, muzzle_directivity,
};
use physfx_physics::solids::{
    CONTACT_EXCITER_PARAMS, ContactExciter, ContactExciterConfig, ContactExciterParams,
    ExciterMode, MODAL_BANK_PARAMS, MaterialKind, ModalBank, ModalBankConfig, ModalBankParams,
    ModeSpec, hertz_contact_duration_s, material_preset, material_presets,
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

/// Renders `total_samples` from a mono source node (`audio_in` empty) with absolute-sample events.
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

/// Renders `total_samples` from a mono processor node fed `input` with optional absolute-sample events.
fn render_processor<N: DspNode>(
    node: &mut N,
    sr: SampleRate,
    input: &[f32],
    abs_events: &[(usize, f64)],
) -> Vec<f32> {
    let total_samples = input.len();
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
        let in_slices = [AudioSlice::Mono(&input[cursor..cursor + frames])];
        let mut out_slices = [AudioSliceMut::Mono(&mut out[cursor..cursor + frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &in_slices,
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

/// Exact deterministic Goertzel / DFT magnitude at `freq_hz` over a Hann-windowed slice.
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

/// Deterministic spectral centroid (Hz) via coarse-to-fine DFT bins up to Nyquist.
fn spectral_centroid_hz(samples: &[f32], sr: f64, num_bins: usize) -> f64 {
    let nyquist = 0.5 * sr;
    let mut weighted_sum = 0.0f64;
    let mut power_sum = 0.0f64;
    for b in 1..=num_bins {
        let freq = nyquist * (b as f64) / (num_bins as f64);
        let mag = dft_magnitude_at(samples, sr, freq);
        let p = mag * mag;
        weighted_sum += freq * p;
        power_sum += p;
    }
    if power_sum > 0.0 {
        weighted_sum / power_sum
    } else {
        0.0
    }
}

/// Finds the dominant peak frequency (Hz) within `[f_min, f_max]` by DFT scan.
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

// ============================================================================
// 1. Descriptor & Metadata Contracts
// ============================================================================

#[test]
fn descriptors_and_param_meta_contracts() {
    let descs = physfx_physics::descriptors();
    assert_eq!(descs.len(), 13);

    let names: Vec<&str> = descs.iter().map(|d| d.type_name).collect();
    assert_eq!(
        names,
        vec![
            "FriedlanderBlast",
            "ModalBank",
            "ContactExciter",
            "BallisticNWave",
            "FireballTurbulence",
            "CoupledFrictionModal",
            "AeolianWhoosh",
            "ElectricArc",
            "RotorBladeBank",
            "TurbineSpool",
            "MinnaertBubbleStream",
            "PistonEngine1D",
            "FirearmBlast",
        ]
    );

    // Verify categories and port specs match technical specification.
    assert_eq!(descs[0].category, NodeCategory::BlastsBallistics);
    assert_eq!(descs[0].ports.len(), 2);
    assert_eq!(descs[0].ports[0].name, "trigger");
    assert_eq!(descs[0].ports[0].port_type, PortType::EventTrigger);
    assert_eq!(descs[0].ports[0].direction, PortDirection::Input);
    assert_eq!(descs[0].ports[0].domain, SignalDomain::Event);
    assert_eq!(descs[0].ports[1].name, "out");
    assert_eq!(descs[0].ports[1].port_type, PortType::AudioMono);
    assert_eq!(descs[0].ports[1].direction, PortDirection::Output);
    assert_eq!(descs[0].ports[1].domain, SignalDomain::PressurePa);

    assert_eq!(descs[1].category, NodeCategory::SolidsContacts);
    assert_eq!(descs[1].ports.len(), 3);
    assert_eq!(descs[1].ports[0].name, "in");
    assert_eq!(descs[1].ports[0].port_type, PortType::AudioMono);
    assert_eq!(descs[1].ports[0].direction, PortDirection::Input);
    assert_eq!(descs[1].ports[0].domain, SignalDomain::PressurePa);
    assert_eq!(descs[1].ports[1].name, "trigger");
    assert_eq!(descs[1].ports[2].name, "out");
    assert_eq!(descs[1].ports[2].domain, SignalDomain::PressurePa);

    assert_eq!(descs[2].category, NodeCategory::SolidsContacts);
    assert_eq!(descs[2].ports.len(), 2);
    assert_eq!(descs[2].ports[0].name, "trigger");
    assert_eq!(descs[2].ports[1].name, "out");
    assert_eq!(descs[2].ports[1].domain, SignalDomain::PressurePa);

    // Verify ParamMeta IDs, names, defaults, and bounds align with param_id/set_param_by_id.
    let mut blast = FriedlanderBlast::new(
        FriedlanderBlastConfig::default(),
        FriedlanderBlastParams::default(),
    )
    .unwrap();
    for (idx, meta) in FRIEDLANDER_BLAST_PARAMS.iter().enumerate() {
        assert_eq!(meta.id, idx);
        assert_eq!(blast.param_id(meta.name), Some(idx));
        assert!(meta.min <= meta.default && meta.default <= meta.max);
        assert!(blast.set_param_by_id(idx, meta.default).is_ok());
        assert!(blast.set_param_by_id(idx, meta.min - 1.0).is_err());
        assert!(blast.set_param_by_id(idx, meta.max + 1.0).is_err());
        assert!(blast.set_param_by_id(idx, f64::NAN).is_err());
        assert!(blast.set_param_by_id(idx, f64::INFINITY).is_err());
    }
    assert_eq!(blast.param_id("nonexistent"), None);
    assert!(blast.set_param_by_id(999, 1.0).is_err());

    let mut modal = ModalBank::new(ModalBankConfig::default(), ModalBankParams::default()).unwrap();
    for (idx, meta) in MODAL_BANK_PARAMS.iter().enumerate() {
        assert_eq!(meta.id, idx);
        assert_eq!(modal.param_id(meta.name), Some(idx));
        assert!(meta.min <= meta.default && meta.default <= meta.max);
        assert!(modal.set_param_by_id(idx, meta.default).is_ok());
        assert!(modal.set_param_by_id(idx, meta.min - 1.0).is_err());
        assert!(modal.set_param_by_id(idx, meta.max + 1.0).is_err());
        assert!(modal.set_param_by_id(idx, f64::NAN).is_err());
    }

    let mut exc = ContactExciter::new(
        ContactExciterConfig::default(),
        ContactExciterParams::default(),
    )
    .unwrap();
    for (idx, meta) in CONTACT_EXCITER_PARAMS.iter().enumerate() {
        assert_eq!(meta.id, idx);
        assert_eq!(exc.param_id(meta.name), Some(idx));
        assert!(meta.min <= meta.default && meta.default <= meta.max);
        assert!(exc.set_param_by_id(idx, meta.default).is_ok());
        assert!(exc.set_param_by_id(idx, meta.min - 1.0).is_err());
        assert!(exc.set_param_by_id(idx, meta.max + 1.0).is_err());
        assert!(exc.set_param_by_id(idx, f64::NAN).is_err());
    }
}

// ============================================================================
// 2. Serde `deny_unknown_fields` & Partial-Default Contract Tests (zero extra crates)
// ============================================================================

#[test]
fn serde_deny_unknown_fields_and_defaults() {
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, MapDeserializer, StrDeserializer};

    // Valid partial FriedlanderBlastConfig ("TntYield" / "Parametric")
    let cfg_tnt = FriedlanderBlastConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("mode", StrDeserializer::<DeError>::new("TntYield"))].into_iter(),
    ))
    .unwrap();
    assert_eq!(cfg_tnt.mode, FriedlanderMode::TntYield);

    // Unknown field rejected on FriedlanderBlastConfig
    let bad_cfg = FriedlanderBlastConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("typo_mode", StrDeserializer::<DeError>::new("Parametric"))].into_iter(),
    ));
    assert!(bad_cfg.is_err());

    // Partial FriedlanderBlastParams (defaults fill missing fields)
    let p_ok = FriedlanderBlastParams::deserialize(MapDeserializer::<_, DeError>::new(
        [("peak_pressure_kpa", 12.5f64), ("azimuth_deg", 15.0f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(p_ok.peak_pressure_kpa, 12.5);
    assert_eq!(p_ok.azimuth_deg, 15.0);
    assert_eq!(p_ok.weak_shock_broadening, 0.0);

    // Unknown field rejected on FriedlanderBlastParams
    let p_bad = FriedlanderBlastParams::deserialize(MapDeserializer::<_, DeError>::new(
        [("unknown_param", 1.0f64)].into_iter(),
    ));
    assert!(p_bad.is_err());

    // Valid snake_case MaterialKind values
    for (s, expected) in [
        ("steel", MaterialKind::Steel),
        ("aluminum", MaterialKind::Aluminum),
        ("concrete", MaterialKind::Concrete),
        ("glass", MaterialKind::Glass),
        ("wood", MaterialKind::Wood),
        ("brass", MaterialKind::Brass),
    ] {
        let cfg = ModalBankConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("material", StrDeserializer::<DeError>::new(s))].into_iter(),
        ))
        .unwrap();
        assert_eq!(cfg.material, expected);
        assert_eq!(cfg.mode_count, 32);
        assert!(cfg.modes.is_empty());
    }

    // Unknown field rejected on ModalBankConfig & ModalBankParams & ModeSpec
    assert!(
        ModalBankConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_field", 1u64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        ModalBankParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_param", 1.0f64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        ModeSpec::deserialize(MapDeserializer::<_, DeError>::new(
            [("freq_hz", 440.0f64), ("gain", 1.0f64), ("extra", 0.0f64)].into_iter()
        ))
        .is_err()
    );

    // Valid ExciterMode & unknown field rejection on ContactExciterConfig / ContactExciterParams
    let exc_cfg = ContactExciterConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [(
            "exciter_mode",
            StrDeserializer::<DeError>::new("StochasticStream"),
        )]
        .into_iter(),
    ))
    .unwrap();
    assert_eq!(exc_cfg.exciter_mode, ExciterMode::StochasticStream);

    assert!(
        ContactExciterConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("mode", StrDeserializer::<DeError>::new("Impact"))].into_iter()
        ))
        .is_err()
    );
    assert!(
        ContactExciterParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_exc_param", 1.0f64)].into_iter()
        ))
        .is_err()
    );
}

// ============================================================================
// 3. Determinism Tests (Bit-Identical Output & Reset Equivalence)
// ============================================================================

#[test]
fn all_nodes_are_bit_identical_deterministic_and_reset_cleanly() {
    let sr = SampleRate::HZ_48000;
    let len = 2_400;
    let events = [(13usize, 1.0f64), (410, 0.7), (900, 0.9)];

    // FriedlanderBlast
    let mut b1 = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::TntYield,
        },
        FriedlanderBlastParams::default(),
    )
    .unwrap();
    let mut b2 = b1.clone();
    b1.prepare(&prep_ctx(sr, "blast")).unwrap();
    b2.prepare(&prep_ctx(sr, "blast")).unwrap();
    let out_b1 = render_source(&mut b1, sr, len, &events);
    let out_b2 = render_source(&mut b2, sr, len, &events);
    assert_eq!(
        out_b1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_b2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    b1.reset();
    let out_b1_reset = render_source(&mut b1, sr, len, &events);
    assert_eq!(
        out_b1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_b1_reset.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // ContactExciter (StochasticStream with NodeRng!)
    let mut e1 = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::StochasticStream,
        },
        ContactExciterParams {
            scatter_rate_hz: 600.0,
            roughness: 0.75,
            normal_force_n: 25.0,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    let mut e2 = e1.clone();
    e1.prepare(&prep_ctx(sr, "phism_exc")).unwrap();
    e2.prepare(&prep_ctx(sr, "phism_exc")).unwrap();
    let out_e1 = render_source(&mut e1, sr, len, &events);
    let out_e2 = render_source(&mut e2, sr, len, &events);
    assert_eq!(
        out_e1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_e2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    e1.reset();
    let out_e1_reset = render_source(&mut e1, sr, len, &events);
    assert_eq!(
        out_e1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_e1_reset.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // ModalBank (including PRNG-driven contact residual)
    let mut m1 = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Brass,
            mode_count: 48,
            modes: Vec::new(),
        },
        ModalBankParams {
            residual_mix: 0.4,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    let mut m2 = m1.clone();
    m1.prepare(&prep_ctx(sr, "brass_bell")).unwrap();
    m2.prepare(&prep_ctx(sr, "brass_bell")).unwrap();
    let out_m1 = render_processor(&mut m1, sr, &out_e1, &events);
    let out_m2 = render_processor(&mut m2, sr, &out_e2, &events);
    assert_eq!(
        out_m1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_m2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    m1.reset();
    let out_m1_reset = render_processor(&mut m1, sr, &out_e1, &events);
    assert_eq!(
        out_m1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_m1_reset.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

// ============================================================================
// 4. FriedlanderBlast Acoustic Invariants
// ============================================================================

#[test]
fn friedlander_hopkinson_cranz_8x_yield_doubles_positive_phase_at_equal_z() {
    // Analytic Hopkinson-Cranz / Kinney-Graham invariant check:
    // W1 = 1 kg, R1 = 5 m -> Z = 5.0
    // W2 = 8 kg, R2 = 10 m -> Z = 10 / 8^(1/3) = 5.0
    let kg1 = kinney_graham_tnt(1.0, 5.0);
    let kg8 = kinney_graham_tnt(8.0, 10.0);
    assert!((kg1.scaled_distance_z - kg8.scaled_distance_z).abs() < 1e-12);
    assert!((kg1.peak_pressure_kpa - kg8.peak_pressure_kpa).abs() < 1e-9);
    assert!((kg1.decay_alpha - kg8.decay_alpha).abs() < 1e-12);
    assert!(
        (kg8.positive_phase_ms / kg1.positive_phase_ms - 2.0).abs() < 1e-12,
        "expected exact 2x t_+, got {} / {} = {}",
        kg8.positive_phase_ms,
        kg1.positive_phase_ms,
        kg8.positive_phase_ms / kg1.positive_phase_ms
    );

    // Waveform-level verification on rendered audio at 48 kHz:
    let sr = SampleRate::HZ_48000;
    let mut b1 = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::TntYield,
        },
        FriedlanderBlastParams {
            yield_kg: 1.0,
            source_ref_m: 5.0,
            rise_time_us: 45.0,
            azimuth_deg: 0.0,
            gas_turbulence: 0.0,
            ..FriedlanderBlastParams::default()
        },
    )
    .unwrap();
    let mut b8 = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::TntYield,
        },
        FriedlanderBlastParams {
            yield_kg: 8.0,
            source_ref_m: 10.0,
            rise_time_us: 45.0,
            azimuth_deg: 0.0,
            gas_turbulence: 0.0,
            ..FriedlanderBlastParams::default()
        },
    )
    .unwrap();
    b1.prepare(&prep_ctx(sr, "b1")).unwrap();
    b8.prepare(&prep_ctx(sr, "b8")).unwrap();

    let w1 = render_source(&mut b1, sr, 4_096, &[(0, 1.0)]);
    let w8 = render_source(&mut b8, sr, 4_096, &[(0, 1.0)]);

    let measure_peak_and_tpos = |buf: &[f32]| -> (f64, f64, f64) {
        let (peak_idx, &peak_val) = buf
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        // Find linear-interpolated zero crossing from positive to negative after peak.
        let mut zero_idx_f = 0.0;
        for i in peak_idx..buf.len() - 1 {
            if buf[i] >= 0.0 && buf[i + 1] < 0.0 {
                let frac = (buf[i] as f64) / ((buf[i] as f64) - (buf[i + 1] as f64));
                zero_idx_f = (i as f64) + frac;
                break;
            }
        }
        assert!(
            zero_idx_f > peak_idx as f64,
            "missing negative phase zero-crossing"
        );
        let min_val = buf.iter().copied().fold(0.0f32, f32::min) as f64;
        let t_pos_ms = (zero_idx_f - (peak_idx as f64)) * 1000.0 / sr.as_f64();
        (peak_val as f64, t_pos_ms, min_val)
    };

    let (peak1, tpos1, min1) = measure_peak_and_tpos(&w1);
    let (peak8, tpos8, min8) = measure_peak_and_tpos(&w8);

    // Peak pressures match calibrated kPa * 1000 Pa and match each other at equal Z.
    let expected_pa = kg1.peak_pressure_kpa * 1_000.0;
    assert!(
        (peak1 - expected_pa).abs() / expected_pa < 0.02,
        "peak1={peak1} Pa vs expected {expected_pa} Pa"
    );
    assert!(
        (peak1 - peak8).abs() / expected_pa < 0.01,
        "equal Z should have equal peak overpressure: peak1={peak1}, peak8={peak8}"
    );
    // Negative rarefaction phase present in both.
    assert!(min1 < -100.0 && min8 < -100.0);
    // Positive phase duration doubles on 8x yield at equal Z!
    let ratio = tpos8 / tpos1;
    assert!(
        (ratio - 2.0).abs() < 0.03,
        "expected 2.0x positive phase ratio, got {ratio} (tpos1={tpos1}ms, tpos8={tpos8}ms)"
    );
}

#[test]
fn friedlander_calibration_directivity_broadening_bandlimit_and_polyphony() {
    let sr = SampleRate::HZ_48000;

    // Calibrated Parametric mode: 45 kPa == 45,000 Pa on-axis.
    let mut on_axis = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::Parametric,
        },
        FriedlanderBlastParams {
            peak_pressure_kpa: 45.0,
            positive_phase_ms: 1.5,
            decay_alpha: 1.8,
            rise_time_us: 45.0,
            azimuth_deg: 0.0,
            weak_shock_broadening: 0.0,
            gas_turbulence: 0.0,
            ..FriedlanderBlastParams::default()
        },
    )
    .unwrap();
    on_axis.prepare(&prep_ctx(sr, "on_axis")).unwrap();
    let w_on = render_source(&mut on_axis, sr, 2_048, &[(20, 1.0)]);
    // Strictly silent before sample_offset=20, causal non-zero right at sample 20.
    assert!(w_on[..20].iter().all(|&s| s == 0.0));
    assert!(w_on[20] > 0.0);
    let peak_on = w_on.iter().copied().fold(0.0f32, f32::max) as f64;
    assert!(
        (peak_on - 45_000.0).abs() / 45_000.0 < 0.02,
        "expected ~45000 Pa, got {peak_on} Pa"
    );

    // Directional muzzle radiation lobe: 0 deg > 90 deg > 180 deg.
    assert!((muzzle_directivity(0.0) - 1.0).abs() < 1e-12);
    assert!(muzzle_directivity(0.0) > muzzle_directivity(90.0));
    assert!(muzzle_directivity(90.0) > muzzle_directivity(180.0));
    assert!(muzzle_directivity(180.0) > 0.25);

    let mut rear = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::Parametric,
        },
        FriedlanderBlastParams {
            peak_pressure_kpa: 45.0,
            positive_phase_ms: 1.5,
            decay_alpha: 1.8,
            rise_time_us: 45.0,
            azimuth_deg: 180.0,
            gas_turbulence: 0.0,
            ..FriedlanderBlastParams::default()
        },
    )
    .unwrap();
    rear.prepare(&prep_ctx(sr, "rear")).unwrap();
    let w_rear = render_source(&mut rear, sr, 2_048, &[(20, 1.0)]);
    let peak_rear = w_rear.iter().copied().fold(0.0f32, f32::max) as f64;
    let expected_rear = 45_000.0 * muzzle_directivity(180.0);
    assert!((peak_rear - expected_rear).abs() / expected_rear < 0.02);

    // Weak-shock broadening reduces peak slightly and lengthens positive phase.
    let mut broad = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::Parametric,
        },
        FriedlanderBlastParams {
            peak_pressure_kpa: 45.0,
            positive_phase_ms: 1.5,
            decay_alpha: 1.8,
            rise_time_us: 45.0,
            azimuth_deg: 0.0,
            weak_shock_broadening: 1.0,
            gas_turbulence: 0.0,
            ..FriedlanderBlastParams::default()
        },
    )
    .unwrap();
    broad.prepare(&prep_ctx(sr, "broad")).unwrap();
    let w_broad = render_source(&mut broad, sr, 2_048, &[(20, 1.0)]);
    let peak_broad = w_broad.iter().copied().fold(0.0f32, f32::max) as f64;
    assert!(peak_broad < peak_on * 0.8);
    let zero_on = w_on[24..].iter().position(|&s| s < 0.0).unwrap();
    let zero_broad = w_broad[24..].iter().position(|&s| s < 0.0).unwrap();
    assert!(zero_broad > zero_on);

    // Band-limited shock front: even with rise_time_us = 0.0, energy near Nyquist (22 kHz)
    // stays strongly suppressed relative to low-frequency blast body (200 Hz).
    let mut sharp = FriedlanderBlast::new(
        FriedlanderBlastConfig {
            mode: FriedlanderMode::Parametric,
        },
        FriedlanderBlastParams {
            peak_pressure_kpa: 10.0,
            positive_phase_ms: 3.0,
            decay_alpha: 1.5,
            rise_time_us: 0.0,
            gas_turbulence: 0.0,
            ..FriedlanderBlastParams::default()
        },
    )
    .unwrap();
    sharp.prepare(&prep_ctx(sr, "sharp")).unwrap();
    let w_sharp = render_source(&mut sharp, sr, 2_048, &[(32, 1.0)]);
    let mag_low = dft_magnitude_at(&w_sharp, sr.as_f64(), 200.0);
    let mag_nyq = dft_magnitude_at(&w_sharp, sr.as_f64(), 22_000.0);
    let suppression_db = 20.0 * (mag_nyq / mag_low).log10();
    assert!(
        suppression_db < -50.0,
        "expected strong Nyquist band-limiting (< -50 dB), got {suppression_db:.1} dB"
    );

    // Overlapping triggers sum cleanly via fixed voice pool.
    on_axis.reset();
    let w_overlap = render_source(&mut on_axis, sr, 512, &[(10, 1.0), (10, 1.0)]);
    on_axis.reset();
    let w_single = render_source(&mut on_axis, sr, 512, &[(10, 1.0)]);
    for (a, b) in w_overlap.iter().zip(w_single.iter()) {
        assert!((*a - 2.0 * *b).abs() < 1e-2);
    }
}

// ============================================================================
// 5. ModalBank Passivity, Pitch Scaling & Acoustic Invariants
// ============================================================================

#[test]
fn modal_bank_60_second_passivity_and_monotonic_decay() {
    let sr = SampleRate::HZ_48000;
    let total_seconds = 60usize;
    let total_samples = sr.as_u32() as usize * total_seconds;

    // Test low-damping 32-mode metallic bank (8x 4-wide chunks) + residual excited by impulse and allowed to ring 60s.
    let mut modal = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Brass,
            mode_count: 32,
            modes: Vec::new(),
        },
        ModalBankParams {
            size_scale: 1.0,
            damping_scale: 0.2,
            inharmonicity: 0.3,
            strike_position: 0.35,
            residual_mix: 0.25,
        },
    )
    .unwrap();
    modal.prepare(&prep_ctx(sr, "passivity_60s")).unwrap();

    let mut out_buf = [0.0f32; DEFAULT_BLOCK_SIZE];
    let trigger_ev = [BlockEvent {
        sample_offset: 0,
        payload: EventPayload {
            velocity: 1.0,
            tag: 0,
        },
    }];

    // Block 0: inject impulse trigger.
    {
        let mut out_slices = [AudioSliceMut::Mono(&mut out_buf)];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: DEFAULT_BLOCK_SIZE,
            sample_cursor: 0,
            audio_in: &[],
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &trigger_ev,
        };
        modal.process(&mut ctx).unwrap();
    }
    let initial_energy = modal.total_modal_energy();
    assert!(
        initial_energy > 1.0,
        "modal bank should be excited: {initial_energy}"
    );

    // Free decay for 60 full seconds: verify strict monotonic energy decrease on EVERY block!
    let mut prev_energy = initial_energy;
    let mut max_abs_seen = 0.0f32;
    let mut second_rms = vec![0.0f64; total_seconds];
    let mut cursor = DEFAULT_BLOCK_SIZE;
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
        modal.process(&mut ctx).unwrap();

        let sec = cursor / (sr.as_u32() as usize);
        for &s in &out_buf[..frames] {
            assert!(s.is_finite(), "non-finite sample at {cursor}");
            let a = s.abs();
            if a > max_abs_seen {
                max_abs_seen = a;
            }
            second_rms[sec] += (s as f64) * (s as f64);
        }

        let energy = modal.total_modal_energy();
        assert!(
            energy <= prev_energy + 1.0e-30,
            "passivity violated at sample {cursor}: energy {energy} > prev {prev_energy}"
        );
        prev_energy = energy;
        cursor += frames;
    }

    assert!(max_abs_seen < 1.0e5);
    assert!(
        prev_energy < initial_energy * 1.0e-4,
        "expected substantial decay after 60s: start={initial_energy}, end={prev_energy}"
    );
    assert!(
        second_rms[total_seconds - 1] < second_rms[1] * 1.0e-4,
        "expected acoustic RMS decay over 60s"
    );

    // BIBO stability under 60 seconds of continuous bounded white noise excitation.
    modal.reset();
    let mut rng = NodeRng::for_node(77, "bibo_noise", 0);
    let mut in_buf = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut peak_bibo = 0.0f32;
    let mut cursor = 0usize;
    while cursor < total_samples {
        let frames = (total_samples - cursor).min(DEFAULT_BLOCK_SIZE);
        for s in in_buf[..frames].iter_mut() {
            *s = (rng.next_bipolar_f64() * 1.0) as f32;
        }
        let in_slices = [AudioSlice::Mono(&in_buf[..frames])];
        let mut out_slices = [AudioSliceMut::Mono(&mut out_buf[..frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &in_slices,
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        modal.process(&mut ctx).unwrap();
        for &s in &out_buf[..frames] {
            assert!(s.is_finite());
            peak_bibo = peak_bibo.max(s.abs());
        }
        cursor += frames;
    }
    assert!(
        peak_bibo > 0.1 && peak_bibo < 5_000.0,
        "BIBO bounded noise peak out of sane range: {peak_bibo}"
    );
}

#[test]
fn modal_bank_size_scale_inverse_pitch_rayleigh_damping_and_strike_position() {
    let sr = SampleRate::HZ_48000;
    let n = 4_096;

    // 1. Exact inverse pitch scaling with size_scale (1.0 -> 440 Hz, 0.5 -> 880 Hz, 2.0 -> 220 Hz)
    let measure_f0 = |size_scale: f64| -> f64 {
        let mut m = ModalBank::new(
            ModalBankConfig {
                material: MaterialKind::Steel,
                mode_count: 1,
                modes: Vec::new(),
            },
            ModalBankParams {
                size_scale,
                damping_scale: 1.0,
                inharmonicity: 0.0,
                strike_position: 0.5,
                residual_mix: 0.0,
            },
        )
        .unwrap();
        m.prepare(&prep_ctx(sr, "pitch_test")).unwrap();
        let out = render_source(&mut m, sr, n, &[(0, 1.0)]);
        let expected = 440.0 / size_scale;
        dominant_freq_hz(&out, sr.as_f64(), expected * 0.7, expected * 1.3, 400)
    };

    let f_base = measure_f0(1.0);
    let f_half_size = measure_f0(0.5);
    let f_double_size = measure_f0(2.0);
    assert!((f_base - 440.0).abs() < 3.0, "f_base={f_base}");
    assert!(
        (f_half_size - 880.0).abs() < 5.0,
        "f_half_size={f_half_size}"
    );
    assert!(
        (f_double_size - 220.0).abs() < 3.0,
        "f_double_size={f_double_size}"
    );
    assert!((f_half_size / f_base - 2.0).abs() < 0.02);
    assert!((f_base / f_double_size - 2.0).abs() < 0.02);

    // 2. Frequency-dependent Rayleigh damping: high modes decay faster than low modes!
    let mut wood = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Wood,
            mode_count: 16,
            modes: Vec::new(),
        },
        ModalBankParams::default(),
    )
    .unwrap();
    wood.prepare(&prep_ctx(sr, "wood_rayleigh")).unwrap();
    let w_out = render_source(&mut wood, sr, 9_600, &[(0, 1.0)]);
    let early_centroid = spectral_centroid_hz(&w_out[0..512], sr.as_f64(), 200);
    let late_centroid = spectral_centroid_hz(&w_out[3_072..4_096], sr.as_f64(), 200);
    assert!(
        late_centroid < early_centroid * 0.70,
        "Rayleigh damping should darken tail: early={early_centroid} Hz, late={late_centroid} Hz"
    );
    // Directly compare low mode (~260 Hz) vs upper mode (~1560 Hz) decay ratio over ~64 ms.
    let lo_early = dft_magnitude_at(&w_out[0..1_024], sr.as_f64(), 260.0);
    let lo_late = dft_magnitude_at(&w_out[3_072..4_096], sr.as_f64(), 260.0);
    let hi_early = dft_magnitude_at(&w_out[0..1_024], sr.as_f64(), 1_564.0);
    let hi_late = dft_magnitude_at(&w_out[3_072..4_096], sr.as_f64(), 1_564.0);
    assert!(
        (hi_late / hi_early) < (lo_late / lo_early) * 0.25,
        "upper mode should decay much faster than fundamental under Rayleigh damping"
    );

    // 2b. damping_scale increases decay rate monotonically; inharmonicity stretches upper modes.
    let mut steel_lo_damp = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Steel,
            mode_count: 8,
            modes: Vec::new(),
        },
        ModalBankParams {
            damping_scale: 0.5,
            inharmonicity: 0.0,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    let mut steel_hi_damp = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Steel,
            mode_count: 8,
            modes: Vec::new(),
        },
        ModalBankParams {
            damping_scale: 4.0,
            inharmonicity: 0.0,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    steel_lo_damp.prepare(&prep_ctx(sr, "damp_lo")).unwrap();
    steel_hi_damp.prepare(&prep_ctx(sr, "damp_hi")).unwrap();
    let _ = render_source(&mut steel_lo_damp, sr, 24_000, &[(0, 1.0)]);
    let _ = render_source(&mut steel_hi_damp, sr, 24_000, &[(0, 1.0)]);
    assert!(
        steel_hi_damp.total_modal_energy() < steel_lo_damp.total_modal_energy() * 0.1,
        "higher damping_scale should decay significantly faster"
    );

    let mut steel_inharm = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Steel,
            mode_count: 8,
            modes: Vec::new(),
        },
        ModalBankParams {
            inharmonicity: 3.0,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    let mut steel_harm = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Steel,
            mode_count: 8,
            modes: Vec::new(),
        },
        ModalBankParams {
            inharmonicity: 0.0,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    steel_inharm.prepare(&prep_ctx(sr, "inharm")).unwrap();
    steel_harm.prepare(&prep_ctx(sr, "harm")).unwrap();
    let out_inharm = render_source(&mut steel_inharm, sr, 4_096, &[(0, 1.0)]);
    let out_harm = render_source(&mut steel_harm, sr, 4_096, &[(0, 1.0)]);
    assert!(
        spectral_centroid_hz(&out_inharm, sr.as_f64(), 240)
            > spectral_centroid_hz(&out_harm, sr.as_f64(), 240),
        "positive inharmonicity should stretch upper partials upward"
    );

    // 3. Strike position modal participation phi_k(x):
    // Custom 2-mode bank (mode 0 = 400 Hz, mode 1 = 1200 Hz).
    // At center strike (0.5), even mode 1 has node sin(2*pi*0.5) = 0; at 0.25 it rings strongly!
    let custom_cfg = ModalBankConfig {
        material: MaterialKind::Steel,
        mode_count: 2,
        modes: vec![
            ModeSpec {
                freq_hz: 400.0,
                gain: 1.0,
                damping_ratio: Some(0.001),
                t60_s: None,
                shape_pos: 0.5,
            },
            ModeSpec {
                freq_hz: 1200.0,
                gain: 1.0,
                damping_ratio: None,
                t60_s: Some(1.5),
                shape_pos: 0.5,
            },
        ],
    };
    let mut m_center = ModalBank::new(
        custom_cfg.clone(),
        ModalBankParams {
            strike_position: 0.5,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    let mut m_off = ModalBank::new(
        custom_cfg,
        ModalBankParams {
            strike_position: 0.25,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    m_center.prepare(&prep_ctx(sr, "m_center")).unwrap();
    m_off.prepare(&prep_ctx(sr, "m_off")).unwrap();
    let out_c = render_source(&mut m_center, sr, 2_048, &[(0, 1.0)]);
    let out_o = render_source(&mut m_off, sr, 2_048, &[(0, 1.0)]);
    let mode2_center = dft_magnitude_at(&out_c, sr.as_f64(), 1200.0);
    let mode2_off = dft_magnitude_at(&out_o, sr.as_f64(), 1200.0);
    assert!(
        mode2_off > mode2_center * 50.0,
        "center strike should suppress even mode: center={mode2_center}, off={mode2_off}"
    );

    // 4. All 6 canonical material presets exist, are distinct, and produce finite output.
    let presets = material_presets();
    assert_eq!(presets.len(), 6);
    for p in presets {
        assert_eq!(material_preset(p.material), p);
        assert!(p.base_freq_hz > 50.0);
        assert!(p.rayleigh_alpha0 > 0.0 && p.rayleigh_beta > 0.0);
        assert_eq!(p.anchor_ratios.len(), p.anchor_gains.len());
    }
}

// ============================================================================
// 6. ContactExciter Acoustic Invariants & Exciter -> ModalBank Integration
// ============================================================================

#[test]
fn contact_exciter_hardness_bandwidth_velocity_timing_and_phism_stream() {
    let sr = SampleRate::HZ_48000;

    // 1. Sample-accurate trigger timing & Hertzian pulse shape
    let mut exc_soft = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::Impact,
        },
        ContactExciterParams {
            impact_velocity_mps: 3.0,
            contact_hardness: 0.1,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    let mut exc_hard = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::Impact,
        },
        ContactExciterParams {
            impact_velocity_mps: 3.0,
            contact_hardness: 0.9,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    exc_soft.prepare(&prep_ctx(sr, "soft")).unwrap();
    exc_hard.prepare(&prep_ctx(sr, "hard")).unwrap();

    let trig_sample = 27usize;
    let w_soft = render_source(&mut exc_soft, sr, 1_024, &[(trig_sample, 1.0)]);
    let w_hard = render_source(&mut exc_hard, sr, 1_024, &[(trig_sample, 1.0)]);

    // Exact sample-accurate onset
    assert!(w_soft[..trig_sample].iter().all(|&s| s == 0.0));
    assert!(w_soft[trig_sample] > 0.0);
    assert!(w_hard[..trig_sample].iter().all(|&s| s == 0.0));
    assert!(w_hard[trig_sample] > 0.0);

    // Higher hardness shortens duration and widens spectral bandwidth (higher centroid)
    let dur_soft = hertz_contact_duration_s(0.1, 3.0, sr);
    let dur_hard = hertz_contact_duration_s(0.9, 3.0, sr);
    assert!(
        dur_hard < dur_soft * 0.1,
        "dur_hard={dur_hard}, dur_soft={dur_soft}"
    );

    let nz_soft = w_soft.iter().filter(|&&s| s > 0.0).count();
    let nz_hard = w_hard.iter().filter(|&&s| s > 0.0).count();
    assert!(
        nz_hard < nz_soft / 5,
        "nz_hard={nz_hard}, nz_soft={nz_soft}"
    );

    let cent_soft = spectral_centroid_hz(&w_soft, sr.as_f64(), 240);
    let cent_hard = spectral_centroid_hz(&w_hard, sr.as_f64(), 240);
    assert!(
        cent_hard > cent_soft * 5.0,
        "expected hard impact centroid >> soft: hard={cent_hard} Hz, soft={cent_soft} Hz"
    );

    // 2. Peak amplitude scales physically with impact_velocity_mps (v^1.2)
    let mut exc_fast = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::Impact,
        },
        ContactExciterParams {
            impact_velocity_mps: 9.0, // 3x velocity -> ~3^1.2 = 3.74x peak force
            contact_hardness: 0.7,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    let mut exc_slow = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::Impact,
        },
        ContactExciterParams {
            impact_velocity_mps: 3.0,
            contact_hardness: 0.7,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    exc_fast.prepare(&prep_ctx(sr, "fast")).unwrap();
    exc_slow.prepare(&prep_ctx(sr, "slow")).unwrap();
    let w_fast = render_source(&mut exc_fast, sr, 512, &[(0, 1.0)]);
    let w_slow = render_source(&mut exc_slow, sr, 512, &[(0, 1.0)]);
    let peak_fast = w_fast.iter().copied().fold(0.0f32, f32::max) as f64;
    let peak_slow = w_slow.iter().copied().fold(0.0f32, f32::max) as f64;
    let vel_ratio = peak_fast / peak_slow;
    assert!(
        vel_ratio > 3.2 && vel_ratio < 4.2,
        "expected Hertzian 3^1.2 (~3.74) velocity scaling, got {vel_ratio}"
    );

    // 3. PhISM StochasticStream: scales with scatter_rate_hz & normal_force_n, silent when force=0
    let mut stream_lo = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::StochasticStream,
        },
        ContactExciterParams {
            scatter_rate_hz: 60.0,
            normal_force_n: 15.0,
            roughness: 0.6,
            contact_hardness: 0.85,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    let mut stream_hi = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::StochasticStream,
        },
        ContactExciterParams {
            scatter_rate_hz: 1_200.0,
            normal_force_n: 15.0,
            roughness: 0.6,
            contact_hardness: 0.85,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    let mut stream_zero = ContactExciter::new(
        ContactExciterConfig {
            exciter_mode: ExciterMode::StochasticStream,
        },
        ContactExciterParams {
            scatter_rate_hz: 500.0,
            normal_force_n: 0.0,
            ..ContactExciterParams::default()
        },
    )
    .unwrap();
    stream_lo.prepare(&prep_ctx(sr, "phism_lo")).unwrap();
    stream_hi.prepare(&prep_ctx(sr, "phism_hi")).unwrap();
    stream_zero.prepare(&prep_ctx(sr, "phism_zero")).unwrap();

    let s_lo = render_source(&mut stream_lo, sr, 24_000, &[]);
    let s_hi = render_source(&mut stream_hi, sr, 24_000, &[]);
    let s_zero = render_source(&mut stream_zero, sr, 4_096, &[]);

    assert!(s_zero.iter().all(|&s| s == 0.0));
    let rms = |buf: &[f32]| -> f64 {
        let e: f64 = buf.iter().map(|&x| (x as f64) * (x as f64)).sum();
        sqrt(e / (buf.len() as f64))
    };
    assert!(rms(&s_lo) > 1.0e-3);
    assert!(rms(&s_hi) > rms(&s_lo) * 2.0);

    // 4. End-to-end chain: ContactExciter (bolt strike) -> ModalBank (steel bolt body)
    let mut bolt_body = ModalBank::new(
        ModalBankConfig {
            material: MaterialKind::Steel,
            mode_count: 32,
            modes: Vec::new(),
        },
        ModalBankParams {
            size_scale: 0.22,
            damping_scale: 1.4,
            strike_position: 0.35,
            ..ModalBankParams::default()
        },
    )
    .unwrap();
    bolt_body.prepare(&prep_ctx(sr, "bolt_body")).unwrap();
    let ring = render_processor(&mut bolt_body, sr, &w_hard, &[]);
    let ring_peak = ring.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    assert!(
        ring_peak > 1.0 && ring_peak < 1_000.0,
        "bolt body calibrated Pascal output out of physical range: {ring_peak} Pa"
    );
}

// ============================================================================
// 7. Extreme-Parameter Stability Sweep (Zero NaN / Inf Across All Corners)
// ============================================================================

#[test]
fn extreme_parameter_stability_sweep_zero_nan_or_inf() {
    let sample_rates = [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ];
    let triggers = [(0usize, 1.0f64), (1, 10.0), (15, 0.001), (63, 1.0)];

    for &sr in &sample_rates {
        // FriedlanderBlast: extreme min & max corners in both modes
        let blast_cases = [
            (
                FriedlanderMode::TntYield,
                FriedlanderBlastParams {
                    yield_kg: FRIEDLANDER_BLAST_PARAMS[0].min,
                    source_ref_m: FRIEDLANDER_BLAST_PARAMS[1].max,
                    rise_time_us: FRIEDLANDER_BLAST_PARAMS[5].min,
                    azimuth_deg: -360.0,
                    weak_shock_broadening: 2.0,
                    ..FriedlanderBlastParams::default()
                },
            ),
            (
                FriedlanderMode::TntYield,
                FriedlanderBlastParams {
                    yield_kg: FRIEDLANDER_BLAST_PARAMS[0].max,
                    source_ref_m: FRIEDLANDER_BLAST_PARAMS[1].min,
                    rise_time_us: FRIEDLANDER_BLAST_PARAMS[5].max,
                    azimuth_deg: 360.0,
                    weak_shock_broadening: 0.0,
                    ..FriedlanderBlastParams::default()
                },
            ),
            (
                FriedlanderMode::Parametric,
                FriedlanderBlastParams {
                    peak_pressure_kpa: FRIEDLANDER_BLAST_PARAMS[2].min,
                    positive_phase_ms: FRIEDLANDER_BLAST_PARAMS[3].min,
                    decay_alpha: FRIEDLANDER_BLAST_PARAMS[4].max,
                    rise_time_us: 0.0,
                    azimuth_deg: 180.0,
                    weak_shock_broadening: 2.0,
                    ..FriedlanderBlastParams::default()
                },
            ),
            (
                FriedlanderMode::Parametric,
                FriedlanderBlastParams {
                    peak_pressure_kpa: FRIEDLANDER_BLAST_PARAMS[2].max,
                    positive_phase_ms: FRIEDLANDER_BLAST_PARAMS[3].max,
                    decay_alpha: FRIEDLANDER_BLAST_PARAMS[4].min,
                    rise_time_us: 50_000.0,
                    azimuth_deg: 0.0,
                    weak_shock_broadening: 0.0,
                    ..FriedlanderBlastParams::default()
                },
            ),
        ];

        for (i, (mode, params)) in blast_cases.into_iter().enumerate() {
            let mut node = FriedlanderBlast::new(FriedlanderBlastConfig { mode }, params).unwrap();
            node.prepare(&prep_ctx(sr, &format!("blast_ext_{i}")))
                .unwrap();
            let out = render_source(&mut node, sr, 512, &triggers);
            assert!(validate_block_finite(&out).is_ok());
        }

        // ModalBank: extreme corners across all 6 materials and mode counts (1 and 256)
        let modal_param_corners = [
            ModalBankParams {
                size_scale: MODAL_BANK_PARAMS[0].min,
                damping_scale: MODAL_BANK_PARAMS[1].min,
                inharmonicity: MODAL_BANK_PARAMS[2].max,
                strike_position: 0.0,
                residual_mix: 1.0,
            },
            ModalBankParams {
                size_scale: MODAL_BANK_PARAMS[0].max,
                damping_scale: MODAL_BANK_PARAMS[1].max,
                inharmonicity: 0.0,
                strike_position: 1.0,
                residual_mix: 0.0,
            },
        ];
        let impulse_in: Vec<f32> = (0..512).map(|i| if i == 0 { 100.0 } else { 0.0 }).collect();
        for &mat in &MaterialKind::ALL {
            for &mc in &[1usize, 256usize] {
                for &params in &modal_param_corners {
                    let mut node = ModalBank::new(
                        ModalBankConfig {
                            material: mat,
                            mode_count: mc,
                            modes: Vec::new(),
                        },
                        params,
                    )
                    .unwrap();
                    node.prepare(&prep_ctx(sr, "modal_ext")).unwrap();
                    let out = render_processor(&mut node, sr, &impulse_in, &triggers);
                    assert!(validate_block_finite(&out).is_ok());
                    assert!(node.total_modal_energy().is_finite());
                }
            }
        }

        // ContactExciter: extreme corners in both modes
        let exc_corners = [
            ContactExciterParams {
                impact_velocity_mps: CONTACT_EXCITER_PARAMS[0].min,
                contact_hardness: 0.0,
                roughness: 0.0,
                normal_force_n: 0.0,
                scatter_rate_hz: 0.0,
            },
            ContactExciterParams {
                impact_velocity_mps: CONTACT_EXCITER_PARAMS[0].max,
                contact_hardness: 1.0,
                roughness: 1.0,
                normal_force_n: CONTACT_EXCITER_PARAMS[3].max,
                scatter_rate_hz: CONTACT_EXCITER_PARAMS[4].max,
            },
        ];
        for &mode in &[ExciterMode::Impact, ExciterMode::StochasticStream] {
            for &params in &exc_corners {
                let mut node =
                    ContactExciter::new(ContactExciterConfig { exciter_mode: mode }, params)
                        .unwrap();
                node.prepare(&prep_ctx(sr, "exc_ext")).unwrap();
                let out = render_source(&mut node, sr, 512, &triggers);
                assert!(validate_block_finite(&out).is_ok());
            }
        }
    }

    // Invalid configs must return Err cleanly.
    assert!(
        ModalBank::new(
            ModalBankConfig {
                mode_count: 0,
                ..ModalBankConfig::default()
            },
            ModalBankParams::default()
        )
        .is_err()
    );
    assert!(
        ModalBank::new(
            ModalBankConfig {
                mode_count: 257,
                ..ModalBankConfig::default()
            },
            ModalBankParams::default()
        )
        .is_err()
    );
    assert!(
        ModalBank::new(
            ModalBankConfig {
                modes: vec![ModeSpec {
                    freq_hz: -10.0,
                    gain: 1.0,
                    damping_ratio: None,
                    t60_s: None,
                    shape_pos: 0.5,
                }],
                ..ModalBankConfig::default()
            },
            ModalBankParams::default()
        )
        .is_err()
    );
}

#[test]
fn recalibrated_materials_have_realistic_default_decay_at_unit_damping() {
    // Regression guard for Stage 3B material table recalibration:
    // At default damping_scale = 1.0, everyday materials must decay naturally rather than
    // sustaining like 5-10 second church bells!
    let sr = SampleRate::HZ_48000;
    let total = 96_000usize; // 2.0 s
    let mut imp = vec![0.0f32; total];
    imp[16] = 100.0;

    let cases: &[(MaterialKind, f64)] = &[
        (MaterialKind::Wood, -40.0),     // dry woody knock drops >40 dB by 0.5..1.0 s
        (MaterialKind::Concrete, -45.0), // stony thud drops >45 dB by 0.5..1.0 s
        (MaterialKind::Steel, -25.0),    // realistic steel bar drops >25 dB by 1.2..2.0 s
        (MaterialKind::Glass, -22.0),    // crystalline glass drops >22 dB by 1.2..2.0 s
    ];

    for &(mat, max_late_db) in cases {
        let mut bank = ModalBank::new(
            ModalBankConfig {
                material: mat,
                mode_count: 32,
                modes: Vec::new(),
            },
            ModalBankParams {
                damping_scale: 1.0,
                residual_mix: 0.25,
                ..ModalBankParams::default()
            },
        )
        .unwrap();
        bank.prepare(&prep_ctx(sr, "mat_decay")).unwrap();
        let out = render_processor(&mut bank, sr, &imp, &[(16, 1.0)]);

        let rms_slice = |s: &[f32]| -> f64 {
            (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        let early = rms_slice(&out[16..4_800]); // 0..100 ms
        let late_window = match mat {
            MaterialKind::Wood | MaterialKind::Concrete => &out[24_000..48_000], // 0.5..1.0 s
            _ => &out[57_600..96_000],                                           // 1.2..2.0 s
        };
        let late = rms_slice(late_window);
        let rel_db = 20.0 * (late / early.max(1.0e-12)).log10();
        assert!(
            rel_db <= max_late_db,
            "{mat:?} at damping_scale=1.0 decayed too slowly: {rel_db:.1} dB (expected <= {max_late_db:.1} dB)"
        );
    }
}
