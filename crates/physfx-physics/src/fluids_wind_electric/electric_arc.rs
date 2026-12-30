//! Oversampled spark-gap plasma breakdown and electric arc synthesizer (`ElectricArc`).
//!
//! Executes inside an [`Oversampler`] substep loop (1x/2x/4x/8x linear-phase polyphase half-band
//! FIR) and reports exact PDC latency `latency_samples() == oversampler.latency_samples()`.
//!
//! Synthesizes four physically grounded components in calibrated Pascals (`PressurePa`):
//! 1. **Plasma breakdown impulse train** across three modes (`AcMains`, `HighVoltagePulse`,
//!    `SingleBolt` event-triggered).
//! 2. **Band-limited air-snap pops** (fixed 16-voice pool of $C^2$ bipolar cylindrical shock snaps
//!    with gap/voltage-scaled duration and nonlinear plasma wave steepening inside the oversampler).
//! 3. **Ionized broadband plasma hiss** driven by `NodeRng` through a gap-tuned `ZdfSvf` bandpass
//!    gated by the decaying thermal plasma channel envelope.
//! 4. **Nonlinear transformer / mains hum** (`hum_mix`) via magnetic-core `tanh` saturation inside
//!    the oversampler so high-order harmonics are anti-aliased before decimation.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{TAU, clamp, exp, flush_denormal_f64, lerp, pow, sin, sqrt, tanh};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    OversampleFactor, Oversampler, PortDirection, PortSpec, PortType, PrepareContext,
    ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;
use crate::serde_oversample;

/// Fixed voice pool capacity for overlapping plasma breakdown air-snap pops.
const MAX_SNAP_VOICES: usize = 16;

/// Fixed pending trigger queue for PDC-aligned `SingleBolt` / manual spark triggers.
const MAX_PENDING_TRIGGERS: usize = 16;

/// Operating discharge topology for [`ElectricArc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArcMode {
    /// Continuous AC mains / Jacob's ladder arc with full-wave breakdown at `pulse_rate_hz`
    /// and nonlinear mains/transformer hum at `0.5 * pulse_rate_hz`.
    AcMains,
    /// Continuous high-voltage pulse generator (taser, Tesla coil, spark gap) with
    /// stability-controlled inter-pulse jitter.
    #[default]
    HighVoltagePulse,
    /// Event-triggered lightning bolt / electrostatic discharge (silent until triggered;
    /// fires main return stroke + optional dart-leader re-strikes + decaying plasma hiss).
    SingleBolt,
}

fn default_oversample_x4() -> OversampleFactor {
    OversampleFactor::X4
}

/// Init-time structural configuration for [`ElectricArc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ElectricArcConfig {
    /// Spark/discharge operating mode (`AcMains`, `HighVoltagePulse`, `SingleBolt`).
    pub arc_mode: ArcMode,
    /// Localized substep oversampling factor (`1`, `2`, `4`, `8`, or `"X1"`..`"X8"`, default `X4`).
    #[serde(default = "default_oversample_x4", with = "serde_oversample")]
    pub oversample_factor: OversampleFactor,
}

impl Default for ElectricArcConfig {
    fn default() -> Self {
        Self {
            arc_mode: ArcMode::HighVoltagePulse,
            oversample_factor: OversampleFactor::X4,
        }
    }
}

impl ElectricArcConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        Ok(())
    }
}

/// Runtime modulatable parameters for [`ElectricArc`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ElectricArcParams {
    /// Mean spark breakdown repetition rate in Hz (`0.5..=2000.0`, default `120.0`).
    pub pulse_rate_hz: f64,
    /// Breakdown voltage in kilovolts (`0.5..=5000.0`, default `30.0`).
    pub voltage_kv: f64,
    /// Electrode / air gap length in millimeters (`0.1..=5000.0`, default `15.0`).
    pub gap_mm: f64,
    /// Discharge regularity & arc stability (`0.0..=1.0`, default `0.7`).
    pub stability: f64,
    /// Nonlinear transformer / mains hum mix (`0.0..=1.0`, default `0.25`).
    pub hum_mix: f64,
    /// Calibrated acoustic pressure output scale in Pascals (`0.0..=100000.0`, default `50.0`).
    pub pressure_scale_pa: f64,
}

impl Default for ElectricArcParams {
    fn default() -> Self {
        Self {
            pulse_rate_hz: 120.0,
            voltage_kv: 30.0,
            gap_mm: 15.0,
            stability: 0.7,
            hum_mix: 0.25,
            pressure_scale_pa: 50.0,
        }
    }
}

impl ElectricArcParams {
    pub fn validate(&self) -> Result<(), DspError> {
        ELECTRIC_ARC_PARAMS[0].validate(self.pulse_rate_hz)?;
        ELECTRIC_ARC_PARAMS[1].validate(self.voltage_kv)?;
        ELECTRIC_ARC_PARAMS[2].validate(self.gap_mm)?;
        ELECTRIC_ARC_PARAMS[3].validate(self.stability)?;
        ELECTRIC_ARC_PARAMS[4].validate(self.hum_mix)?;
        ELECTRIC_ARC_PARAMS[5].validate(self.pressure_scale_pa)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`ElectricArc`].
pub static ELECTRIC_ARC_PARAMS: [ParamMeta; 6] = [
    ParamMeta {
        id: 0,
        name: "pulse_rate_hz",
        default: 120.0,
        min: 0.5,
        max: 2_000.0,
        unit: "Hz",
        description: "Plasma breakdown repetition rate (120 Hz = 60 Hz full-wave AC mains arc).",
    },
    ParamMeta {
        id: 1,
        name: "voltage_kv",
        default: 30.0,
        min: 0.5,
        max: 5_000.0,
        unit: "kV",
        description: "Discharge voltage scaling plasma snap energy, steepening drive, and ionized hiss brightness.",
    },
    ParamMeta {
        id: 2,
        name: "gap_mm",
        default: 15.0,
        min: 0.1,
        max: 5_000.0,
        unit: "mm",
        description: "Spark air-gap length controlling cylindrical shock snap duration and plasma channel decay.",
    },
    ParamMeta {
        id: 3,
        name: "stability",
        default: 0.7,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Arc stability (1.0 = steady periodic buzz; 0.0 = erratic sputtering breakdowns and re-strikes).",
    },
    ParamMeta {
        id: 4,
        name: "hum_mix",
        default: 0.25,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Mix level of nonlinear magnetically saturated mains/transformer hum.",
    },
    ParamMeta {
        id: 5,
        name: "pressure_scale_pa",
        default: 50.0,
        min: 0.0,
        max: 100_000.0,
        unit: "Pa",
        description: "Calibrated acoustic pressure output scale in Pascals.",
    },
];

static ELECTRIC_ARC_PORTS: [PortSpec; 2] = [
    PortSpec {
        name: "trigger",
        port_type: PortType::EventTrigger,
        direction: PortDirection::Input,
        domain: SignalDomain::Event,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

/// Static node descriptor for [`ElectricArc`].
pub static ELECTRIC_ARC_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "ElectricArc",
    category: NodeCategory::FluidsWindElectrical,
    summary: "Oversampled spark-gap plasma breakdown impulse train, band-limited air-snap pops, ionized hiss, and nonlinear transformer hum in calibrated Pascals.",
    ports: &ELECTRIC_ARC_PORTS,
};

/// Exact upsampler half-delay in substeps so event-triggered `SingleBolt` outputs exit the
/// downsampler aligned with `sample_offset + oversampler.latency_samples()`.
#[inline]
const fn upsample_delay_substeps(factor: OversampleFactor) -> u64 {
    match factor {
        OversampleFactor::X1 => 0,
        OversampleFactor::X2 => 47,
        OversampleFactor::X4 => 109,
        OversampleFactor::X8 => 233,
    }
}

/// Band-limited $C^2$ asymmetric cylindrical air-snap shock pop (zero DC integral).
#[derive(Clone, Copy, Debug, Default)]
struct SnapVoice {
    active: bool,
    age_substeps: u64,
    phase_offset_s: f64,
    amplitude: f64,
    duration_s: f64,
}

impl SnapVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            age_substeps: 0,
            phase_offset_s: 0.0,
            amplitude: 0.0,
            duration_s: 1.0e-4,
        }
    }

    #[inline]
    fn next_sample(&mut self, dt_sub: f64) -> f64 {
        if !self.active {
            return 0.0;
        }
        let t = (self.age_substeps as f64 + 0.5) * dt_sub + self.phase_offset_s;
        self.age_substeps += 1;
        if t >= self.duration_s {
            self.active = false;
            return 0.0;
        }
        // Smooth C^2 asymmetric cylindrical air-snap shock: derivative of u^3 * (1 - u)^6
        // normalized to +1.0 compression peak at u = 1/6, zero crossing at u = 1/3, and
        // gentler -0.70 rarefaction trough at u = 1/2 with exact zero DC integral.
        let u = t / self.duration_s;
        let one_minus_u = 1.0 - u;
        let om2 = one_minus_u * one_minus_u;
        let om5 = om2 * om2 * one_minus_u;
        const SNAP_NORM: f64 = 59.719_238_4; // 1.0 / (3 * (1/6)^2 * (5/6)^5 * (1/2))
        let val = self.amplitude * (SNAP_NORM * 3.0) * (u * u) * om5 * (1.0 - 3.0 * u);
        flush_denormal_f64(val)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PendingTrigger {
    active: bool,
    countdown_substeps: u64,
    velocity: f64,
    is_restrike: bool,
}

impl PendingTrigger {
    const fn inactive() -> Self {
        Self {
            active: false,
            countdown_substeps: 0,
            velocity: 0.0,
            is_restrike: false,
        }
    }
}

/// Inner oversampled plasma synthesis core (zero heap allocations in `step_substep`).
#[derive(Clone, Debug)]
struct ElectricArcCore {
    arc_mode: ArcMode,
    factor: OversampleFactor,
    base_rate: SampleRate,
    substep_rate: SampleRate,
    voices: Vec<SnapVoice>,
    pending: [PendingTrigger; MAX_PENDING_TRIGGERS],
    rng_seed: [u8; 32],
    rng: NodeRng,
    // Breakdown pulse oscillator & mains hum phase
    pulse_phase: f64,
    next_pulse_threshold: f64,
    ac_polarity_pos: bool,
    hum_phase: f64,
    // Ionized plasma channel envelope & dual-band hiss/crackle filters
    plasma_env: f64,
    plasma_decay_coeff: f64,
    hiss_bp: ZdfSvf,
    hiss_mid_bp: ZdfSvf,
    hiss_lp: ZdfSvf,
    // Parameter smoothers at substep rate
    rate_sm: OnePoleSmoother,
    hum_mix_sm: OnePoleSmoother,
    pressure_sm: OnePoleSmoother,
}

impl ElectricArcCore {
    fn new(arc_mode: ArcMode, factor: OversampleFactor) -> Self {
        let sr = SampleRate::HZ_48000;
        Self {
            arc_mode,
            factor,
            base_rate: sr,
            substep_rate: sr,
            voices: Vec::new(),
            pending: [PendingTrigger::inactive(); MAX_PENDING_TRIGGERS],
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            pulse_phase: 0.0,
            next_pulse_threshold: 1.0,
            ac_polarity_pos: true,
            hum_phase: 0.0,
            plasma_env: 0.0,
            plasma_decay_coeff: 0.999,
            hiss_bp: ZdfSvf::new(),
            hiss_mid_bp: ZdfSvf::new(),
            hiss_lp: ZdfSvf::new(),
            rate_sm: OnePoleSmoother::new(120.0, 5.0, sr),
            hum_mix_sm: OnePoleSmoother::new(0.25, 5.0, sr),
            pressure_sm: OnePoleSmoother::new(50.0, 5.0, sr),
        }
    }

    fn update_plasma_params(&mut self, params: &ElectricArcParams) {
        let dt_sub = self.substep_rate.inv_f64();
        let sr_base = self.base_rate.as_f64();

        // Larger gaps and higher voltages cool slightly slower -> fuller plasma sizzle tail
        // while staying bounded <= 95 ms so SingleBolt decays cleanly before 416 ms.
        let gap_ratio = clamp(params.gap_mm / 15.0, 0.05, 100.0);
        let volt_ratio = clamp(params.voltage_kv / 30.0, 0.05, 100.0);
        let decay_s = clamp(
            0.028 * pow(gap_ratio, 0.22) * pow(volt_ratio, 0.10),
            0.009,
            0.095,
        );
        self.plasma_decay_coeff = exp(-dt_sub / decay_s);

        // Dual-band ionized plasma hiss + warm mid-band air-channel crackle.
        let hiss_fc = clamp(
            3_600.0 * pow(volt_ratio, 0.10) / pow(gap_ratio, 0.14),
            1_100.0,
            sr_base * 0.34,
        );
        let mid_fc = clamp(
            1_150.0 * pow(volt_ratio, 0.08) / pow(gap_ratio, 0.16),
            350.0,
            sr_base * 0.22,
        );
        self.hiss_bp
            .set_params(SvfMode::BandPass, hiss_fc, 1.1, 0.0, self.substep_rate);
        self.hiss_mid_bp
            .set_params(SvfMode::BandPass, mid_fc, 1.0, 0.0, self.substep_rate);
        self.hiss_lp.set_params(
            SvfMode::LowPass,
            (sr_base * 0.22).min(8_800.0),
            0.707,
            0.0,
            self.substep_rate,
        );
    }

    fn schedule_trigger(&mut self, delay_substeps: u64, velocity: f64, is_restrike: bool) {
        for slot in self.pending.iter_mut() {
            if !slot.active {
                *slot = PendingTrigger {
                    active: true,
                    countdown_substeps: delay_substeps,
                    velocity,
                    is_restrike,
                };
                return;
            }
        }
        // Overwrite slot 0 if saturated (zero allocations).
        self.pending[0] = PendingTrigger {
            active: true,
            countdown_substeps: delay_substeps,
            velocity,
            is_restrike,
        };
    }

    fn spawn_snap(
        &mut self,
        velocity: f64,
        params: &ElectricArcParams,
        is_bolt: bool,
        phase_offset_s: f64,
    ) {
        if self.voices.is_empty() {
            return;
        }
        let vel = clamp(if velocity.is_finite() { velocity } else { 0.0 }, 0.0, 10.0);
        if vel <= 0.0 {
            return;
        }

        // Find inactive voice or steal oldest.
        let mut slot = 0usize;
        let mut oldest_age = 0u64;
        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                slot = idx;
                break;
            }
            if v.age_substeps >= oldest_age {
                oldest_age = v.age_substeps;
                slot = idx;
            }
        }

        // Air-snap duration scales with spark gap and voltage; lower-clamped relative to base rate
        // so even at X1 it stays smooth and at X4/X8 the downsampler removes upper harmonics.
        let min_dur = 4.0 * self.base_rate.inv_f64();
        let gap_scale = pow(clamp(params.gap_mm / 15.0, 0.01, 400.0), 0.30);
        let volt_scale = pow(clamp(params.voltage_kv / 30.0, 0.01, 200.0), 0.12);
        let dur_jitter = lerp(self.rng.next_range_f64(0.70, 1.35), 1.0, params.stability);
        let base_dur = if is_bolt { 0.24e-3 } else { 0.14e-3 };
        let duration_s = clamp(
            base_dur * gap_scale * volt_scale * dur_jitter,
            min_dur,
            6.0e-3,
        );

        // Energy scaling with voltage and gap (softly bounded so extreme 5000 kV stays well-behaved).
        let energy_scale = clamp(
            pow(params.voltage_kv / 30.0, 0.32) * pow(params.gap_mm / 15.0, 0.15),
            0.25,
            8.0,
        );
        let amp_jitter = lerp(self.rng.next_range_f64(0.45, 1.55), 1.0, params.stability);
        let polarity = if self.arc_mode == ArcMode::AcMains && !is_bolt {
            // Alternating-polarity AC half-cycle snaps with slight electrode asymmetry.
            self.ac_polarity_pos = !self.ac_polarity_pos;
            if self.ac_polarity_pos { 1.0 } else { -0.94 }
        } else {
            1.0
        };

        let amplitude =
            polarity * vel * energy_scale * amp_jitter * if is_bolt { 1.35 } else { 0.95 };
        self.voices[slot] = SnapVoice {
            active: true,
            age_substeps: 0,
            phase_offset_s: clamp(phase_offset_s, 0.0, self.substep_rate.inv_f64()),
            amplitude,
            duration_s,
        };

        // Re-excite ionized plasma channel envelope.
        let env_boost = clamp(vel * (if is_bolt { 1.0 } else { 0.55 }), 0.0, 2.5);
        self.plasma_env = (self.plasma_env + env_boost).min(2.5);
    }

    #[inline]
    fn step_substep(&mut self, params: &ElectricArcParams) -> f64 {
        let dt_sub = self.substep_rate.inv_f64();
        let rate_hz = self.rate_sm.next_sample();
        let hum_mix = self.hum_mix_sm.next_sample();
        let pressure_scale = self.pressure_sm.next_sample();

        // 1. Fire any PDC-aligned pending triggers (SingleBolt main stroke & dart-leader restrikes).
        for idx in 0..MAX_PENDING_TRIGGERS {
            if self.pending[idx].active {
                if self.pending[idx].countdown_substeps == 0 {
                    let trig = self.pending[idx];
                    self.pending[idx].active = false;
                    self.spawn_snap(trig.velocity, params, true, 0.0);

                    // For main SingleBolt strokes with lower stability, schedule 2..4 jagged
                    // dart-leader / branch re-strikes spanning ~4..55 ms (ferocious plasma tear).
                    if !trig.is_restrike
                        && self.arc_mode == ArcMode::SingleBolt
                        && params.stability < 0.95
                    {
                        let restrike_count = if params.stability < 0.35 {
                            4
                        } else if params.stability < 0.65 {
                            3
                        } else {
                            2
                        };
                        let mut accum_s = 0.0;
                        for r in 0..restrike_count {
                            accum_s += self.rng.next_range_f64(0.004, 0.017);
                            let delay_sub = (accum_s * self.substep_rate.as_f64()) as u64;
                            let r_vel = trig.velocity * (0.68 - 0.12 * (r as f64)).max(0.22);
                            self.schedule_trigger(delay_sub.max(1), r_vel, true);
                        }
                    }
                } else {
                    self.pending[idx].countdown_substeps -= 1;
                }
            }
        }

        // 2. Continuous plasma breakdown pulse train (AcMains & HighVoltagePulse).
        match self.arc_mode {
            ArcMode::AcMains => {
                self.pulse_phase += rate_hz * dt_sub;
                if self.pulse_phase >= self.next_pulse_threshold {
                    self.pulse_phase -= self.next_pulse_threshold;
                    let overshoot_s = self.pulse_phase / rate_hz.max(0.5);
                    let drop_prob = 0.25 * (1.0 - params.stability);
                    if self.rng.next_f64() >= drop_prob {
                        self.spawn_snap(1.0, params, false, overshoot_s);
                    }
                    let jitter = (1.0 - params.stability) * self.rng.next_range_f64(-0.18, 0.18);
                    self.next_pulse_threshold = clamp(1.0 + jitter, 0.5, 1.5);
                }
            }
            ArcMode::HighVoltagePulse => {
                self.pulse_phase += rate_hz * dt_sub;
                if self.pulse_phase >= self.next_pulse_threshold {
                    self.pulse_phase -= self.next_pulse_threshold;
                    let overshoot_s = self.pulse_phase / rate_hz.max(0.5);
                    let drop_prob = 0.35 * (1.0 - params.stability);
                    if self.rng.next_f64() >= drop_prob {
                        self.spawn_snap(1.0, params, false, overshoot_s);
                    }
                    // High stability -> tight periodic pulse train; low stability -> erratic spark-gap sputter.
                    let jitter_span = 0.65 * (1.0 - params.stability);
                    let jitter = self.rng.next_range_f64(-jitter_span, jitter_span);
                    self.next_pulse_threshold = clamp(1.0 + jitter, 0.20, 2.20);
                }
            }
            ArcMode::SingleBolt => {
                // Event-triggered only; strictly silent until triggered.
            }
        }

        // 3. Sum active band-limited air-snap voices.
        let mut snap_sum = 0.0f64;
        for voice in self.voices.iter_mut() {
            if voice.active {
                snap_sum += voice.next_sample(dt_sub);
            }
        }

        // Nonlinear plasma wave steepening inside the oversampler (voltage-driven soft saturation).
        let drive = 0.8 + 0.9 * clamp(pow(params.voltage_kv / 30.0, 0.25), 0.3, 2.5);
        let snap_shaped = tanh(drive * snap_sum) / tanh(drive);

        // 4. Dual-band ionized plasma hiss + mid-channel sizzle gated by decaying plasma envelope.
        let hiss = if self.plasma_env > 1.0e-12 {
            let white = self.rng.next_bipolar_f64();
            let hi = self.hiss_bp.process_sample(white);
            let mid = self.hiss_mid_bp.process_sample(white);
            let filtered = self.hiss_lp.process_sample(0.75 * hi + 0.55 * mid);
            // Compensate SVF bandwidth so hiss amplitude stays consistent across oversample factors.
            let os_norm = sqrt(self.factor.factor() as f64);
            // Smoothly tames broadband plasma sputter when stability approaches 1.0.
            let hiss_scale = lerp(0.32, 0.006, params.stability);
            filtered * hiss_scale * os_norm * self.plasma_env
        } else {
            let _ = self.hiss_bp.process_sample(0.0);
            let _ = self.hiss_mid_bp.process_sample(0.0);
            let _ = self.hiss_lp.process_sample(0.0);
            0.0
        };
        self.plasma_env = flush_denormal_f64(self.plasma_env * self.plasma_decay_coeff);

        // 5. Nonlinear transformer / mains hum (magnetostrictive core saturation inside oversampler).
        let hum = if hum_mix > 0.0 {
            let f_hum = clamp(0.5 * rate_hz, 20.0, 1_000.0);
            self.hum_phase += TAU * f_hum * dt_sub;
            if self.hum_phase >= TAU {
                self.hum_phase -= TAU;
            }
            let hum_gate = match self.arc_mode {
                ArcMode::AcMains => 1.0,
                ArcMode::HighVoltagePulse => 0.55 + 0.45 * clamp(self.plasma_env, 0.0, 1.0),
                ArcMode::SingleBolt => clamp(self.plasma_env, 0.0, 1.0),
            };
            if hum_gate > 1.0e-12 {
                let raw_flux = sin(self.hum_phase)
                    + 0.35 * sin(2.0 * self.hum_phase)
                    + 0.15 * sin(3.0 * self.hum_phase);
                // Asymmetric magnetic core saturation generates rich harmonics inside the oversampler.
                let sat = tanh(3.2 * raw_flux + 0.25) - tanh(0.25);
                0.42 * hum_mix * hum_gate * sat
            } else {
                0.0
            }
        } else {
            0.0
        };

        flush_denormal_f64(pressure_scale * (snap_shaped + hiss + hum))
    }
}

/// Oversampled spark-gap plasma arc generator (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct ElectricArc {
    config: ElectricArcConfig,
    params: ElectricArcParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    oversampler: Oversampler,
    zero_in: Vec<f32>,
    core: ElectricArcCore,
}

impl ElectricArc {
    /// Creates a new [`ElectricArc`] after validating `config` and `params`.
    pub fn new(config: ElectricArcConfig, params: ElectricArcParams) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            oversampler: Oversampler::new(config.oversample_factor, 0),
            zero_in: Vec::new(),
            core: ElectricArcCore::new(config.arc_mode, config.oversample_factor),
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &ELECTRIC_ARC_PARAMS
    }

    pub fn config(&self) -> &ElectricArcConfig {
        &self.config
    }

    pub fn params(&self) -> &ElectricArcParams {
        &self.params
    }
}

impl DspNode for ElectricArc {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &ELECTRIC_ARC_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        if ctx.max_block_size == 0 {
            return Err(DspError::InvalidConfig("max_block_size must be > 0"));
        }
        self.config.validate()?;
        self.params.validate()?;

        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.oversampler = Oversampler::new(self.config.oversample_factor, ctx.max_block_size);
        self.zero_in = vec![0.0f32; ctx.max_block_size];

        let factor = self.config.oversample_factor.factor() as u32;
        let sub_sr = SampleRate(ctx.sample_rate.as_u32().saturating_mul(factor));

        self.core.arc_mode = self.config.arc_mode;
        self.core.factor = self.config.oversample_factor;
        self.core.base_rate = ctx.sample_rate;
        self.core.substep_rate = sub_sr;
        self.core.voices = vec![SnapVoice::inactive(); MAX_SNAP_VOICES];
        self.core.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);

        self.core.rate_sm = OnePoleSmoother::new(self.params.pulse_rate_hz, 5.0, sub_sr);
        self.core.hum_mix_sm = OnePoleSmoother::new(self.params.hum_mix, 5.0, sub_sr);
        self.core.pressure_sm = OnePoleSmoother::new(self.params.pressure_scale_pa, 5.0, sub_sr);

        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.oversampler.reset();
        for v in self.core.voices.iter_mut() {
            *v = SnapVoice::inactive();
        }
        for p in self.core.pending.iter_mut() {
            *p = PendingTrigger::inactive();
        }
        self.core.rng = NodeRng::from_seed(self.core.rng_seed);
        self.core.pulse_phase = 0.0;
        self.core.next_pulse_threshold = 1.0;
        self.core.ac_polarity_pos = true;
        self.core.hum_phase = 0.0;
        self.core.plasma_env = 0.0;
        self.core.hiss_bp.reset();
        self.core.hiss_mid_bp.reset();
        self.core.hiss_lp.reset();
        self.core.rate_sm.reset(self.params.pulse_rate_hz);
        self.core.hum_mix_sm.reset(self.params.hum_mix);
        self.core.pressure_sm.reset(self.params.pressure_scale_pa);
        self.core.update_plasma_params(&self.params);
    }

    fn latency_samples(&self) -> usize {
        self.oversampler.latency_samples()
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if self.max_block_size > 0 && frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let out = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: ELECTRIC_ARC_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: ELECTRIC_ARC_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        // Schedule any incoming sample-accurate events into the substep loop, offset by the
        // upsampler's half-delay so the emitted spark exits aligned to latency_samples().
        let factor = self.config.oversample_factor.factor() as u64;
        let align_delay = upsample_delay_substeps(self.config.oversample_factor);
        for ev in ctx.events.iter() {
            if ev.sample_offset < frames {
                let vel = clamp(
                    if ev.payload.velocity.is_finite() {
                        ev.payload.velocity
                    } else {
                        0.0
                    },
                    0.0,
                    10.0,
                );
                if vel > 0.0 {
                    let sub_delay = (ev.sample_offset as u64) * factor + align_delay;
                    self.core.schedule_trigger(sub_delay, vel, false);
                }
            }
        }

        self.core.update_plasma_params(&self.params);

        let params = self.params;
        let core = &mut self.core;
        self.oversampler
            .process_block(&self.zero_in[..frames], &mut out[..frames], |sub_buf| {
                for s in sub_buf.iter_mut() {
                    *s = core.step_substep(&params);
                }
            });

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "pulse_rate_hz" => Some(0),
            "voltage_kv" => Some(1),
            "gap_mm" => Some(2),
            "stability" => Some(3),
            "hum_mix" => Some(4),
            "pressure_scale_pa" => Some(5),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = ELECTRIC_ARC_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown ElectricArc param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.pulse_rate_hz = valid;
                self.core.rate_sm.set_target(valid);
            }
            1 => self.params.voltage_kv = valid,
            2 => self.params.gap_mm = valid,
            3 => self.params.stability = valid,
            4 => {
                self.params.hum_mix = valid;
                self.core.hum_mix_sm.set_target(valid);
            }
            5 => {
                self.params.pressure_scale_pa = valid;
                self.core.pressure_sm.set_target(valid);
            }
            _ => return Err(DspError::UnknownParam("unknown ElectricArc param id")),
        }
        Ok(())
    }
}
