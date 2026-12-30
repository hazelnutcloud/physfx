//! Strictly causal, zero-allocation game-audio mastering chain (`GameFeelMaster`).
//!
//! Converts calibrated acoustic pressure buses (`PressurePa`) into normalized digital line level
//! (`LineDbfs` in `[-1.0, 1.0]`) through five strictly causal stages:
//! 1. Calibrated virtual microphone conversion (`Pa -> dBFS`) + oversampled asymmetric capsule
//!    soft-saturation (`Oversampler` per channel).
//! 2. Causal stereo-linked dual-envelope transient shaper.
//! 3. Causal transient-triggered pitch-swept sub-harmonic punch synthesizer.
//! 4. Causal 3-band complementary ZDF SVF multiband glue compressor (zero phase dispersion).
//! 5. Stereo-linked lookahead true-peak brickwall limiter enforcing `true_peak_dbtp`.
//!
//! Reports exact total algorithmic latency (`oversampler.latency_samples() + lookahead_samples`)
//! for automatic PDC alignment in `physfx-graph`. No offline LUFS pass exists inside this node.

use alloc::vec;
use alloc::vec::Vec;

use physfx_core::math::{
    PI, TAU, clamp, db_to_lin, exp, fabs, flush_denormal_f64, lin_to_db, round, sin, spl_to_pa,
    sqrt, tan, tanh,
};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DelayLine64, DspError, DspNode, NodeCategory, NodeDescriptor,
    OnePoleSmoother, OversampleFactor, Oversampler, PortDirection, PortSpec, PortType,
    PrepareContext, ProcessContext, SampleRate, SignalDomain, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, serde_oversample, validate_range};

/// Static port table for [`GameFeelMaster`].
pub const GAME_FEEL_MASTER_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Output,
        domain: SignalDomain::LineDbfs,
    },
];

/// Static descriptor for [`GameFeelMaster`].
pub const GAME_FEEL_MASTER_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "GameFeelMaster",
    category: NodeCategory::Mastering,
    summary: "Strictly causal Pa->dBFS virtual microphone, transient shaper, pitch-swept sub-punch, 3-band glue compressor, and lookahead true-peak limiter",
    ports: GAME_FEEL_MASTER_PORTS,
};

/// Parameter metadata table for [`GameFeelMaster`].
pub const GAME_FEEL_MASTER_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "mic_sensitivity_spl_db",
        default: 140.0,
        min: 60.0,
        max: 200.0,
        unit: "dB SPL",
        description: "Peak SPL in dB (re 20 uPa) mapping to 0 dBFS linear full scale",
    },
    ParamMeta {
        name: "mic_overload",
        default: 0.0,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Asymmetric virtual microphone capsule soft-saturation intensity",
    },
    ParamMeta {
        name: "transient_attack",
        default: 0.0,
        min: -1.0,
        max: 1.0,
        unit: "ratio",
        description: "Causal dual-envelope transient shaper attack boost (+) or softening (-)",
    },
    ParamMeta {
        name: "sub_punch_db",
        default: 0.0,
        min: 0.0,
        max: 18.0,
        unit: "dB",
        description: "Level of transient-triggered pitch-swept sub-harmonic punch layer",
    },
    ParamMeta {
        name: "sub_start_hz",
        default: 90.0,
        min: 30.0,
        max: 250.0,
        unit: "Hz",
        description: "Initial sweep frequency of sub-harmonic punch generator",
    },
    ParamMeta {
        name: "sub_end_hz",
        default: 40.0,
        min: 15.0,
        max: 150.0,
        unit: "Hz",
        description: "Asymptotic terminal frequency of sub-harmonic punch sweep",
    },
    ParamMeta {
        name: "sub_decay_ms",
        default: 75.0,
        min: 10.0,
        max: 500.0,
        unit: "ms",
        description: "Decay time constant of sub-harmonic punch burst",
    },
    ParamMeta {
        name: "true_peak_dbtp",
        default: -1.0,
        min: -24.0,
        max: 0.0,
        unit: "dBTP",
        description: "Brickwall true-peak output ceiling in dBTP",
    },
];

const PARAM_MIC_SENSITIVITY_SPL_DB: usize = 0;
const PARAM_MIC_OVERLOAD: usize = 1;
const PARAM_TRANSIENT_ATTACK: usize = 2;
const PARAM_SUB_PUNCH_DB: usize = 3;
const PARAM_SUB_START_HZ: usize = 4;
const PARAM_SUB_END_HZ: usize = 5;
const PARAM_SUB_DECAY_MS: usize = 6;
const PARAM_TRUE_PEAK_DBTP: usize = 7;

const LOOKAHEAD_MIN_MS: f64 = 0.0;
const LOOKAHEAD_MAX_MS: f64 = 10.0;

/// Init-time structural configuration for [`GameFeelMaster`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GameFeelMasterConfig {
    /// Oversampling factor for asymmetric capsule saturation (`1`, `2`, `4`, or `8`).
    #[serde(with = "serde_oversample")]
    pub oversample_factor: OversampleFactor,
    /// Limiter lookahead window in milliseconds (`0.0..=10.0`, default `2.0`).
    pub lookahead_ms: f64,
}

impl Default for GameFeelMasterConfig {
    fn default() -> Self {
        Self {
            oversample_factor: OversampleFactor::X4,
            lookahead_ms: 2.0,
        }
    }
}

/// Real-time modulatable parameters for [`GameFeelMaster`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GameFeelMasterParams {
    pub mic_sensitivity_spl_db: f64,
    pub mic_overload: f64,
    pub transient_attack: f64,
    pub sub_punch_db: f64,
    pub sub_start_hz: f64,
    pub sub_end_hz: f64,
    pub sub_decay_ms: f64,
    pub true_peak_dbtp: f64,
}

impl Default for GameFeelMasterParams {
    fn default() -> Self {
        Self {
            mic_sensitivity_spl_db: 140.0,
            mic_overload: 0.0,
            transient_attack: 0.0,
            sub_punch_db: 0.0,
            sub_start_hz: 90.0,
            sub_end_hz: 40.0,
            sub_decay_ms: 75.0,
            true_peak_dbtp: -1.0,
        }
    }
}

impl GameFeelMasterParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range(
            "mic_sensitivity_spl_db",
            self.mic_sensitivity_spl_db,
            60.0,
            200.0,
        )?;
        validate_range("mic_overload", self.mic_overload, 0.0, 1.0)?;
        validate_range("transient_attack", self.transient_attack, -1.0, 1.0)?;
        validate_range("sub_punch_db", self.sub_punch_db, 0.0, 18.0)?;
        validate_range("sub_start_hz", self.sub_start_hz, 30.0, 250.0)?;
        validate_range("sub_end_hz", self.sub_end_hz, 15.0, 150.0)?;
        validate_range("sub_decay_ms", self.sub_decay_ms, 10.0, 500.0)?;
        validate_range("true_peak_dbtp", self.true_peak_dbtp, -24.0, 0.0)?;
        Ok(())
    }
}

/// First-order high-pass DC blocker (~5 Hz) active only when capsule overload is engaged.
#[derive(Clone, Copy, Debug)]
struct DcBlocker {
    r: f64,
    x1: f64,
    y1: f64,
}

impl DcBlocker {
    const fn new() -> Self {
        Self {
            r: 0.999,
            x1: 0.0,
            y1: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sr: SampleRate) {
        self.r = exp(-TAU * 5.0 / sr.as_f64());
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = flush_denormal_f64(x - self.x1 + self.r * self.y1);
        self.x1 = flush_denormal_f64(x);
        self.y1 = y;
        y
    }
}

/// Complementary 3-band overdamped TPT ZDF SVF crossover (`low + mid + high == x` identically).
///
/// With `f1 = 180 Hz` and `f2 = 2800 Hz`, the real poles lie at `f1` and `f2`, producing
/// strictly passive non-resonant bands with exact zero-latency, zero-phase-dispersion sum.
#[derive(Clone, Copy, Debug)]
struct ThreeBandSvfSplitter {
    ic1eq: f64,
    ic2eq: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    k: f64,
}

impl ThreeBandSvfSplitter {
    const fn new() -> Self {
        Self {
            ic1eq: 0.0,
            ic2eq: 0.0,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            k: 4.0,
        }
    }

    fn prepare(&mut self, f_low_hz: f64, f_high_hz: f64, sr: SampleRate) {
        let fs = sr.as_f64();
        let f1 = clamp(f_low_hz, 20.0, fs * 0.2);
        let f2 = clamp(f_high_hz, f1 * 2.0, fs * 0.45);
        let fc = sqrt(f1 * f2);
        let r = sqrt(f2 / f1);
        let k = r + 1.0 / r;
        let g = tan(PI * fc / fs);
        self.k = k;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.reset();
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    #[inline]
    fn split(&mut self, v0: f64) -> (f64, f64, f64) {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal_f64(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal_f64(2.0 * v2 - self.ic2eq);
        let low = v2;
        let mid = self.k * v1;
        let high = v0 - mid - low;
        (low, mid, high)
    }
}

/// Stereo-linked soft-knee feed-forward band glue compressor.
#[derive(Clone, Copy, Debug)]
struct BandGlueCompressor {
    threshold_db: f64,
    knee_db: f64,
    ratio: f64,
    attack_coeff: f64,
    release_coeff: f64,
    env: f64,
}

impl BandGlueCompressor {
    const fn new(threshold_db: f64, knee_db: f64, ratio: f64) -> Self {
        Self {
            threshold_db,
            knee_db,
            ratio,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            env: 0.0,
        }
    }

    fn prepare(&mut self, attack_ms: f64, release_ms: f64, sr: SampleRate) {
        let fs = sr.as_f64();
        self.attack_coeff = exp(-1.0 / ((attack_ms * 0.001) * fs).max(1.0));
        self.release_coeff = exp(-1.0 / ((release_ms * 0.001) * fs).max(1.0));
        self.env = 0.0;
    }

    fn reset(&mut self) {
        self.env = 0.0;
    }

    /// Computes stereo-linked linear gain `<= 1.0` for this band.
    /// Signals strictly below `threshold_db - knee_db / 2` receive exact `1.0` unity gain.
    #[inline]
    fn compute_gain(&mut self, l: f64, r: f64) -> f64 {
        let det = fabs(l).max(fabs(r));
        let coeff = if det > self.env {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.env = flush_denormal_f64(det + coeff * (self.env - det));

        let env_db = lin_to_db(self.env);
        let half_knee = 0.5 * self.knee_db;
        let over = env_db - self.threshold_db;
        if over <= -half_knee {
            return 1.0;
        }
        let inv_slope = 1.0 - 1.0 / self.ratio;
        let gr_db = if over < half_knee {
            let x = over + half_knee;
            -inv_slope * (x * x) / (2.0 * self.knee_db)
        } else {
            -inv_slope * over
        };
        db_to_lin(gr_db)
    }
}

/// Fixed-capacity zero-allocation monotonic sliding-window minimum deque.
#[derive(Clone, Debug)]
struct SlidingMinDeque {
    buf: Vec<(u64, f64)>,
    mask: usize,
    head: usize,
    tail: usize,
    window: u64,
}

impl SlidingMinDeque {
    fn new(window_len: usize) -> Self {
        let cap = (window_len + 4).next_power_of_two().max(8);
        Self {
            buf: vec![(0, 1.0); cap],
            mask: cap - 1,
            head: 0,
            tail: 0,
            window: window_len.max(1) as u64,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.tail = 0;
    }

    #[inline]
    fn push_and_min(&mut self, index: u64, val: f64) -> f64 {
        // Evict entries >= val from back so deque stays strictly increasing.
        while self.tail != self.head {
            let back_idx = self.tail.wrapping_sub(1) & self.mask;
            if self.buf[back_idx].1 >= val {
                self.tail = back_idx;
            } else {
                break;
            }
        }
        self.buf[self.tail] = (index, val);
        self.tail = (self.tail + 1) & self.mask;

        // Evict expired entries from front.
        let min_valid = index.saturating_sub(self.window - 1);
        while self.head != self.tail && self.buf[self.head].0 < min_valid {
            self.head = (self.head + 1) & self.mask;
        }
        self.buf[self.head].1
    }
}

/// Estimates 4x oversampled inter-sample true peak over a 4-sample history `[x[n-3]..=x[n]]`.
///
/// Uses normalized 4-tap windowed-sinc polyphase kernels at `t = 0.25, 0.50, 0.75` plus
/// the instantaneous sample `|x[n]|`, providing a conservative true-peak bound with zero alloc.
#[inline]
fn estimate_true_peak_4x(h: &[f64; 4]) -> f64 {
    let x0 = h[0];
    let x1 = h[1];
    let x2 = h[2];
    let x3 = h[3];

    let inst = fabs(x3).max(fabs(x2));
    // Quarter-sample (t = 0.25 between x1 and x2), midpoint (t = 0.50), three-quarter (t = 0.75).
    let p25 = fabs(-0.08 * x0 + 0.87 * x1 + 0.28 * x2 - 0.07 * x3);
    let p50 = fabs(-0.14 * x0 + 0.64 * x1 + 0.64 * x2 - 0.14 * x3);
    let p75 = fabs(-0.07 * x0 + 0.28 * x1 + 0.87 * x2 - 0.08 * x3);
    inst.max(p25).max(p50).max(p75)
}

/// Asymmetric capsule soft-saturator with exact unity small-signal slope and zero DC offset at 0.
#[inline]
fn asymmetric_capsule_saturate(u: f64, overload: f64) -> f64 {
    if overload <= 1.0e-9 {
        return u;
    }
    let s = 1.15 * overload;
    let b = 0.24 * overload;
    let tb = tanh(b);
    let sech2 = (1.0 - tb * tb).max(1.0e-6);
    (tanh(s * u + b) - tb) / (s * sech2)
}

/// Strictly causal, zero-allocation `GameFeelMaster` DSP node.
#[derive(Clone, Debug)]
pub struct GameFeelMaster {
    config: GameFeelMasterConfig,
    params: GameFeelMasterParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    lookahead_samples: usize,

    // Stage (a): Pa -> dBFS + oversampled asymmetric capsule saturation
    oversampler_l: Oversampler,
    oversampler_r: Oversampler,
    inv_ref_pa_l: OnePoleSmoother,
    inv_ref_pa_r: OnePoleSmoother,
    overload_l: OnePoleSmoother,
    overload_r: OnePoleSmoother,
    dc_block_l: DcBlocker,
    dc_block_r: DcBlocker,
    stage_l: Vec<f32>,
    stage_r: Vec<f32>,

    // Stage (b): Causal transient shaper
    transient_attack_smooth: OnePoleSmoother,
    trans_fast_env: f64,
    trans_slow_env: f64,
    trans_fast_att: f64,
    trans_fast_rel: f64,
    trans_slow_att: f64,
    trans_slow_rel: f64,

    // Stage (c): Causal transient-triggered pitch-swept sub-harmonic punch generator
    sub_punch_smooth: OnePoleSmoother,
    sub_start_smooth: OnePoleSmoother,
    sub_end_smooth: OnePoleSmoother,
    sub_decay_smooth: OnePoleSmoother,
    sub_det_fast: f64,
    sub_det_slow: f64,
    sub_det_fast_att: f64,
    sub_det_fast_rel: f64,
    sub_det_slow_att: f64,
    sub_det_slow_rel: f64,
    sub_active: bool,
    sub_time_s: f64,
    sub_phase: f64,
    sub_trigger_level: f64,
    sub_cooldown_samples: usize,

    // Stage (d): Causal 3-band complementary ZDF SVF multiband glue compressor
    splitter_l: ThreeBandSvfSplitter,
    splitter_r: ThreeBandSvfSplitter,
    comp_low: BandGlueCompressor,
    comp_mid: BandGlueCompressor,
    comp_high: BandGlueCompressor,

    // Stage (e): Stereo-linked lookahead true-peak brickwall limiter
    ceiling_smooth: OnePoleSmoother,
    delay_l: DelayLine64,
    delay_r: DelayLine64,
    tp_hist_l: [f64; 4],
    tp_hist_r: [f64; 4],
    min_deque: SlidingMinDeque,
    lim_sample_idx: u64,
    lim_rel_env: f64,
    lim_rel_coeff: f64,
    avg_ring: Vec<f64>,
    avg_pos: usize,
    avg_sum: f64,
}

impl GameFeelMaster {
    /// Constructs and validates a new [`GameFeelMaster`] node.
    pub fn new(
        config: GameFeelMasterConfig,
        params: GameFeelMasterParams,
    ) -> Result<Self, DspError> {
        if !config.lookahead_ms.is_finite()
            || config.lookahead_ms < LOOKAHEAD_MIN_MS
            || config.lookahead_ms > LOOKAHEAD_MAX_MS
        {
            return Err(DspError::InvalidConfig(
                "lookahead_ms must be finite and within 0.0..=10.0",
            ));
        }
        params.validate()?;

        let sr = SampleRate::HZ_48000;
        let lookahead_samples = round((config.lookahead_ms * 0.001) * sr.as_f64()) as usize;
        let inv_ref = 1.0 / spl_to_pa(params.mic_sensitivity_spl_db);
        let ceiling_lin = db_to_lin(params.true_peak_dbtp - 0.05);

        let mut node = Self {
            oversampler_l: Oversampler::new(config.oversample_factor, 0),
            oversampler_r: Oversampler::new(config.oversample_factor, 0),
            inv_ref_pa_l: OnePoleSmoother::new(inv_ref, 2.0, sr),
            inv_ref_pa_r: OnePoleSmoother::new(inv_ref, 2.0, sr),
            overload_l: OnePoleSmoother::new(params.mic_overload, 2.0, sr),
            overload_r: OnePoleSmoother::new(params.mic_overload, 2.0, sr),
            dc_block_l: DcBlocker::new(),
            dc_block_r: DcBlocker::new(),
            stage_l: Vec::new(),
            stage_r: Vec::new(),

            transient_attack_smooth: OnePoleSmoother::new(params.transient_attack, 2.0, sr),
            trans_fast_env: 0.0,
            trans_slow_env: 0.0,
            trans_fast_att: 0.0,
            trans_fast_rel: 0.0,
            trans_slow_att: 0.0,
            trans_slow_rel: 0.0,

            sub_punch_smooth: OnePoleSmoother::new(params.sub_punch_db, 2.0, sr),
            sub_start_smooth: OnePoleSmoother::new(params.sub_start_hz, 2.0, sr),
            sub_end_smooth: OnePoleSmoother::new(params.sub_end_hz, 2.0, sr),
            sub_decay_smooth: OnePoleSmoother::new(params.sub_decay_ms, 2.0, sr),
            sub_det_fast: 0.0,
            sub_det_slow: 0.0,
            sub_det_fast_att: 0.0,
            sub_det_fast_rel: 0.0,
            sub_det_slow_att: 0.0,
            sub_det_slow_rel: 0.0,
            sub_active: false,
            sub_time_s: 0.0,
            sub_phase: 0.0,
            sub_trigger_level: 0.0,
            sub_cooldown_samples: 0,

            splitter_l: ThreeBandSvfSplitter::new(),
            splitter_r: ThreeBandSvfSplitter::new(),
            comp_low: BandGlueCompressor::new(-3.0, 4.0, 2.5),
            comp_mid: BandGlueCompressor::new(-3.0, 4.0, 2.5),
            comp_high: BandGlueCompressor::new(-3.0, 4.0, 3.0),

            ceiling_smooth: OnePoleSmoother::new(ceiling_lin, 2.0, sr),
            delay_l: DelayLine64::new(lookahead_samples),
            delay_r: DelayLine64::new(lookahead_samples),
            tp_hist_l: [0.0; 4],
            tp_hist_r: [0.0; 4],
            min_deque: SlidingMinDeque::new(lookahead_samples + 1),
            lim_sample_idx: 0,
            lim_rel_env: 1.0,
            lim_rel_coeff: 0.0,
            avg_ring: vec![1.0; lookahead_samples.saturating_sub(2).max(1)],
            avg_pos: 0,
            avg_sum: lookahead_samples.saturating_sub(2).max(1) as f64,

            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            lookahead_samples,
        };
        node.configure_rates(sr);
        Ok(node)
    }

    pub fn config(&self) -> &GameFeelMasterConfig {
        &self.config
    }

    pub fn params(&self) -> &GameFeelMasterParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        GAME_FEEL_MASTER_PARAMS
    }

    fn configure_rates(&mut self, sr: SampleRate) {
        let fs = sr.as_f64();
        let os_sr = SampleRate(sr.as_u32() * (self.config.oversample_factor.factor() as u32));

        self.inv_ref_pa_l.set_time_ms(2.0, os_sr);
        self.inv_ref_pa_r.set_time_ms(2.0, os_sr);
        self.overload_l.set_time_ms(2.0, os_sr);
        self.overload_r.set_time_ms(2.0, os_sr);
        self.dc_block_l.set_sample_rate(sr);
        self.dc_block_r.set_sample_rate(sr);

        self.transient_attack_smooth.set_time_ms(2.0, sr);
        self.trans_fast_att = exp(-1.0 / (0.0005 * fs).max(1.0));
        self.trans_fast_rel = exp(-1.0 / (0.015 * fs).max(1.0));
        self.trans_slow_att = exp(-1.0 / (0.012 * fs).max(1.0));
        self.trans_slow_rel = exp(-1.0 / (0.080 * fs).max(1.0));

        self.sub_punch_smooth.set_time_ms(2.0, sr);
        self.sub_start_smooth.set_time_ms(2.0, sr);
        self.sub_end_smooth.set_time_ms(2.0, sr);
        self.sub_decay_smooth.set_time_ms(2.0, sr);
        self.sub_det_fast_att = exp(-1.0 / (0.0003 * fs).max(1.0));
        self.sub_det_fast_rel = exp(-1.0 / (0.008 * fs).max(1.0));
        self.sub_det_slow_att = exp(-1.0 / (0.015 * fs).max(1.0));
        self.sub_det_slow_rel = exp(-1.0 / (0.120 * fs).max(1.0));

        self.splitter_l.prepare(180.0, 2800.0, sr);
        self.splitter_r.prepare(180.0, 2800.0, sr);
        self.comp_low.prepare(15.0, 120.0, sr);
        self.comp_mid.prepare(8.0, 80.0, sr);
        self.comp_high.prepare(3.0, 50.0, sr);

        self.ceiling_smooth.set_time_ms(2.0, sr);
        self.lim_rel_coeff = exp(-1.0 / (0.050 * fs).max(1.0));
    }

    fn snap_smoothers(&mut self) {
        let inv_ref = 1.0 / spl_to_pa(self.params.mic_sensitivity_spl_db);
        let ceiling_lin = db_to_lin(self.params.true_peak_dbtp - 0.05);
        self.inv_ref_pa_l.reset(inv_ref);
        self.inv_ref_pa_r.reset(inv_ref);
        self.overload_l.reset(self.params.mic_overload);
        self.overload_r.reset(self.params.mic_overload);
        self.transient_attack_smooth
            .reset(self.params.transient_attack);
        self.sub_punch_smooth.reset(self.params.sub_punch_db);
        self.sub_start_smooth.reset(self.params.sub_start_hz);
        self.sub_end_smooth.reset(self.params.sub_end_hz);
        self.sub_decay_smooth.reset(self.params.sub_decay_ms);
        self.ceiling_smooth.reset(ceiling_lin);
    }
}

impl DspNode for GameFeelMaster {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &GAME_FEEL_MASTER_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.lookahead_samples =
            round((self.config.lookahead_ms * 0.001) * ctx.sample_rate.as_f64()) as usize;

        self.oversampler_l = Oversampler::new(self.config.oversample_factor, ctx.max_block_size);
        self.oversampler_r = Oversampler::new(self.config.oversample_factor, ctx.max_block_size);
        self.stage_l = vec![0.0f32; ctx.max_block_size];
        self.stage_r = vec![0.0f32; ctx.max_block_size];

        self.delay_l = DelayLine64::new(self.lookahead_samples);
        self.delay_r = DelayLine64::new(self.lookahead_samples);
        self.min_deque = SlidingMinDeque::new(self.lookahead_samples + 1);
        let smooth_len = self.lookahead_samples.saturating_sub(2).max(1);
        self.avg_ring = vec![1.0; smooth_len];
        self.avg_pos = 0;
        self.avg_sum = smooth_len as f64;

        self.configure_rates(ctx.sample_rate);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.oversampler_l.reset();
        self.oversampler_r.reset();
        self.dc_block_l.reset();
        self.dc_block_r.reset();
        self.stage_l.fill(0.0);
        self.stage_r.fill(0.0);

        self.trans_fast_env = 0.0;
        self.trans_slow_env = 0.0;

        self.sub_det_fast = 0.0;
        self.sub_det_slow = 0.0;
        self.sub_active = false;
        self.sub_time_s = 0.0;
        self.sub_phase = 0.0;
        self.sub_trigger_level = 0.0;
        self.sub_cooldown_samples = 0;

        self.splitter_l.reset();
        self.splitter_r.reset();
        self.comp_low.reset();
        self.comp_mid.reset();
        self.comp_high.reset();

        self.delay_l.reset();
        self.delay_r.reset();
        self.tp_hist_l = [0.0; 4];
        self.tp_hist_r = [0.0; 4];
        self.min_deque.reset();
        self.lim_sample_idx = 0;
        self.lim_rel_env = 1.0;
        self.avg_ring.fill(1.0);
        self.avg_pos = 0;
        self.avg_sum = self.avg_ring.len() as f64;

        self.snap_smoothers();
    }

    fn latency_samples(&self) -> usize {
        self.oversampler_l.latency_samples() + self.lookahead_samples
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let (in_l, in_r) =
            ctx.audio_in
                .first()
                .and_then(AudioSlice::as_stereo)
                .ok_or(DspError::PortMismatch {
                    node: GAME_FEEL_MASTER_DESCRIPTOR.type_name,
                })?;
        let (out_l, out_r) = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_stereo_mut)
            .ok_or(DspError::PortMismatch {
                node: GAME_FEEL_MASTER_DESCRIPTOR.type_name,
            })?;
        if in_l.len() < frames
            || in_r.len() < frames
            || out_l.len() < frames
            || out_r.len() < frames
        {
            return Err(DspError::PortMismatch {
                node: GAME_FEEL_MASTER_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        // Stage (a): Pa -> dBFS calibration + oversampled asymmetric capsule saturation.
        let inv_ref_l = &mut self.inv_ref_pa_l;
        let ov_l = &mut self.overload_l;
        self.oversampler_l
            .process_block(&in_l[..frames], &mut self.stage_l[..frames], |buf| {
                for s in buf.iter_mut() {
                    let u = *s * inv_ref_l.next_sample();
                    let ov = ov_l.next_sample();
                    *s = asymmetric_capsule_saturate(u, ov);
                }
            });

        let inv_ref_r = &mut self.inv_ref_pa_r;
        let ov_r = &mut self.overload_r;
        self.oversampler_r
            .process_block(&in_r[..frames], &mut self.stage_r[..frames], |buf| {
                for s in buf.iter_mut() {
                    let u = *s * inv_ref_r.next_sample();
                    let ov = ov_r.next_sample();
                    *s = asymmetric_capsule_saturate(u, ov);
                }
            });

        let dt = self.sample_rate.inv_f64();
        let cooldown_reset = (0.015 * self.sample_rate.as_f64()) as usize;
        let apply_dc_block =
            self.params.mic_overload > 1.0e-9 || self.overload_l.current() > 1.0e-9;
        let avg_len = self.avg_ring.len();
        let inv_avg_len = 1.0 / (avg_len as f64);

        for i in 0..frames {
            let mut l = self.stage_l[i] as f64;
            let mut r = self.stage_r[i] as f64;
            if apply_dc_block {
                l = self.dc_block_l.process(l);
                r = self.dc_block_r.process(r);
            }

            // Stage (b): Causal stereo-linked dual-envelope transient shaper.
            let trans_amt = self.transient_attack_smooth.next_sample();
            let det = fabs(l).max(fabs(r));
            let cf_fast = if det > self.trans_fast_env {
                self.trans_fast_att
            } else {
                self.trans_fast_rel
            };
            self.trans_fast_env = flush_denormal_f64(det + cf_fast * (self.trans_fast_env - det));
            let cf_slow = if det > self.trans_slow_env {
                self.trans_slow_att
            } else {
                self.trans_slow_rel
            };
            self.trans_slow_env = flush_denormal_f64(det + cf_slow * (self.trans_slow_env - det));

            if fabs(trans_amt) > 1.0e-9 {
                let fast_db = lin_to_db(self.trans_fast_env + 1.0e-9);
                let slow_db = lin_to_db(self.trans_slow_env + 1.0e-9);
                let excess_db = clamp(fast_db - slow_db, 0.0, 18.0);
                let gain = db_to_lin(trans_amt * excess_db * 0.65);
                l *= gain;
                r *= gain;
            }

            // Stage (c): Causal transient-triggered pitch-swept sub-harmonic punch generator.
            let sub_db = self.sub_punch_smooth.next_sample();
            let sub_start = self.sub_start_smooth.next_sample();
            let sub_end = self.sub_end_smooth.next_sample();
            let sub_decay_ms = self.sub_decay_smooth.next_sample();

            let post_det = fabs(l).max(fabs(r));
            let sf_coeff = if post_det > self.sub_det_fast {
                self.sub_det_fast_att
            } else {
                self.sub_det_fast_rel
            };
            self.sub_det_fast =
                flush_denormal_f64(post_det + sf_coeff * (self.sub_det_fast - post_det));
            let ss_coeff = if post_det > self.sub_det_slow {
                self.sub_det_slow_att
            } else {
                self.sub_det_slow_rel
            };
            self.sub_det_slow =
                flush_denormal_f64(post_det + ss_coeff * (self.sub_det_slow - post_det));

            if self.sub_cooldown_samples > 0 {
                self.sub_cooldown_samples -= 1;
            }

            if sub_db > 1.0e-6 {
                let transient_ratio = self.sub_det_fast > (1.8 * self.sub_det_slow + 0.015);
                let strong_enough = self.sub_det_fast > 0.02;

                if strong_enough && transient_ratio && self.sub_cooldown_samples == 0 {
                    self.sub_active = true;
                    self.sub_time_s = 0.0;
                    self.sub_phase = 0.0;
                    self.sub_trigger_level = clamp(post_det.max(self.sub_det_fast), 0.02, 1.0);
                    self.sub_cooldown_samples = cooldown_reset;
                } else if self.sub_active && self.sub_time_s < 0.005 {
                    let peak_now = clamp(post_det, 0.02, 1.0);
                    if peak_now > self.sub_trigger_level {
                        self.sub_trigger_level = peak_now;
                    }
                }

                if self.sub_active {
                    let tau = (sub_decay_ms * 0.001).max(0.010);
                    let freq =
                        sub_end + (sub_start - sub_end) * exp(-self.sub_time_s / (0.25 * tau));
                    let attack_ramp = (self.sub_time_s / 0.002).min(1.0);
                    let decay_env = exp(-3.6 * self.sub_time_s / tau);
                    let env = attack_ramp * decay_env;
                    if decay_env < 1.0e-5 {
                        self.sub_active = false;
                    } else {
                        let sub_amp = 0.19 * (db_to_lin(sub_db) - 1.0) * self.sub_trigger_level;
                        let warm2 = 0.16 * exp(-6.5 * self.sub_time_s / tau);
                        let wave = sin(self.sub_phase) + warm2 * sin(2.0 * self.sub_phase);
                        let sub_sample = wave * env * sub_amp;
                        l += sub_sample;
                        r += sub_sample;

                        self.sub_phase += TAU * freq * dt;
                        if self.sub_phase >= TAU {
                            self.sub_phase -= TAU;
                        }
                        self.sub_time_s += dt;
                    }
                }
            } else {
                self.sub_active = false;
            }

            // Stage (d): Causal 3-band complementary ZDF SVF multiband glue compressor.
            let (lo_l, mid_l, hi_l) = self.splitter_l.split(l);
            let (lo_r, mid_r, hi_r) = self.splitter_r.split(r);
            let g_lo = self.comp_low.compute_gain(lo_l, lo_r);
            let g_mid = self.comp_mid.compute_gain(mid_l, mid_r);
            let g_hi = self.comp_high.compute_gain(hi_l, hi_r);
            let gl_l = lo_l * g_lo + mid_l * g_mid + hi_l * g_hi;
            let gl_r = lo_r * g_lo + mid_r * g_mid + hi_r * g_hi;

            // Stage (e): Stereo-linked lookahead true-peak brickwall limiter.
            let ceiling = self.ceiling_smooth.next_sample();
            self.delay_l.push(gl_l);
            self.delay_r.push(gl_r);

            self.tp_hist_l[0] = self.tp_hist_l[1];
            self.tp_hist_l[1] = self.tp_hist_l[2];
            self.tp_hist_l[2] = self.tp_hist_l[3];
            self.tp_hist_l[3] = gl_l;

            self.tp_hist_r[0] = self.tp_hist_r[1];
            self.tp_hist_r[1] = self.tp_hist_r[2];
            self.tp_hist_r[2] = self.tp_hist_r[3];
            self.tp_hist_r[3] = gl_r;

            let tp_l = estimate_true_peak_4x(&self.tp_hist_l);
            let tp_r = estimate_true_peak_4x(&self.tp_hist_r);
            let peak_det = tp_l.max(tp_r);

            let g_req = if peak_det > ceiling {
                ceiling / peak_det
            } else {
                1.0
            };

            let g_min = self.min_deque.push_and_min(self.lim_sample_idx, g_req);
            self.lim_sample_idx += 1;

            // Instant drop to g_min, smooth exponential release back toward 1.0.
            if g_min < self.lim_rel_env {
                self.lim_rel_env = g_min;
            } else {
                self.lim_rel_env =
                    flush_denormal_f64(g_min + self.lim_rel_coeff * (self.lim_rel_env - g_min));
                if self.lim_rel_env > g_min {
                    self.lim_rel_env = g_min;
                }
            }

            // Boxcar attack smoother over smooth_len samples guarantees zero overshoot at exit.
            let old = self.avg_ring[self.avg_pos];
            self.avg_ring[self.avg_pos] = self.lim_rel_env;
            self.avg_pos += 1;
            if self.avg_pos >= avg_len {
                self.avg_pos = 0;
            }
            self.avg_sum += self.lim_rel_env - old;
            let mut g_final = clamp(self.avg_sum * inv_avg_len, 0.0, 1.0);

            let del_l = self.delay_l.read_int(self.lookahead_samples);
            let del_r = self.delay_r.read_int(self.lookahead_samples);

            // Final hard-ceiling safety guard (protects against any 1-ULP rounding).
            let del_peak = fabs(del_l).max(fabs(del_r));
            if del_peak * g_final > ceiling {
                g_final = ceiling / del_peak;
            }

            out_l[i] = (del_l * g_final) as f32;
            out_r[i] = (del_r * g_final) as f32;
        }

        // Recompute running sum once per block to prevent floating-point drift over long renders.
        let mut exact_sum = 0.0;
        for &v in &self.avg_ring {
            exact_sum += v;
        }
        self.avg_sum = exact_sum;

        if let Err(sample_offset) = validate_block_finite(&out_l[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        if let Err(sample_offset) = validate_block_finite(&out_r[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "mic_sensitivity_spl_db" => Some(PARAM_MIC_SENSITIVITY_SPL_DB),
            "mic_overload" => Some(PARAM_MIC_OVERLOAD),
            "transient_attack" => Some(PARAM_TRANSIENT_ATTACK),
            "sub_punch_db" => Some(PARAM_SUB_PUNCH_DB),
            "sub_start_hz" => Some(PARAM_SUB_START_HZ),
            "sub_end_hz" => Some(PARAM_SUB_END_HZ),
            "sub_decay_ms" => Some(PARAM_SUB_DECAY_MS),
            "true_peak_dbtp" => Some(PARAM_TRUE_PEAK_DBTP),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_MIC_SENSITIVITY_SPL_DB => {
                let v = validate_range("mic_sensitivity_spl_db", value, 60.0, 200.0)?;
                self.params.mic_sensitivity_spl_db = v;
                let inv_ref = 1.0 / spl_to_pa(v);
                self.inv_ref_pa_l.set_target(inv_ref);
                self.inv_ref_pa_r.set_target(inv_ref);
                Ok(())
            }
            PARAM_MIC_OVERLOAD => {
                let v = validate_range("mic_overload", value, 0.0, 1.0)?;
                self.params.mic_overload = v;
                self.overload_l.set_target(v);
                self.overload_r.set_target(v);
                Ok(())
            }
            PARAM_TRANSIENT_ATTACK => {
                let v = validate_range("transient_attack", value, -1.0, 1.0)?;
                self.params.transient_attack = v;
                self.transient_attack_smooth.set_target(v);
                Ok(())
            }
            PARAM_SUB_PUNCH_DB => {
                let v = validate_range("sub_punch_db", value, 0.0, 18.0)?;
                self.params.sub_punch_db = v;
                self.sub_punch_smooth.set_target(v);
                Ok(())
            }
            PARAM_SUB_START_HZ => {
                let v = validate_range("sub_start_hz", value, 30.0, 250.0)?;
                self.params.sub_start_hz = v;
                self.sub_start_smooth.set_target(v);
                Ok(())
            }
            PARAM_SUB_END_HZ => {
                let v = validate_range("sub_end_hz", value, 15.0, 150.0)?;
                self.params.sub_end_hz = v;
                self.sub_end_smooth.set_target(v);
                Ok(())
            }
            PARAM_SUB_DECAY_MS => {
                let v = validate_range("sub_decay_ms", value, 10.0, 500.0)?;
                self.params.sub_decay_ms = v;
                self.sub_decay_smooth.set_target(v);
                Ok(())
            }
            PARAM_TRUE_PEAK_DBTP => {
                let v = validate_range("true_peak_dbtp", value, -24.0, 0.0)?;
                self.params.true_peak_dbtp = v;
                self.ceiling_smooth.set_target(db_to_lin(v - 0.05));
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown GameFeelMaster param id")),
        }
    }
}
