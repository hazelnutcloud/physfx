//! Dual-mode stereo acoustic space reverberator (`AcousticSpace`).
//!
//! Supports two physically grounded spatialization modes on calibrated `PressurePa` buses:
//! 1. `IndoorShoebox`: 1st- and 2nd-order image-source stereo early reflections derived from
//!    `room_dimensions_m` paired with a modulated, strictly passive 8-channel unitary
//!    Walsh-Hadamard Feedback Delay Network (FDN) with prime delay lengths and Jot
//!    frequency-dependent wall absorption damping.
//! 2. `OutdoorTerrain`: sparse deterministic stereo velvet-noise terrain reflector taps tailored
//!    by `terrain_preset` (`open_valley`, `forest`, `urban_canyon`, `mountain`) paired with an
//!    air-absorbed diffuse horizon FDN tail.
//!
//! Both modes guarantee strict passivity ($|H_{\text{loop}}(e^{j\omega})| \le 0.9995 < 1$),
//! software subnormal flushing (`flush_denormal_f64`), zero heap allocations in `process()`,
//! and genuine stereo decorrelation (`L != R`).

use physfx_core::math::{
    PI, TAU, ceil, clamp, cos, fabs, flush_denormal_f64, pow, round, sin, speed_of_sound_mps, sqrt,
    tan,
};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DelayLine64, DspError, DspNode, NodeCategory, NodeDescriptor,
    NodeRng, OnePoleSmoother, PortDirection, PortSpec, PortType, PrepareContext, ProcessContext,
    SampleRate, SignalDomain, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, validate_range};

/// Static port table for [`AcousticSpace`].
pub const ACOUSTIC_SPACE_PORTS: &[PortSpec] = &[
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
        domain: SignalDomain::PressurePa,
    },
];

/// Static descriptor for [`AcousticSpace`].
pub const ACOUSTIC_SPACE_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "AcousticSpace",
    category: NodeCategory::EnvironmentSpace,
    summary: "Dual-mode stereo reverberator: IndoorShoebox (image-source ER + passive 8-ch Hadamard FDN) or OutdoorTerrain (velvet-noise reflectors + air-absorbed horizon tail)",
    ports: ACOUSTIC_SPACE_PORTS,
};

/// Parameter metadata table for [`AcousticSpace`].
pub const ACOUSTIC_SPACE_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "wall_absorption",
        default: 0.25,
        min: 0.01,
        max: 0.99,
        unit: "ratio",
        description: "Surface absorption coefficient controlling early reflection attenuation and high-frequency tail damping",
    },
    ParamMeta {
        name: "rt60_s",
        default: 1.2,
        min: 0.05,
        max: 20.0,
        unit: "s",
        description: "Reverberation decay time (60 dB decay) in seconds",
    },
    ParamMeta {
        name: "early_mix",
        default: 0.4,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Balance between early reflections (1.0) and late diffuse tail (0.0) in the wet signal",
    },
    ParamMeta {
        name: "wet_mix",
        default: 1.0,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Dry/wet blend (0.0 = dry bypass, 1.0 = 100% spatial wet output)",
    },
];

const PARAM_WALL_ABSORPTION: usize = 0;
const PARAM_RT60_S: usize = 1;
const PARAM_EARLY_MIX: usize = 2;
const PARAM_WET_MIX: usize = 3;

const FDN_CHANNELS: usize = 8;
const FDN_DIFF_STAGES: usize = 4;
const ER_DIFF_STAGES: usize = 2;
const MAX_EARLY_TAPS: usize = 32;
const MAX_EARLY_DELAY_S: f64 = 0.85;
const MAX_LOOP_GAIN: f64 = 0.9995;

/// Strictly unitary ($|H(e^{j\omega})| \equiv 1$) zero-allocation Schroeder allpass diffuser.
#[derive(Clone, Debug)]
struct SchroederAllpass {
    delay: DelayLine64,
    delay_samples: usize,
    gain: f64,
}

impl SchroederAllpass {
    fn new(delay_samples: usize, gain: f64) -> Self {
        let d = delay_samples.max(1);
        Self {
            delay: DelayLine64::new(d + 2),
            delay_samples: d,
            gain: clamp(gain, -0.85, 0.85),
        }
    }

    fn reset(&mut self) {
        self.delay.reset();
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let d = self.delay.read_int(self.delay_samples);
        let w = flush_denormal_f64(x + self.gain * d);
        self.delay.push(w);
        flush_denormal_f64(d - self.gain * w)
    }
}

/// Room or outdoor environment synthesis mode for [`AcousticSpace`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceMode {
    #[default]
    IndoorShoebox,
    OutdoorTerrain,
}

/// Outdoor acoustic terrain reflector preset for [`AcousticSpace`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainPreset {
    #[default]
    OpenValley,
    Forest,
    UrbanCanyon,
    Mountain,
}

/// Init-time structural configuration for [`AcousticSpace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AcousticSpaceConfig {
    pub space_mode: SpaceMode,
    /// Shoebox room dimensions `[length_m, width_m, height_m]`, each in `1.0..=200.0`.
    pub room_dimensions_m: [f64; 3],
    /// Outdoor terrain reflector profile (`open_valley`, `forest`, `urban_canyon`, `mountain`).
    pub terrain_preset: TerrainPreset,
}

impl Default for AcousticSpaceConfig {
    fn default() -> Self {
        Self {
            space_mode: SpaceMode::IndoorShoebox,
            room_dimensions_m: [8.0, 6.0, 3.2],
            terrain_preset: TerrainPreset::OpenValley,
        }
    }
}

/// Real-time modulatable parameters for [`AcousticSpace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AcousticSpaceParams {
    pub wall_absorption: f64,
    pub rt60_s: f64,
    pub early_mix: f64,
    pub wet_mix: f64,
}

impl Default for AcousticSpaceParams {
    fn default() -> Self {
        Self {
            wall_absorption: 0.25,
            rt60_s: 1.2,
            early_mix: 0.4,
            wet_mix: 1.0,
        }
    }
}

impl AcousticSpaceParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("wall_absorption", self.wall_absorption, 0.01, 0.99)?;
        validate_range("rt60_s", self.rt60_s, 0.05, 20.0)?;
        validate_range("early_mix", self.early_mix, 0.0, 1.0)?;
        validate_range("wet_mix", self.wet_mix, 0.0, 1.0)?;
        Ok(())
    }
}

/// Precomputed early reflection or terrain reflector tap (zero-alloc storage).
#[derive(Clone, Copy, Debug)]
struct EarlyTap {
    delay_l: usize,
    delay_r: usize,
    gain_l: f64,
    gain_r: f64,
    bounce_order: u8,
    darkness: f64,
}

impl EarlyTap {
    const fn zero() -> Self {
        Self {
            delay_l: 0,
            delay_r: 0,
            gain_l: 0.0,
            gain_r: 0.0,
            bounce_order: 1,
            darkness: 0.0,
        }
    }
}

/// Strictly passive one-pole TPT low-pass filter used for air/wall darkening.
#[derive(Clone, Copy, Debug)]
struct PassiveOnePoleLp {
    state: f64,
    g_coeff: f64,
}

impl PassiveOnePoleLp {
    const fn new() -> Self {
        Self {
            state: 0.0,
            g_coeff: 0.5,
        }
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }

    fn set_cutoff(&mut self, fc_hz: f64, sr: SampleRate) {
        let fc = clamp(fc_hz, 80.0, sr.as_f64() * 0.45);
        let g = tan(PI * fc / sr.as_f64());
        self.g_coeff = g / (1.0 + g);
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let v = (x - self.state) * self.g_coeff;
        let y = flush_denormal_f64(v + self.state);
        self.state = flush_denormal_f64(y + v);
        y
    }
}

/// Strictly passive Jot one-pole absorption filter for an FDN feedback channel:
/// $H(z) = g_{\text{dc}} \frac{1 - b}{1 - b z^{-1}}$ with $0 \le b < 1$ and $g_{\text{dc}} < 1$.
#[derive(Clone, Copy, Debug)]
struct FdnDampingFilter {
    state: f64,
    b0: f64,
    a1: f64,
}

impl FdnDampingFilter {
    const fn new() -> Self {
        Self {
            state: 0.0,
            b0: 0.5,
            a1: 0.0,
        }
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }

    fn set_gains(&mut self, g_dc: f64, g_hf: f64) {
        let dc = clamp(g_dc, 0.0, MAX_LOOP_GAIN);
        let hf = clamp(g_hf, 0.0, dc);
        let ratio = if dc > 1.0e-12 { hf / dc } else { 1.0 };
        let b = clamp((1.0 - ratio) / (1.0 + ratio), 0.0, 0.995);
        self.b0 = dc * (1.0 - b);
        self.a1 = b;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = flush_denormal_f64(self.b0 * x + self.a1 * self.state);
        self.state = y;
        y
    }
}

/// Fast quadrature sinusoidal LFO (zero `libm::sin` calls per sample, renormalized per block).
#[derive(Clone, Copy, Debug)]
struct QuadLfo {
    s: f64,
    c: f64,
    sw: f64,
    cw: f64,
    init_s: f64,
    init_c: f64,
}

impl QuadLfo {
    const fn new() -> Self {
        Self {
            s: 0.0,
            c: 1.0,
            sw: 0.0,
            cw: 1.0,
            init_s: 0.0,
            init_c: 1.0,
        }
    }

    fn configure(&mut self, rate_hz: f64, phase_rad: f64, sr: SampleRate) {
        let w = TAU * rate_hz / sr.as_f64();
        self.sw = sin(w);
        self.cw = cos(w);
        self.init_s = sin(phase_rad);
        self.init_c = cos(phase_rad);
        self.reset();
    }

    fn reset(&mut self) {
        self.s = self.init_s;
        self.c = self.init_c;
    }

    #[inline]
    fn next_sample(&mut self) -> f64 {
        let ns = self.s * self.cw + self.c * self.sw;
        let nc = self.c * self.cw - self.s * self.sw;
        self.s = ns;
        self.c = nc;
        ns
    }

    fn renormalize(&mut self) {
        let norm = sqrt(self.s * self.s + self.c * self.c).max(1.0e-12);
        self.s /= norm;
        self.c /= norm;
    }
}

#[inline]
fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5usize;
    while d * d <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }
    true
}

fn next_prime(mut n: usize) -> usize {
    if n <= 2 {
        return 2;
    }
    if n.is_multiple_of(2) {
        n += 1;
    }
    while !is_prime(n) {
        n += 2;
    }
    n
}

/// Exact lossless unitary 8x8 Walsh-Hadamard transform ($U^T U = I$).
#[inline]
fn hadamard8_unitary(x: [f64; FDN_CHANNELS]) -> [f64; FDN_CHANNELS] {
    const INV_SQRT_8: f64 = 0.353_553_390_593_273_73;

    let a0 = x[0] + x[1];
    let a1 = x[0] - x[1];
    let a2 = x[2] + x[3];
    let a3 = x[2] - x[3];
    let a4 = x[4] + x[5];
    let a5 = x[4] - x[5];
    let a6 = x[6] + x[7];
    let a7 = x[6] - x[7];

    let b0 = a0 + a2;
    let b1 = a1 + a3;
    let b2 = a0 - a2;
    let b3 = a1 - a3;
    let b4 = a4 + a6;
    let b5 = a5 + a7;
    let b6 = a4 - a6;
    let b7 = a5 - a7;

    [
        (b0 + b4) * INV_SQRT_8,
        (b1 + b5) * INV_SQRT_8,
        (b2 + b6) * INV_SQRT_8,
        (b3 + b7) * INV_SQRT_8,
        (b0 - b4) * INV_SQRT_8,
        (b1 - b5) * INV_SQRT_8,
        (b2 - b6) * INV_SQRT_8,
        (b3 - b7) * INV_SQRT_8,
    ]
}

#[inline]
fn image_coord(order: i32, dim: f64, src: f64) -> f64 {
    if order.rem_euclid(2) == 0 {
        (order as f64) * dim + src
    } else {
        ((order + 1) as f64) * dim - src
    }
}

/// Dual-mode stereo spatial reverberator (`AcousticSpace`).
#[derive(Clone, Debug)]
pub struct AcousticSpace {
    config: AcousticSpaceConfig,
    params: AcousticSpaceParams,
    sample_rate: SampleRate,
    max_block_size: usize,

    // Early reflection / terrain reflector buffers and fixed tap table.
    early_delay_l: DelayLine64,
    early_delay_r: DelayLine64,
    early_dark_l: DelayLine64,
    early_dark_r: DelayLine64,
    early_pre_dark_l: PassiveOnePoleLp,
    early_pre_dark_r: PassiveOnePoleLp,
    early_out_lp_l: PassiveOnePoleLp,
    early_out_lp_r: PassiveOnePoleLp,
    er_diff_l: [SchroederAllpass; ER_DIFF_STAGES],
    er_diff_r: [SchroederAllpass; ER_DIFF_STAGES],
    early_taps: [EarlyTap; MAX_EARLY_TAPS],
    early_tap_count: usize,

    // 4-stage cascaded stereo allpass input diffuser + 8-channel modulated unitary Hadamard FDN.
    fdn_diff_l: [SchroederAllpass; FDN_DIFF_STAGES],
    fdn_diff_r: [SchroederAllpass; FDN_DIFF_STAGES],
    fdn_delays: [DelayLine64; FDN_CHANNELS],
    fdn_base_len: [f64; FDN_CHANNELS],
    fdn_mod_depth: [f64; FDN_CHANNELS],
    fdn_lfos: [QuadLfo; FDN_CHANNELS],
    fdn_damp: [FdnDampingFilter; FDN_CHANNELS],
    fdn_out_lp_l: PassiveOnePoleLp,
    fdn_out_lp_r: PassiveOnePoleLp,
    fdn_out_lp2_l: PassiveOnePoleLp,
    fdn_out_lp2_r: PassiveOnePoleLp,

    // Smoothed parameters.
    wall_abs_smooth: OnePoleSmoother,
    rt60_smooth: OnePoleSmoother,
    early_mix_smooth: OnePoleSmoother,
    wet_mix_smooth: OnePoleSmoother,

    last_damp_abs: f64,
    last_damp_rt60: f64,
    coeff_dirty: bool,
}

impl AcousticSpace {
    pub fn new(config: AcousticSpaceConfig, params: AcousticSpaceParams) -> Result<Self, DspError> {
        for &dim in &config.room_dimensions_m {
            if !dim.is_finite() || !(1.0..=200.0).contains(&dim) {
                return Err(DspError::InvalidConfig(
                    "room_dimensions_m entries must be finite and in 1.0..=200.0",
                ));
            }
        }
        params.validate()?;

        let sr = SampleRate::HZ_48000;
        let fdn_delays = core::array::from_fn(|_| DelayLine64::new(64));
        let er_diff_l = core::array::from_fn(|_| SchroederAllpass::new(32, 0.4));
        let er_diff_r = core::array::from_fn(|_| SchroederAllpass::new(37, 0.4));
        let fdn_diff_l = core::array::from_fn(|_| SchroederAllpass::new(64, 0.55));
        let fdn_diff_r = core::array::from_fn(|_| SchroederAllpass::new(71, 0.55));
        let mut node = Self {
            wall_abs_smooth: OnePoleSmoother::new(params.wall_absorption, 5.0, sr),
            rt60_smooth: OnePoleSmoother::new(params.rt60_s, 5.0, sr),
            early_mix_smooth: OnePoleSmoother::new(params.early_mix, 4.0, sr),
            wet_mix_smooth: OnePoleSmoother::new(params.wet_mix, 4.0, sr),
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            early_delay_l: DelayLine64::new(64),
            early_delay_r: DelayLine64::new(64),
            early_dark_l: DelayLine64::new(64),
            early_dark_r: DelayLine64::new(64),
            early_pre_dark_l: PassiveOnePoleLp::new(),
            early_pre_dark_r: PassiveOnePoleLp::new(),
            early_out_lp_l: PassiveOnePoleLp::new(),
            early_out_lp_r: PassiveOnePoleLp::new(),
            er_diff_l,
            er_diff_r,
            early_taps: [EarlyTap::zero(); MAX_EARLY_TAPS],
            early_tap_count: 0,
            fdn_diff_l,
            fdn_diff_r,
            fdn_delays,
            fdn_base_len: [64.0; FDN_CHANNELS],
            fdn_mod_depth: [0.0; FDN_CHANNELS],
            fdn_lfos: [QuadLfo::new(); FDN_CHANNELS],
            fdn_damp: [FdnDampingFilter::new(); FDN_CHANNELS],
            fdn_out_lp_l: PassiveOnePoleLp::new(),
            fdn_out_lp_r: PassiveOnePoleLp::new(),
            fdn_out_lp2_l: PassiveOnePoleLp::new(),
            fdn_out_lp2_r: PassiveOnePoleLp::new(),
            last_damp_abs: -1.0,
            last_damp_rt60: -1.0,
            coeff_dirty: true,
        };
        let mut rng = NodeRng::for_node(0, "acoustic_space_default", 0);
        node.rebuild_topology(sr, &mut rng);
        node.reset();
        Ok(node)
    }

    pub fn config(&self) -> &AcousticSpaceConfig {
        &self.config
    }

    pub fn params(&self) -> &AcousticSpaceParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        ACOUSTIC_SPACE_PARAMS
    }

    fn rebuild_topology(&mut self, sr: SampleRate, rng: &mut NodeRng) {
        let fs = sr.as_f64();
        let c = speed_of_sound_mps(20.0);

        // 1. Build early reflection / terrain reflector taps.
        self.early_taps = [EarlyTap::zero(); MAX_EARLY_TAPS];
        let mut max_early_samples: usize = 64;

        match self.config.space_mode {
            SpaceMode::IndoorShoebox => {
                let [lx, ly, lz] = self.config.room_dimensions_m;
                let sx = 0.37 * lx;
                let sy = 0.41 * ly;
                let sz = 0.45 * lz;

                let rx = 0.63 * lx;
                let ry = 0.56 * ly;
                let rz = 0.48 * lz;
                let ear_offset = (0.11_f64).min(0.15 * ly);
                let ry_l = (ry - ear_offset).max(0.05 * ly);
                let ry_r = (ry + ear_offset).min(0.95 * ly);

                let d0 =
                    sqrt((rx - sx) * (rx - sx) + (ry - sy) * (ry - sy) + (rz - sz) * (rz - sz))
                        .max(0.25);

                // 6 first-order + 12 second-order image sources (18 taps total).
                const ORDERS: &[(i32, i32, i32)] = &[
                    // 1st-order (6 walls)
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                    // 2nd-order (12 two-wall combinations)
                    (-1, -1, 0),
                    (-1, 1, 0),
                    (1, -1, 0),
                    (1, 1, 0),
                    (-1, 0, -1),
                    (-1, 0, 1),
                    (1, 0, -1),
                    (1, 0, 1),
                    (0, -1, -1),
                    (0, -1, 1),
                    (0, 1, -1),
                    (0, 1, 1),
                ];

                let mut energy_l = 0.0;
                let mut energy_r = 0.0;
                let mut count = 0usize;

                for (idx, &(nx, ny, nz)) in ORDERS.iter().enumerate() {
                    let ix = image_coord(nx, lx, sx);
                    let iy = image_coord(ny, ly, sy);
                    let iz = image_coord(nz, lz, sz);

                    let dx = ix - rx;
                    let dy_l = iy - ry_l;
                    let dy_r = iy - ry_r;
                    let dz = iz - rz;

                    let dist_l = sqrt(dx * dx + dy_l * dy_l + dz * dz).max(d0);
                    let dist_r = sqrt(dx * dx + dy_r * dy_r + dz * dz).max(d0);
                    let dist_avg = 0.5 * (dist_l + dist_r);

                    let dt_l = clamp((dist_l - d0) / c, 0.0004, MAX_EARLY_DELAY_S);
                    let dt_r = clamp((dist_r - d0) / c, 0.0004, MAX_EARLY_DELAY_S);
                    let samp_l = (round(dt_l * fs) as usize).max(1);
                    let samp_r = (round(dt_r * fs) as usize).max(1);
                    max_early_samples = max_early_samples.max(samp_l).max(samp_r);

                    // Lateral pan weight based on image source y-offset relative to listener.
                    let lateral = clamp((iy - ry) / dist_avg, -1.0, 1.0);
                    let pan_l = sqrt(0.5 * (1.0 - 0.65 * lateral));
                    let pan_r = sqrt(0.5 * (1.0 + 0.65 * lateral));

                    let geom = d0 / dist_avg;
                    let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
                    let gl = sign * geom * pan_l;
                    let gr = sign * geom * pan_r;
                    energy_l += gl * gl;
                    energy_r += gr * gr;

                    let bounce_order = (nx.unsigned_abs() + ny.unsigned_abs() + nz.unsigned_abs())
                        .clamp(1, 2) as u8;
                    let darkness =
                        clamp((dist_avg - d0) / (2.0 * (lx + ly + lz)).max(1.0), 0.0, 0.8);

                    self.early_taps[count] = EarlyTap {
                        delay_l: samp_l,
                        delay_r: samp_r,
                        gain_l: gl,
                        gain_r: gr,
                        bounce_order,
                        darkness,
                    };
                    count += 1;
                }

                // Normalize early tap bank strictly passive (RMS gain <= 0.65).
                let norm = 0.65 / sqrt(energy_l.max(energy_r).max(1.0e-12));
                for tap in &mut self.early_taps[..count] {
                    tap.gain_l *= norm;
                    tap.gain_r *= norm;
                }
                self.early_tap_count = count;
            }
            SpaceMode::OutdoorTerrain => {
                let (t_min_s, t_max_s, decay_s, stereo_spread, tap_count) =
                    match self.config.terrain_preset {
                        TerrainPreset::OpenValley => (0.024, 0.195, 0.095, 0.80, 28usize),
                        TerrainPreset::Forest => (0.008, 0.095, 0.042, 0.90, 32usize),
                        TerrainPreset::UrbanCanyon => (0.011, 0.145, 0.075, 0.85, 26usize),
                        TerrainPreset::Mountain => (0.042, 0.360, 0.180, 0.95, 24usize),
                    };

                let span = t_max_s - t_min_s;
                let slot_w = span / (tap_count as f64);
                let mut energy_l = 0.0;
                let mut energy_r = 0.0;

                for (k, tap_slot) in self.early_taps.iter_mut().take(tap_count).enumerate() {
                    let frac_slot = (k as f64) / (tap_count as f64);
                    // Velvet-noise grid jitter inside each non-overlapping slot.
                    let jitter = 0.15 + 0.70 * rng.next_f64();
                    let t_base = t_min_s + ((k as f64) + jitter) * slot_w;
                    let pan = rng.next_bipolar_f64() * stereo_spread;
                    let itd_s = pan * 0.00055;

                    let dt_l = clamp(t_base + (-itd_s).max(0.0), 0.001, MAX_EARLY_DELAY_S);
                    let dt_r = clamp(t_base + itd_s.max(0.0), 0.001, MAX_EARLY_DELAY_S);
                    let samp_l = (round(dt_l * fs) as usize).max(1);
                    let samp_r = (round(dt_r * fs) as usize).max(1);
                    max_early_samples = max_early_samples.max(samp_l).max(samp_r);

                    let polarity = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                    let env = 1.0 / (1.0 + (t_base - t_min_s) / decay_s);
                    let pan_l = sqrt(0.5 * (1.0 - pan));
                    let pan_r = sqrt(0.5 * (1.0 + pan));
                    let gl = polarity * env * pan_l;
                    let gr = polarity * env * pan_r;
                    energy_l += gl * gl;
                    energy_r += gr * gr;

                    let darkness = clamp(0.2 + 0.75 * frac_slot, 0.0, 0.95);
                    *tap_slot = EarlyTap {
                        delay_l: samp_l,
                        delay_r: samp_r,
                        gain_l: gl,
                        gain_r: gr,
                        bounce_order: 1,
                        darkness,
                    };
                }

                let norm = 0.65 / sqrt(energy_l.max(energy_r).max(1.0e-12));
                for tap in &mut self.early_taps[..tap_count] {
                    tap.gain_l *= norm;
                    tap.gain_r *= norm;
                }
                self.early_tap_count = tap_count;
            }
        }

        self.early_delay_l = DelayLine64::new(max_early_samples + 8);
        self.early_delay_r = DelayLine64::new(max_early_samples + 8);
        self.early_dark_l = DelayLine64::new(max_early_samples + 8);
        self.early_dark_r = DelayLine64::new(max_early_samples + 8);

        let pre_dark_fc = match self.config.space_mode {
            SpaceMode::IndoorShoebox => 2800.0,
            SpaceMode::OutdoorTerrain => match self.config.terrain_preset {
                TerrainPreset::OpenValley => 1600.0,
                TerrainPreset::Forest => 1100.0,
                TerrainPreset::UrbanCanyon => 3000.0,
                TerrainPreset::Mountain => 1300.0,
            },
        };
        self.early_pre_dark_l.set_cutoff(pre_dark_fc, sr);
        self.early_pre_dark_r.set_cutoff(pre_dark_fc, sr);

        // Build early-reflection dispersion allpasses (eliminating metallic slap-back clicks
        // on OutdoorTerrain velvet taps and softening 2nd-order room flutter).
        let (er_ms_l, er_ms_r, er_gains): ([f64; ER_DIFF_STAGES], [f64; ER_DIFF_STAGES], [f64; ER_DIFF_STAGES]) =
            match self.config.space_mode {
                SpaceMode::IndoorShoebox => ([2.3, 4.9], [2.9, 5.7], [0.28, 0.22]),
                SpaceMode::OutdoorTerrain => match self.config.terrain_preset {
                    TerrainPreset::OpenValley => ([6.3, 13.7], [7.9, 16.3], [0.58, 0.52]),
                    TerrainPreset::Forest => ([4.7, 10.3], [5.9, 12.1], [0.62, 0.55]),
                    TerrainPreset::UrbanCanyon => ([4.1, 9.7], [5.3, 11.3], [0.48, 0.44]),
                    TerrainPreset::Mountain => ([8.9, 19.3], [10.7, 22.9], [0.60, 0.54]),
                },
            };
        for st in 0..ER_DIFF_STAGES {
            let dl = next_prime((round(er_ms_l[st] * 0.001 * fs) as usize).max(11));
            let dr = next_prime((round(er_ms_r[st] * 0.001 * fs) as usize).max(13));
            self.er_diff_l[st] = SchroederAllpass::new(dl, er_gains[st]);
            self.er_diff_r[st] = SchroederAllpass::new(dr, er_gains[st]);
        }

        // Build 4-stage cascaded stereo Schroeder allpass input diffuser for the FDN.
        let (fdn_ms_l, fdn_ms_r, fdn_gains): (
            [f64; FDN_DIFF_STAGES],
            [f64; FDN_DIFF_STAGES],
            [f64; FDN_DIFF_STAGES],
        ) = match self.config.space_mode {
            SpaceMode::IndoorShoebox => (
                [3.1, 5.7, 9.3, 14.9],
                [3.7, 6.4, 10.7, 16.3],
                [0.58, 0.56, 0.54, 0.50],
            ),
            SpaceMode::OutdoorTerrain => (
                [5.3, 9.7, 16.7, 26.3],
                [6.1, 11.3, 19.1, 29.3],
                [0.64, 0.62, 0.58, 0.54],
            ),
        };
        for st in 0..FDN_DIFF_STAGES {
            let dl = next_prime((round(fdn_ms_l[st] * 0.001 * fs) as usize).max(17));
            let dr = next_prime((round(fdn_ms_r[st] * 0.001 * fs) as usize).max(19));
            self.fdn_diff_l[st] = SchroederAllpass::new(dl, fdn_gains[st]);
            self.fdn_diff_r[st] = SchroederAllpass::new(dr, fdn_gains[st]);
        }

        // 2. Build 8-channel prime-length FDN delay lines and smooth quadrature LFOs.
        let base_delay_s = match self.config.space_mode {
            SpaceMode::IndoorShoebox => {
                let [lx, ly, lz] = self.config.room_dimensions_m;
                let vol = lx * ly * lz;
                let area = 2.0 * (lx * ly + ly * lz + lz * lx);
                let mfp = (4.0 * vol) / area.max(1.0e-6);
                clamp((mfp / c) * 2.2, 0.013, 0.085)
            }
            SpaceMode::OutdoorTerrain => match self.config.terrain_preset {
                TerrainPreset::OpenValley => 0.044,
                TerrainPreset::Forest => 0.029,
                TerrainPreset::UrbanCanyon => 0.024,
                TerrainPreset::Mountain => 0.058,
            },
        };

        const SPREAD_RATIOS: [f64; FDN_CHANNELS] = [1.00, 1.13, 1.29, 1.47, 1.67, 1.91, 2.18, 2.49];
        const LFO_RATES_HZ: [f64; FDN_CHANNELS] = [0.17, 0.23, 0.29, 0.31, 0.37, 0.41, 0.47, 0.53];
        let mod_s = match self.config.space_mode {
            SpaceMode::IndoorShoebox => 0.00038,
            SpaceMode::OutdoorTerrain => 0.00058,
        };

        let mut prev_prime = 31usize;
        for ch in 0..FDN_CHANNELS {
            let target_samples = (round(base_delay_s * SPREAD_RATIOS[ch] * fs) as usize).max(37);
            let prime_len = next_prime(target_samples.max(prev_prime + 2));
            prev_prime = prime_len;

            let max_mod = (mod_s * fs).min((prime_len as f64) * 0.12);
            self.fdn_base_len[ch] = prime_len as f64;
            self.fdn_mod_depth[ch] = max_mod;
            self.fdn_delays[ch] = DelayLine64::new(prime_len + ceil(max_mod) as usize + 8);

            let phase = (ch as f64) * (TAU / (FDN_CHANNELS as f64)) + 0.37;
            self.fdn_lfos[ch].configure(LFO_RATES_HZ[ch], phase, sr);
        }

        self.coeff_dirty = true;
    }

    fn update_damping(&mut self, wall_abs: f64, rt60_s: f64) {
        if !self.coeff_dirty
            && fabs(wall_abs - self.last_damp_abs) < 1.0e-5
            && fabs(rt60_s - self.last_damp_rt60) < 1.0e-5
        {
            return;
        }
        let fs = self.sample_rate.as_f64();
        let rt60 = clamp(rt60_s, 0.05, 20.0);
        let abs_clamped = clamp(wall_abs, 0.01, 0.99);

        let hf_rt60_scale = match self.config.space_mode {
            SpaceMode::IndoorShoebox => 1.0 - 0.68 * abs_clamped,
            SpaceMode::OutdoorTerrain => {
                let preset_hf = match self.config.terrain_preset {
                    TerrainPreset::OpenValley => 0.30,
                    TerrainPreset::Forest => 0.20,
                    TerrainPreset::UrbanCanyon => 0.52,
                    TerrainPreset::Mountain => 0.26,
                };
                preset_hf * (1.0 - 0.50 * abs_clamped)
            }
        };
        let rt60_hf = (rt60 * hf_rt60_scale).max(0.015);

        for ch in 0..FDN_CHANNELS {
            let t_sec = self.fdn_base_len[ch] / fs;
            let g_dc = pow(10.0, -3.0 * t_sec / rt60).min(MAX_LOOP_GAIN);
            let g_hf = pow(10.0, -3.0 * t_sec / rt60_hf).min(g_dc);
            self.fdn_damp[ch].set_gains(g_dc, g_hf);
        }

        // Gentle output air/surface low-pass matching environment brightness.
        let er_lp_fc = match self.config.space_mode {
            SpaceMode::IndoorShoebox => 13500.0 - 10000.0 * abs_clamped,
            SpaceMode::OutdoorTerrain => match self.config.terrain_preset {
                TerrainPreset::OpenValley => 5200.0 - 3000.0 * abs_clamped,
                TerrainPreset::Forest => 3400.0 - 2000.0 * abs_clamped,
                TerrainPreset::UrbanCanyon => 8800.0 - 5000.0 * abs_clamped,
                TerrainPreset::Mountain => 4400.0 - 2600.0 * abs_clamped,
            },
        };
        self.early_out_lp_l.set_cutoff(er_lp_fc, self.sample_rate);
        self.early_out_lp_r.set_cutoff(er_lp_fc, self.sample_rate);

        let tail_lp_fc = match self.config.space_mode {
            SpaceMode::IndoorShoebox => 14000.0 - 8500.0 * abs_clamped,
            SpaceMode::OutdoorTerrain => match self.config.terrain_preset {
                TerrainPreset::OpenValley => 3200.0 - 1700.0 * abs_clamped,
                TerrainPreset::Forest => 2200.0 - 1200.0 * abs_clamped,
                TerrainPreset::UrbanCanyon => 6200.0 - 3200.0 * abs_clamped,
                TerrainPreset::Mountain => 2600.0 - 1400.0 * abs_clamped,
            },
        };
        self.fdn_out_lp_l.set_cutoff(tail_lp_fc, self.sample_rate);
        self.fdn_out_lp_r.set_cutoff(tail_lp_fc, self.sample_rate);
        let tail_lp2_fc = match self.config.space_mode {
            SpaceMode::IndoorShoebox => (tail_lp_fc * 1.45).min(19000.0),
            SpaceMode::OutdoorTerrain => (tail_lp_fc * 1.15).min(12000.0),
        };
        self.fdn_out_lp2_l.set_cutoff(tail_lp2_fc, self.sample_rate);
        self.fdn_out_lp2_r.set_cutoff(tail_lp2_fc, self.sample_rate);

        self.last_damp_abs = wall_abs;
        self.last_damp_rt60 = rt60_s;
        self.coeff_dirty = false;
    }
}

impl DspNode for AcousticSpace {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &ACOUSTIC_SPACE_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;

        self.wall_abs_smooth.set_time_ms(5.0, ctx.sample_rate);
        self.rt60_smooth.set_time_ms(5.0, ctx.sample_rate);
        self.early_mix_smooth.set_time_ms(4.0, ctx.sample_rate);
        self.wet_mix_smooth.set_time_ms(4.0, ctx.sample_rate);

        let mut rng = ctx.node_rng();
        self.rebuild_topology(ctx.sample_rate, &mut rng);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.early_delay_l.reset();
        self.early_delay_r.reset();
        self.early_dark_l.reset();
        self.early_dark_r.reset();
        self.early_pre_dark_l.reset();
        self.early_pre_dark_r.reset();
        self.early_out_lp_l.reset();
        self.early_out_lp_r.reset();
        for st in 0..ER_DIFF_STAGES {
            self.er_diff_l[st].reset();
            self.er_diff_r[st].reset();
        }
        for st in 0..FDN_DIFF_STAGES {
            self.fdn_diff_l[st].reset();
            self.fdn_diff_r[st].reset();
        }

        for ch in 0..FDN_CHANNELS {
            self.fdn_delays[ch].reset();
            self.fdn_lfos[ch].reset();
            self.fdn_damp[ch].reset();
        }
        self.fdn_out_lp_l.reset();
        self.fdn_out_lp_r.reset();
        self.fdn_out_lp2_l.reset();
        self.fdn_out_lp2_r.reset();

        self.wall_abs_smooth.reset(self.params.wall_absorption);
        self.rt60_smooth.reset(self.params.rt60_s);
        self.early_mix_smooth.reset(self.params.early_mix);
        self.wet_mix_smooth.reset(self.params.wet_mix);

        self.coeff_dirty = true;
        self.update_damping(self.params.wall_absorption, self.params.rt60_s);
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
                    node: ACOUSTIC_SPACE_DESCRIPTOR.type_name,
                })?;
        let (out_l, out_r) = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_stereo_mut)
            .ok_or(DspError::PortMismatch {
                node: ACOUSTIC_SPACE_DESCRIPTOR.type_name,
            })?;
        if in_l.len() < frames
            || in_r.len() < frames
            || out_l.len() < frames
            || out_r.len() < frames
        {
            return Err(DspError::PortMismatch {
                node: ACOUSTIC_SPACE_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        // Update block-rate damping coefficients if wall_absorption or rt60_s moved.
        self.update_damping(self.wall_abs_smooth.current(), self.rt60_smooth.current());

        let tap_count = self.early_tap_count;
        const INV_SQRT_8: f64 = 0.353_553_390_593_273_73;

        for i in 0..frames {
            let dry_l = flush_denormal_f64(in_l[i] as f64);
            let dry_r = flush_denormal_f64(in_r[i] as f64);

            let wall_abs = self.wall_abs_smooth.next_sample();
            let rt60 = self.rt60_smooth.next_sample();
            let early_mix = self.early_mix_smooth.next_sample();
            let wet_mix = self.wet_mix_smooth.next_sample();

            if fabs(wall_abs - self.last_damp_abs) > 1.0e-4
                || fabs(rt60 - self.last_damp_rt60) > 1.0e-4
            {
                self.update_damping(wall_abs, rt60);
            }

            // 1. Early reflections / outdoor velvet-noise terrain reflectors.
            let dark_in_l = self.early_pre_dark_l.process(dry_l);
            let dark_in_r = self.early_pre_dark_r.process(dry_r);
            self.early_delay_l.push(dry_l);
            self.early_delay_r.push(dry_r);
            self.early_dark_l.push(dark_in_l);
            self.early_dark_r.push(dark_in_r);

            let refl1 = sqrt((1.0 - wall_abs).max(0.01));
            let refl2 = (1.0 - wall_abs).max(0.01);

            let mut er_l = 0.0;
            let mut er_r = 0.0;
            for k in 0..tap_count {
                let tap = self.early_taps[k];
                let atten = if tap.bounce_order >= 2 { refl2 } else { refl1 };
                let bright_l = self.early_delay_l.read_int(tap.delay_l);
                let bright_r = self.early_delay_r.read_int(tap.delay_r);
                let dark_l = self.early_dark_l.read_int(tap.delay_l);
                let dark_r = self.early_dark_r.read_int(tap.delay_r);
                let s_l = bright_l + (dark_l - bright_l) * tap.darkness;
                let s_r = bright_r + (dark_r - bright_r) * tap.darkness;
                er_l += s_l * tap.gain_l * atten;
                er_r += s_r * tap.gain_r * atten;
            }
            er_l = self.early_out_lp_l.process(er_l);
            er_r = self.early_out_lp_r.process(er_r);
            for st in 0..ER_DIFF_STAGES {
                er_l = self.er_diff_l[st].process(er_l);
                er_r = self.er_diff_r[st].process(er_r);
            }

            // 2. 4-stage cascaded allpass input diffusion -> modulated 8-ch unitary Hadamard FDN.
            let mut diff_l = 0.72 * dry_l + 0.35 * er_l;
            let mut diff_r = 0.72 * dry_r + 0.35 * er_r;
            for st in 0..FDN_DIFF_STAGES {
                diff_l = self.fdn_diff_l[st].process(diff_l);
                diff_r = self.fdn_diff_r[st].process(diff_r);
            }

            let mut fdn_read = [0.0f64; FDN_CHANNELS];
            for ch in 0..FDN_CHANNELS {
                let lfo = self.fdn_lfos[ch].next_sample();
                let d_samp = self.fdn_base_len[ch] + self.fdn_mod_depth[ch] * lfo;
                let raw = self.fdn_delays[ch].read_hermite(d_samp);
                fdn_read[ch] = self.fdn_damp[ch].process(raw);
            }

            let mixed = hadamard8_unitary(fdn_read);

            // Asymmetric stereo injection into the 8 orthogonal FDN channels.
            let inj_a = (diff_l + 0.25 * diff_r) * INV_SQRT_8;
            let inj_b = (diff_r + 0.25 * diff_l) * INV_SQRT_8;
            let inj_c = (diff_l - 0.25 * diff_r) * INV_SQRT_8;
            let inj_d = (diff_r - 0.25 * diff_l) * INV_SQRT_8;
            let inj: [f64; FDN_CHANNELS] =
                [inj_a, inj_b, -inj_c, inj_d, inj_c, -inj_b, -inj_a, -inj_d];

            for ch in 0..FDN_CHANNELS {
                self.fdn_delays[ch].push(flush_denormal_f64(mixed[ch] + inj[ch]));
            }

            // Orthogonal stereo output extraction (L dot R == 0 -> genuine stereo decorrelation).
            let late_l_raw = (fdn_read[0] + fdn_read[1] - fdn_read[2] - fdn_read[3] + fdn_read[4]
                - fdn_read[5]
                + fdn_read[6]
                - fdn_read[7])
                * INV_SQRT_8;
            let late_r_raw =
                (fdn_read[0] - fdn_read[1] + fdn_read[2] - fdn_read[3] - fdn_read[4] - fdn_read[5]
                    + fdn_read[6]
                    + fdn_read[7])
                    * INV_SQRT_8;

            let late_l = self
                .fdn_out_lp2_l
                .process(self.fdn_out_lp_l.process(late_l_raw));
            let late_r = self
                .fdn_out_lp2_r
                .process(self.fdn_out_lp_r.process(late_r_raw));

            // 3. Equal-power early/late blend + linear dry/wet mix.
            let er_w = sqrt(early_mix);
            let late_w = sqrt(1.0 - early_mix);
            let wet_l = er_w * er_l + late_w * late_l;
            let wet_r = er_w * er_r + late_w * late_r;

            let y_l = (1.0 - wet_mix) * dry_l + wet_mix * wet_l;
            let y_r = (1.0 - wet_mix) * dry_r + wet_mix * wet_r;

            out_l[i] = flush_denormal_f64(y_l) as f32;
            out_r[i] = flush_denormal_f64(y_r) as f32;
        }

        // Prevent quadrature LFO amplitude drift across long renders.
        for lfo in &mut self.fdn_lfos {
            lfo.renormalize();
        }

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
            "wall_absorption" => Some(PARAM_WALL_ABSORPTION),
            "rt60_s" => Some(PARAM_RT60_S),
            "early_mix" => Some(PARAM_EARLY_MIX),
            "wet_mix" => Some(PARAM_WET_MIX),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_WALL_ABSORPTION => {
                let v = validate_range("wall_absorption", value, 0.01, 0.99)?;
                self.params.wall_absorption = v;
                self.wall_abs_smooth.set_target(v);
                Ok(())
            }
            PARAM_RT60_S => {
                let v = validate_range("rt60_s", value, 0.05, 20.0)?;
                self.params.rt60_s = v;
                self.rt60_smooth.set_target(v);
                Ok(())
            }
            PARAM_EARLY_MIX => {
                let v = validate_range("early_mix", value, 0.0, 1.0)?;
                self.params.early_mix = v;
                self.early_mix_smooth.set_target(v);
                Ok(())
            }
            PARAM_WET_MIX => {
                let v = validate_range("wet_mix", value, 0.0, 1.0)?;
                self.params.wet_mix = v;
                self.wet_mix_smooth.set_target(v);
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown AcousticSpace param id")),
        }
    }
}
