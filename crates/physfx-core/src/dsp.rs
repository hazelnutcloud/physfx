//! Shared zero-allocation `f64` DSP building blocks (ZDF SVF, Biquad, DelayLine, NaN guard).

use alloc::vec;
use alloc::vec::Vec;

use crate::math::{PI, clamp, db_to_lin, floor, flush_denormal_f64, pow, sqrt, tan};
use crate::signal::SampleRate;

/// Verifies every sample in a block is finite; returns `Err(sample_offset)` on first `NaN`/`Inf`.
#[inline]
pub fn validate_block_finite(samples: &[f32]) -> Result<(), usize> {
    for (idx, &s) in samples.iter().enumerate() {
        if !s.is_finite() {
            return Err(idx);
        }
    }
    Ok(())
}

/// Filter response modes for [`ZdfSvf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvfMode {
    LowPass,
    HighPass,
    BandPass,
    Notch,
    Peak,
    LowShelf,
    HighShelf,
}

/// Zero-Delay-Feedback trapezoidal State Variable Filter in `f64` (Cytomic / Zavalishin).
///
/// Unconditionally stable under fast cutoff/Q modulation with deterministic denormal flushing.
#[derive(Clone, Copy, Debug)]
pub struct ZdfSvf {
    ic1eq: f64,
    ic2eq: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    m0: f64,
    m1: f64,
    m2: f64,
}

impl Default for ZdfSvf {
    fn default() -> Self {
        Self::new()
    }
}

impl ZdfSvf {
    pub const fn new() -> Self {
        Self {
            ic1eq: 0.0,
            ic2eq: 0.0,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            m0: 1.0,
            m1: 0.0,
            m2: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    /// Updates filter coefficients deterministically via `libm`.
    pub fn set_params(
        &mut self,
        mode: SvfMode,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate: SampleRate,
    ) {
        let sr = sample_rate.as_f64();
        let fc = clamp(cutoff_hz, 1.0, sr * 0.49);
        let q_safe = clamp(q, 0.05, 100.0);
        let g_base = tan(PI * fc / sr);

        let (g, k, m0, m1, m2) = match mode {
            SvfMode::LowPass => (g_base, 1.0 / q_safe, 0.0, 0.0, 1.0),
            SvfMode::HighPass => {
                let k = 1.0 / q_safe;
                (g_base, k, 1.0, -k, -1.0)
            }
            SvfMode::BandPass => (g_base, 1.0 / q_safe, 0.0, 1.0, 0.0),
            SvfMode::Notch => {
                let k = 1.0 / q_safe;
                (g_base, k, 1.0, -k, 0.0)
            }
            SvfMode::Peak => {
                let a = pow(10.0, gain_db / 40.0);
                let k = 1.0 / (q_safe * a);
                (g_base, k, 1.0, k * (a * a - 1.0), 0.0)
            }
            SvfMode::LowShelf => {
                let a = pow(10.0, gain_db / 40.0);
                let g = g_base / sqrt(a);
                let k = 1.0 / q_safe;
                (g, k, 1.0, k * (a - 1.0), a * a - 1.0)
            }
            SvfMode::HighShelf => {
                let a = pow(10.0, gain_db / 40.0);
                let g = g_base * sqrt(a);
                let k = 1.0 / q_safe;
                (g, k, a * a, k * (1.0 - a) * a, 1.0 - a * a)
            }
        };

        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = m0;
        self.m1 = m1;
        self.m2 = m2;
    }

    /// Processes one sample in `f64` with zero allocations.
    #[inline]
    pub fn process_sample(&mut self, v0: f64) -> f64 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = flush_denormal_f64(2.0 * v1 - self.ic1eq);
        self.ic2eq = flush_denormal_f64(2.0 * v2 - self.ic2eq);
        self.m0 * v0 + self.m1 * v1 + self.m2 * v2
    }
}

/// Direct Form II Transposed second-order IIR biquad in `f64`.
#[derive(Clone, Copy, Debug)]
pub struct Biquad64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Default for Biquad64 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Biquad64 {
    pub const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub const fn from_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn set_coeffs(&mut self, b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) {
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal_f64(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal_f64(self.b2 * x - self.a2 * y);
        y
    }
}

/// Power-of-two ring-buffer delay line in `f64` supporting exact integer, linear,
/// and cubic Hermite fractional delay reads (zero allocations after `new`).
#[derive(Clone, Debug)]
pub struct DelayLine64 {
    buf: Vec<f64>,
    mask: usize,
    write_pos: usize,
}

impl DelayLine64 {
    /// Allocates a delay line capable of storing at least `max_delay_samples` samples
    /// (with headroom for 4-point Hermite interpolation).
    pub fn new(max_delay_samples: usize) -> Self {
        let min_len = (max_delay_samples + 4).max(8);
        let len = min_len.next_power_of_two();
        Self {
            buf: vec![0.0; len],
            mask: len - 1,
            write_pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    pub fn max_delay(&self) -> usize {
        self.buf.len().saturating_sub(4)
    }

    /// Writes a new sample and advances the write cursor.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.buf[self.write_pos] = x;
        self.write_pos = (self.write_pos + 1) & self.mask;
    }

    /// Reads an exact integer delay `delay_samples` behind the most recently pushed sample
    /// (`delay_samples == 0` returns the sample just pushed).
    #[inline]
    pub fn read_int(&self, delay_samples: usize) -> f64 {
        let clamped = delay_samples.min(self.max_delay());
        let idx = self.write_pos.wrapping_sub(clamped + 1) & self.mask;
        self.buf[idx]
    }

    /// Reads a fractional delay using linear interpolation.
    #[inline]
    pub fn read_linear(&self, delay_samples: f64) -> f64 {
        let d = clamp(delay_samples, 0.0, self.max_delay() as f64);
        let i0 = floor(d) as usize;
        let frac = d - (i0 as f64);
        let y0 = self.read_int(i0);
        let y1 = self.read_int(i0 + 1);
        y0 + (y1 - y0) * frac
    }

    /// Reads a fractional delay using 4-point Catmull-Rom / cubic Hermite interpolation
    /// (smooth Doppler shift without zipper distortion).
    #[inline]
    pub fn read_hermite(&self, delay_samples: f64) -> f64 {
        let max_d = self.max_delay().saturating_sub(2) as f64;
        let d = clamp(delay_samples, 1.0, max_d.max(1.0));
        let i = floor(d) as usize;
        let t = d - (i as f64);

        let ym1 = self.read_int(i - 1);
        let y0 = self.read_int(i);
        let y1 = self.read_int(i + 1);
        let y2 = self.read_int(i + 2);

        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * t + c2) * t + c1) * t + c0
    }

    /// Helper converting linear gain from dB for delay feedback taps.
    #[inline]
    pub fn gain_from_db(db: f64) -> f64 {
        db_to_lin(db)
    }
}
