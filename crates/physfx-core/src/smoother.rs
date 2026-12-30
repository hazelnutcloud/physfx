//! Zero-allocation parameter smoothers in `f64` with software subnormal flushing.

use crate::math::{exp, flush_denormal_f64};
use crate::signal::SampleRate;

/// Exponential one-pole parameter smoother (zero allocations).
#[derive(Clone, Copy, Debug)]
pub struct OnePoleSmoother {
    current: f64,
    target: f64,
    coeff: f64,
}

impl OnePoleSmoother {
    /// Creates a smoother initialized at `initial` with smoothing time constant `time_ms`.
    pub fn new(initial: f64, time_ms: f64, sample_rate: SampleRate) -> Self {
        let mut s = Self {
            current: initial,
            target: initial,
            coeff: 0.0,
        };
        s.set_time_ms(time_ms, sample_rate);
        s
    }

    /// Recomputes the smoothing coefficient for a new time constant or sample rate.
    pub fn set_time_ms(&mut self, time_ms: f64, sample_rate: SampleRate) {
        if time_ms <= 0.0 {
            self.coeff = 0.0;
        } else {
            let tau_samples = (time_ms * 0.001) * sample_rate.as_f64();
            self.coeff = exp(-1.0 / tau_samples);
        }
    }

    /// Sets the target value to glide smoothly toward.
    #[inline]
    pub fn set_target(&mut self, target: f64) {
        self.target = target;
    }

    /// Snaps immediately to `value` without smoothing (used on `prepare`/`reset`).
    #[inline]
    pub fn reset(&mut self, value: f64) {
        self.current = value;
        self.target = value;
    }

    #[inline]
    pub fn current(&self) -> f64 {
        self.current
    }

    #[inline]
    pub fn target(&self) -> f64 {
        self.target
    }

    /// Advances one sample and returns the smoothed value.
    #[inline]
    pub fn next_sample(&mut self) -> f64 {
        let diff = flush_denormal_f64(self.target - self.current);
        if diff == 0.0 {
            self.current = self.target;
        } else {
            self.current = self.target - diff * self.coeff;
        }
        self.current
    }
}

/// Exact linear ramp smoother across a fixed number of samples (zero allocations).
#[derive(Clone, Copy, Debug)]
pub struct LinearRampSmoother {
    current: f64,
    target: f64,
    step: f64,
    remaining: usize,
}

impl LinearRampSmoother {
    pub const fn new(initial: f64) -> Self {
        Self {
            current: initial,
            target: initial,
            step: 0.0,
            remaining: 0,
        }
    }

    /// Snaps immediately to `value`.
    #[inline]
    pub fn reset(&mut self, value: f64) {
        self.current = value;
        self.target = value;
        self.step = 0.0;
        self.remaining = 0;
    }

    /// Schedules a linear ramp to `target` over `steps` samples (`0` snaps immediately).
    #[inline]
    pub fn set_target(&mut self, target: f64, steps: usize) {
        self.target = target;
        if steps == 0 {
            self.current = target;
            self.step = 0.0;
            self.remaining = 0;
        } else {
            self.step = (target - self.current) / (steps as f64);
            self.remaining = steps;
        }
    }

    #[inline]
    pub fn current(&self) -> f64 {
        self.current
    }

    #[inline]
    pub fn is_ramping(&self) -> bool {
        self.remaining > 0
    }

    /// Advances one sample and returns the interpolated value.
    #[inline]
    pub fn next_sample(&mut self) -> f64 {
        if self.remaining > 0 {
            self.remaining -= 1;
            if self.remaining == 0 {
                self.current = self.target;
                self.step = 0.0;
            } else {
                self.current += self.step;
            }
        }
        self.current
    }
}
