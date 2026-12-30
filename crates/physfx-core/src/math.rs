//! Deterministic pure-Rust math (`libm`) and physical acoustics constants.
//!
//! All DSP crates MUST use functions from this module instead of `f64::sin`, `f64::exp`, etc.
//! to avoid OS-dependent C `libm` ULP divergence across platforms.

/// Mathematical constant $\pi$.
pub const PI: f64 = core::f64::consts::PI;
/// Mathematical constant $2\pi$.
pub const TAU: f64 = core::f64::consts::TAU;
/// Mathematical constant $\pi / 2$.
pub const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
/// Mathematical constant $\sqrt{2}$.
pub const SQRT_2: f64 = core::f64::consts::SQRT_2;
/// Mathematical constant $1 / \sqrt{2}$ (-3.0103 dB equal-power center gain).
pub const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

/// Human hearing threshold reference pressure in air ($20\,\mu\text{Pa}$).
pub const REF_PRESSURE_PA: f64 = 20.0e-6;
/// Standard sea-level atmospheric pressure in kPa.
pub const STD_PRESSURE_KPA: f64 = 101.325;
/// Standard reference temperature ($20^\circ\text{C}$ in Kelvin).
pub const REF_TEMP_K: f64 = 293.15;

/// Software subnormal flush threshold for `f64` recursive DSP state.
pub const DENORMAL_THRESHOLD_F64: f64 = 1.0e-30;
/// Software subnormal flush threshold for `f32` audio bus samples.
pub const DENORMAL_THRESHOLD_F32: f32 = 1.0e-25;

#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

#[inline]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}

#[inline]
pub fn tan(x: f64) -> f64 {
    libm::tan(x)
}

#[inline]
pub fn tanh(x: f64) -> f64 {
    libm::tanh(x)
}

#[inline]
pub fn asin(x: f64) -> f64 {
    libm::asin(x)
}

#[inline]
pub fn acos(x: f64) -> f64 {
    libm::acos(x)
}

#[inline]
pub fn atan(x: f64) -> f64 {
    libm::atan(x)
}

#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[inline]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

#[inline]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

#[inline]
pub fn log10(x: f64) -> f64 {
    libm::log10(x)
}

#[inline]
pub fn log2(x: f64) -> f64 {
    libm::log2(x)
}

#[inline]
pub fn pow(base: f64, exp: f64) -> f64 {
    libm::pow(base, exp)
}

#[inline]
pub fn sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

#[inline]
pub fn cbrt(x: f64) -> f64 {
    libm::cbrt(x)
}

#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

#[inline]
pub fn floor(x: f64) -> f64 {
    libm::floor(x)
}

#[inline]
pub fn ceil(x: f64) -> f64 {
    libm::ceil(x)
}

#[inline]
pub fn round(x: f64) -> f64 {
    libm::round(x)
}

#[inline]
pub fn fabs(x: f64) -> f64 {
    libm::fabs(x)
}

#[inline]
pub fn fmod(x: f64, y: f64) -> f64 {
    libm::fmod(x, y)
}

/// Deterministically flushes near-zero `f64` values to `0.0` in software
/// to prevent x86 denormal stalls without platform-dependent FTZ/DAZ flags.
#[inline]
pub fn flush_denormal_f64(x: f64) -> f64 {
    if fabs(x) < DENORMAL_THRESHOLD_F64 {
        0.0
    } else {
        x
    }
}

/// Deterministically flushes near-zero `f32` values to `0.0` in software.
#[inline]
pub fn flush_denormal_f32(x: f32) -> f32 {
    if libm::fabsf(x) < DENORMAL_THRESHOLD_F32 {
        0.0
    } else {
        x
    }
}

#[inline]
pub fn clamp(x: f64, min: f64, max: f64) -> f64 {
    if x < min {
        min
    } else if x > max {
        max
    } else {
        x
    }
}

#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Converts decibels to linear amplitude gain: $10^{\text{db}/20}$.
#[inline]
pub fn db_to_lin(db: f64) -> f64 {
    pow(10.0, db * 0.05)
}

/// Converts linear amplitude magnitude to decibels: $20 \log_{10}(\max(|x|, 10^{-15}))$.
#[inline]
pub fn lin_to_db(lin: f64) -> f64 {
    let mag = fabs(lin);
    let floored = if mag < 1.0e-15 { 1.0e-15 } else { mag };
    20.0 * log10(floored)
}

/// Converts SPL in dB (re $20\,\mu\text{Pa}$) to acoustic pressure in Pascals.
#[inline]
pub fn spl_to_pa(spl_db: f64) -> f64 {
    REF_PRESSURE_PA * db_to_lin(spl_db)
}

/// Converts acoustic pressure magnitude in Pascals to SPL in dB (re $20\,\mu\text{Pa}$).
#[inline]
pub fn pa_to_spl(pa: f64) -> f64 {
    let ratio = fabs(pa) / REF_PRESSURE_PA;
    lin_to_db(ratio)
}

/// Speed of sound in dry air as a function of temperature in Celsius:
/// $c(T) = 331.3 \sqrt{1 + T / 273.15}$.
#[inline]
pub fn speed_of_sound_mps(temp_c: f64) -> f64 {
    let kelvin_ratio = clamp(1.0 + temp_c / 273.15, 0.01, 100.0);
    331.3 * sqrt(kelvin_ratio)
}

/// Equal-power stereo pan law for `pan` in `[-1.0, 1.0]` (`-1.0` = hard left, `0.0` = center at -3.01 dB, `1.0` = hard right).
#[inline]
pub fn equal_power_pan(pan: f64) -> (f64, f64) {
    let theta = (clamp(pan, -1.0, 1.0) + 1.0) * (0.25 * PI);
    (cos(theta), sin(theta))
}
