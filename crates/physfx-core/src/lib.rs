#![no_std]
#![forbid(unsafe_code)]

//! `physfx-core`: Deterministic, `#![no_std]` (`alloc`-for-setup) DSP kernel contracts.
//!
//! # Contract Guarantees
//! 1. **Zero `std` Transcendentals:** All transcendental math routes through [`math`] (`libm`).
//! 2. **Zero Hot-Path Allocations:** Allocations are permitted only in [`DspNode::prepare`].
//!    [`DspNode::process`], [`ParamSmoother`], [`Oversampler`], and [`ExprProgram::eval`]
//!    perform zero heap allocations.
//! 3. **Calibrated Physical Buses:** Physical generators and propagation models operate in
//!    acoustic Pascals (`1.0 == 1.0 Pa`, ~94 dB SPL RMS).

extern crate alloc;

pub mod dsp;
pub mod expr;
pub mod math;
pub mod node;
pub mod oversample;
pub mod rng;
pub mod signal;
pub mod smoother;

pub mod prelude {
    pub use crate::dsp::{Biquad64, DelayLine64, SvfMode, ZdfSvf, validate_block_finite};
    pub use crate::expr::{ExprEvalError, ExprOp, ExprProgram};
    pub use crate::math::{
        DENORMAL_THRESHOLD_F32, DENORMAL_THRESHOLD_F64, PI, REF_PRESSURE_PA, STD_PRESSURE_KPA,
        TAU, clamp, db_to_lin, equal_power_pan, flush_denormal_f32, flush_denormal_f64, lerp,
        lin_to_db, pa_to_spl, speed_of_sound_mps, spl_to_pa,
    };
    pub use crate::node::{
        DspError, DspNode, PeriodicSource, PrepareContext, ProcessContext,
    };
    pub use crate::oversample::{
        OversampleFactor, Oversampler, SubsteppedNode, SubsteppedProcessor,
    };
    pub use crate::rng::NodeRng;
    pub use crate::signal::{
        AudioBuf, AudioSlice, AudioSliceMut, BlockEvent, ChannelCount, DEFAULT_BLOCK_SIZE,
        EventPayload, MAX_BLOCK_SIZE, NodeCategory, NodeDescriptor, PortDirection, PortSpec,
        PortType, SampleRate, SignalDomain,
    };
    pub use crate::smoother::{LinearRampSmoother, OnePoleSmoother};
}
