//! Zero-allocation symmetric linear-phase Polyphase Half-Band FIR oversampling (2x / 4x / 8x)
//! and [`SubsteppedNode`] wrapper with exact integer PDC latency reporting.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::math::flush_denormal_f64;
use crate::node::{DspError, DspNode, PeriodicSource, PrepareContext, ProcessContext};
use crate::signal::{AudioSlice, AudioSliceMut, NodeDescriptor, SampleRate};

/// Supported localized oversampling factors for nonlinear physical nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OversampleFactor {
    #[default]
    X1 = 1,
    X2 = 2,
    X4 = 4,
    X8 = 8,
}

impl OversampleFactor {
    #[inline]
    pub const fn factor(self) -> usize {
        self as usize
    }

    /// Exact round-trip (upsample + downsample) algorithmic latency in base-rate samples.
    #[inline]
    pub const fn round_trip_latency_samples(self) -> usize {
        match self {
            Self::X1 => 0,
            Self::X2 => 15,
            Self::X4 => 23,
            Self::X8 => 27,
        }
    }
}

/// 31-tap Kaiser ($\beta = 8.5$) symmetric half-band FIR odd-offset taps ($k = \pm 1, \pm 3, \dots, \pm 15$).
///
/// Properties:
/// - Exact DC gain = `1.0` (with center tap `h[15] = 0.5`).
/// - Stopband rejection $> 91\text{ dB}$ for $f \ge 0.35 f_s$ ($> 100\text{ dB}$ near Nyquist).
/// - Exact linear phase (zero phase distortion on shock fronts and ballistic N-waves).
const HB31_ODD_TAPS: [f64; 8] = [
    3.126_929_042_535_008e-1,    // k = +-1
    -9.030_448_489_275_615e-2,   // k = +-3
    4.036_219_779_069_397e-2,    // k = +-5
    -1.814_484_155_598_336_2e-2, // k = +-7
    7.254_618_576_925_938_5e-3,  // k = +-9
    -2.328_433_331_169_651e-3,   // k = +-11
    4.991_001_722_697_96e-4,     // k = +-13
    -3.106_101_348_136_364e-5,   // k = +-15
];

/// Single-channel 2x polyphase linear-phase half-band upsampler (fixed stack state, zero alloc).
#[derive(Clone, Debug)]
struct HalfBandUp2x {
    hist: [f64; 16],
    pos: usize,
}

impl Default for HalfBandUp2x {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfBandUp2x {
    const fn new() -> Self {
        Self {
            hist: [0.0; 16],
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0;
    }

    /// Upsamples one input sample into two consecutive 2x-rate samples `[even, odd]`.
    #[inline]
    fn process_sample(&mut self, x: f64) -> [f64; 2] {
        self.hist[self.pos] = flush_denormal_f64(x);
        let p = self.pos;
        // Even polyphase branch: symmetric sum of 8 pairs around delay 7.5.
        // h[0]=taps[7], h[2]=taps[6], ..., h[14]=taps[0], h[16]=taps[0], ..., h[30]=taps[7].
        let mut acc = 0.0;
        for (i, &c) in HB31_ODD_TAPS.iter().enumerate() {
            // Pair around center (delay 7 and 8 for i=0, delay 6 and 9 for i=1, ..., delay 0 and 15 for i=7).
            let d_lo = 7 - i;
            let d_hi = 8 + i;
            let s_lo = self.hist[p.wrapping_sub(d_lo) & 15];
            let s_hi = self.hist[p.wrapping_sub(d_hi) & 15];
            acc += c * (s_lo + s_hi);
        }
        // Gain of 2.0 compensates zero-stuffing energy loss.
        let y_even = 2.0 * acc;
        // Odd polyphase branch: 2.0 * h[15] * x[m - 7] = x[m - 7].
        let y_odd = self.hist[p.wrapping_sub(7) & 15];
        self.pos = (self.pos + 1) & 15;
        [y_even, y_odd]
    }
}

/// Single-channel 2x polyphase linear-phase half-band downsampler (fixed stack state, zero alloc).
#[derive(Clone, Debug)]
struct HalfBandDown2x {
    even_hist: [f64; 16],
    odd_hist: [f64; 16],
    pos: usize,
}

impl Default for HalfBandDown2x {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfBandDown2x {
    const fn new() -> Self {
        Self {
            even_hist: [0.0; 16],
            odd_hist: [0.0; 16],
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.even_hist.fill(0.0);
        self.odd_hist.fill(0.0);
        self.pos = 0;
    }

    /// Decimates two consecutive 2x-rate samples `[even, odd]` into one base-rate sample.
    #[inline]
    fn process_pair(&mut self, even: f64, odd: f64) -> f64 {
        let p = self.pos;
        self.even_hist[p] = flush_denormal_f64(even);
        self.odd_hist[p] = flush_denormal_f64(odd);

        let mut acc = 0.0;
        for (i, &c) in HB31_ODD_TAPS.iter().enumerate() {
            let d_lo = 7 - i;
            let d_hi = 8 + i;
            let s_lo = self.even_hist[p.wrapping_sub(d_lo) & 15];
            let s_hi = self.even_hist[p.wrapping_sub(d_hi) & 15];
            acc += c * (s_lo + s_hi);
        }
        // Center tap h[15] = 0.5 applied to v[2m - 15] = odd[m - 8].
        let y = acc + 0.5 * self.odd_hist[p.wrapping_sub(8) & 15];
        self.pos = (self.pos + 1) & 15;
        y
    }
}

/// Zero-allocation mono 1x/2x/4x/8x linear-phase polyphase half-band oversampler.
///
/// Allocates scratch buffers once in [`Oversampler::new`]; all block processing is zero-alloc
/// and reports exact integer round-trip PDC latency via [`Oversampler::latency_samples`].
#[derive(Clone, Debug)]
pub struct Oversampler {
    factor: OversampleFactor,
    up1: HalfBandUp2x,
    up2: HalfBandUp2x,
    up3: HalfBandUp2x,
    down1: HalfBandDown2x,
    down2: HalfBandDown2x,
    down3: HalfBandDown2x,
    /// 1-sample alignment registers ensuring exact integer base-rate latency for 4x and 8x cascades.
    align_2x: f64,
    align_4x: f64,
    scratch_2x: Vec<f64>,
    scratch_4x: Vec<f64>,
    scratch_8x: Vec<f64>,
}

impl Oversampler {
    /// Creates an oversampler pre-allocated for blocks up to `max_block_frames`.
    pub fn new(factor: OversampleFactor, max_block_frames: usize) -> Self {
        let n2 = if factor.factor() >= 2 {
            max_block_frames * 2
        } else {
            0
        };
        let n4 = if factor.factor() >= 4 {
            max_block_frames * 4
        } else {
            0
        };
        let n8 = if factor.factor() >= 8 {
            max_block_frames * 8
        } else {
            0
        };
        Self {
            factor,
            up1: HalfBandUp2x::new(),
            up2: HalfBandUp2x::new(),
            up3: HalfBandUp2x::new(),
            down1: HalfBandDown2x::new(),
            down2: HalfBandDown2x::new(),
            down3: HalfBandDown2x::new(),
            align_2x: 0.0,
            align_4x: 0.0,
            scratch_2x: vec![0.0; n2],
            scratch_4x: vec![0.0; n4],
            scratch_8x: vec![0.0; n8],
        }
    }

    pub fn reset(&mut self) {
        self.up1.reset();
        self.up2.reset();
        self.up3.reset();
        self.down1.reset();
        self.down2.reset();
        self.down3.reset();
        self.align_2x = 0.0;
        self.align_4x = 0.0;
        self.scratch_2x.fill(0.0);
        self.scratch_4x.fill(0.0);
        self.scratch_8x.fill(0.0);
    }

    #[inline]
    pub const fn factor(&self) -> OversampleFactor {
        self.factor
    }

    /// Exact round-trip group delay in base-rate samples for PDC alignment.
    #[inline]
    pub const fn latency_samples(&self) -> usize {
        self.factor.round_trip_latency_samples()
    }

    /// Upsamples `input` (`f32` base-rate slice), invokes `f` in-place on the oversampled `f64`
    /// buffer, and downsamples back into `output` (`f32` base-rate slice) with zero allocations.
    pub fn process_block<F>(&mut self, input: &[f32], output: &mut [f32], mut f: F)
    where
        F: FnMut(&mut [f64]),
    {
        let n = input.len();
        debug_assert_eq!(n, output.len());

        match self.factor {
            OversampleFactor::X1 => {
                // Process in small stack chunks of up to 64 to keep f64 internal precision with zero alloc.
                let mut chunk = [0.0f64; 64];
                let mut offset = 0;
                while offset < n {
                    let len = (n - offset).min(chunk.len());
                    for i in 0..len {
                        chunk[i] = input[offset + i] as f64;
                    }
                    f(&mut chunk[..len]);
                    for i in 0..len {
                        output[offset + i] = chunk[i] as f32;
                    }
                    offset += len;
                }
            }
            OversampleFactor::X2 => {
                let n2 = n * 2;
                for i in 0..n {
                    let [e, o] = self.up1.process_sample(input[i] as f64);
                    self.scratch_2x[2 * i] = e;
                    self.scratch_2x[2 * i + 1] = o;
                }
                f(&mut self.scratch_2x[..n2]);
                for i in 0..n {
                    let y = self
                        .down1
                        .process_pair(self.scratch_2x[2 * i], self.scratch_2x[2 * i + 1]);
                    output[i] = y as f32;
                }
            }
            OversampleFactor::X4 => {
                let n2 = n * 2;
                let n4 = n * 4;
                for i in 0..n {
                    let [e, o] = self.up1.process_sample(input[i] as f64);
                    self.scratch_2x[2 * i] = e;
                    self.scratch_2x[2 * i + 1] = o;
                }
                for i in 0..n2 {
                    let [e, o] = self.up2.process_sample(self.scratch_2x[i]);
                    self.scratch_4x[2 * i] = e;
                    self.scratch_4x[2 * i + 1] = o;
                }
                f(&mut self.scratch_4x[..n4]);
                for i in 0..n2 {
                    let d = self
                        .down2
                        .process_pair(self.scratch_4x[2 * i], self.scratch_4x[2 * i + 1]);
                    // 1-sample alignment delay at 2x rate brings inner latency from 7.5 to 8.0 base samples.
                    let aligned = self.align_2x;
                    self.align_2x = d;
                    self.scratch_2x[i] = aligned;
                }
                for i in 0..n {
                    let y = self
                        .down1
                        .process_pair(self.scratch_2x[2 * i], self.scratch_2x[2 * i + 1]);
                    output[i] = y as f32;
                }
            }
            OversampleFactor::X8 => {
                let n2 = n * 2;
                let n4 = n * 4;
                let n8 = n * 8;
                for i in 0..n {
                    let [e, o] = self.up1.process_sample(input[i] as f64);
                    self.scratch_2x[2 * i] = e;
                    self.scratch_2x[2 * i + 1] = o;
                }
                for i in 0..n2 {
                    let [e, o] = self.up2.process_sample(self.scratch_2x[i]);
                    self.scratch_4x[2 * i] = e;
                    self.scratch_4x[2 * i + 1] = o;
                }
                for i in 0..n4 {
                    let [e, o] = self.up3.process_sample(self.scratch_4x[i]);
                    self.scratch_8x[2 * i] = e;
                    self.scratch_8x[2 * i + 1] = o;
                }
                f(&mut self.scratch_8x[..n8]);
                for i in 0..n4 {
                    let d = self
                        .down3
                        .process_pair(self.scratch_8x[2 * i], self.scratch_8x[2 * i + 1]);
                    // 1-sample alignment delay at 4x rate brings 8x stage from 3.75 to 4.0 base samples.
                    let aligned = self.align_4x;
                    self.align_4x = d;
                    self.scratch_4x[i] = aligned;
                }
                for i in 0..n2 {
                    let d = self
                        .down2
                        .process_pair(self.scratch_4x[2 * i], self.scratch_4x[2 * i + 1]);
                    // 1-sample alignment delay at 2x rate brings 4x stage from 7.5 to 8.0 base samples.
                    let aligned = self.align_2x;
                    self.align_2x = d;
                    self.scratch_2x[i] = aligned;
                }
                for i in 0..n {
                    let y = self
                        .down1
                        .process_pair(self.scratch_2x[2 * i], self.scratch_2x[2 * i + 1]);
                    output[i] = y as f32;
                }
            }
        }
    }
}

/// Inner nonlinear processor trait wrapped by [`SubsteppedNode`].
///
/// Receives samples at the oversampled rate `base_sample_rate * oversample_factor`.
pub trait SubsteppedProcessor: Send {
    fn descriptor(&self) -> &'static NodeDescriptor;
    fn prepare(&mut self, ctx: &PrepareContext, substep_rate: SampleRate) -> Result<(), DspError>;
    fn reset(&mut self);
    fn process_substep(&mut self, sample: f64) -> f64;
    fn inner_latency_samples(&self) -> usize {
        0
    }
    fn param_id(&self, _name: &str) -> Option<usize> {
        None
    }
    fn set_param_by_id(&mut self, _id: usize, _value: f64) -> Result<(), DspError> {
        Err(DspError::UnknownParam("unknown param id"))
    }
    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        None
    }
}

/// Generic [`DspNode`] wrapper executing a mono [`SubsteppedProcessor`] inside a localized
/// 1x/2x/4x/8x polyphase half-band oversampling loop with exact PDC latency reporting.
pub struct SubsteppedNode<P: SubsteppedProcessor> {
    inner: P,
    factor: OversampleFactor,
    oversampler: Oversampler,
    zero_buf: Vec<f32>,
}

impl<P: SubsteppedProcessor> SubsteppedNode<P> {
    pub fn new(inner: P, factor: OversampleFactor) -> Self {
        Self {
            inner,
            factor,
            oversampler: Oversampler::new(factor, 0),
            zero_buf: Vec::new(),
        }
    }

    pub fn inner(&self) -> &P {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut P {
        &mut self.inner
    }
}

impl<P: SubsteppedProcessor> DspNode for SubsteppedNode<P> {
    fn descriptor(&self) -> &'static NodeDescriptor {
        self.inner.descriptor()
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        self.oversampler = Oversampler::new(self.factor, ctx.max_block_size);
        self.zero_buf = vec![0.0; ctx.max_block_size];
        let substep_rate = SampleRate(ctx.sample_rate.as_u32() * (self.factor.factor() as u32));
        self.inner.prepare(ctx, substep_rate)
    }

    fn reset(&mut self) {
        self.oversampler.reset();
        self.inner.reset();
    }

    fn latency_samples(&self) -> usize {
        self.oversampler.latency_samples()
            + (self.inner.inner_latency_samples() / self.factor.factor())
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.zero_buf.len() {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.zero_buf.len(),
            });
        }
        let out_slice = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: self.inner.descriptor().type_name,
            })?;
        let in_slice: &[f32] = match ctx.audio_in.first() {
            Some(AudioSlice::Mono(s)) => s,
            None => &self.zero_buf[..frames],
            Some(AudioSlice::Stereo(_, _)) => {
                return Err(DspError::PortMismatch {
                    node: self.inner.descriptor().type_name,
                });
            }
        };

        let inner = &mut self.inner;
        self.oversampler
            .process_block(&in_slice[..frames], &mut out_slice[..frames], |buf| {
                for s in buf.iter_mut() {
                    *s = inner.process_substep(*s);
                }
            });
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        self.inner.param_id(name)
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        self.inner.set_param_by_id(id, value)
    }

    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        self.inner.as_periodic()
    }
}
