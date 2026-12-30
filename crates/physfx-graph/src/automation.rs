//! Zero-allocation continuous automation curve evaluator and validator.
//!
//! Supports all five [`AutomationCurve`] interpolation modes (`Step`, `Linear`, `Exp`,
//! `Smoothstep`, and monotone non-overshooting Fritsch-Carlson `Cubic`) with deterministic
//! pure-Rust `libm` math via [`physfx_core::math`].

use physfx_core::math::{clamp, exp, fabs, lerp, ln};

use crate::GraphError;
use crate::schema::{AutomationCurve, AutomationLane};

/// Parsed automation target path (`macros.<name>` or `nodes.<id>.params.<param>`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AutomationTarget {
    Macro(String),
    NodeParam { node_id: String, param: String },
}

/// Parses an automation target string, explicitly rejecting init-time `config` fields.
pub fn parse_automation_target(
    target: &str,
    json_pointer: &str,
) -> Result<AutomationTarget, GraphError> {
    if let Some(macro_name) = target.strip_prefix("macros.") {
        if macro_name.is_empty() || macro_name.contains('.') {
            return Err(GraphError::SchemaValidation {
                json_pointer: json_pointer.to_string(),
                message: format!(
                    "invalid macro automation target `{target}`; expected `macros.<name>`"
                ),
                suggestion: None,
            });
        }
        return Ok(AutomationTarget::Macro(macro_name.to_string()));
    }

    if let Some(rest) = target.strip_prefix("nodes.") {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() >= 2 && parts[1] == "config" {
            return Err(GraphError::SchemaValidation {
                json_pointer: json_pointer.to_string(),
                message: format!(
                    "cannot automate init-time `config` field `{target}`; only `macros.<name>` or `nodes.<id>.params.<param>` may be automated"
                ),
                suggestion: None,
            });
        }
        if parts.len() == 3 && parts[1] == "params" && !parts[0].is_empty() && !parts[2].is_empty()
        {
            return Ok(AutomationTarget::NodeParam {
                node_id: parts[0].to_string(),
                param: parts[2].to_string(),
            });
        }
        return Err(GraphError::SchemaValidation {
            json_pointer: json_pointer.to_string(),
            message: format!(
                "invalid node automation target `{target}`; expected `nodes.<id>.params.<param>`"
            ),
            suggestion: None,
        });
    }

    Err(GraphError::SchemaValidation {
        json_pointer: json_pointer.to_string(),
        message: format!(
            "invalid automation target `{target}`; expected `macros.<name>` or `nodes.<id>.params.<param>`"
        ),
        suggestion: None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CompiledPoint {
    time_s: f64,
    value: f64,
    curve: AutomationCurve,
    /// Outgoing derivative dy/dt used when this point starts a `Cubic` segment.
    tangent_out: f64,
    /// Incoming derivative dy/dt used when the previous segment is `Cubic`.
    tangent_in: f64,
}

/// Pre-validated, zero-allocation automation curve lane.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledAutomationLane {
    target: AutomationTarget,
    points: Vec<CompiledPoint>,
}

impl CompiledAutomationLane {
    /// Validates an [`AutomationLane`] and precomputes monotone cubic tangents.
    pub fn compile(lane: &AutomationLane, lane_index: usize) -> Result<Self, GraphError> {
        let target_ptr = format!("/automation/{lane_index}/target");
        let target = parse_automation_target(&lane.target, &target_ptr)?;

        if lane.points.is_empty() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/automation/{lane_index}/points"),
                message: format!(
                    "automation lane `{}` must contain at least one breakpoint",
                    lane.target
                ),
                suggestion: None,
            });
        }

        let mut prev_t: Option<f64> = None;
        let mut points = Vec::with_capacity(lane.points.len());

        for (j, pt) in lane.points.iter().enumerate() {
            let time_ptr = format!("/automation/{lane_index}/points/{j}/time_s");
            if !pt.time_s.is_finite() || pt.time_s < 0.0 {
                return Err(GraphError::SchemaValidation {
                    json_pointer: time_ptr,
                    message: format!(
                        "automation point time_s must be finite and >= 0.0, got {}",
                        pt.time_s
                    ),
                    suggestion: None,
                });
            }
            if let Some(prev) = prev_t
                && pt.time_s < prev
            {
                return Err(GraphError::SchemaValidation {
                    json_pointer: time_ptr,
                    message: format!(
                        "automation points must have monotonically non-decreasing time_s ({} < {})",
                        pt.time_s, prev
                    ),
                    suggestion: None,
                });
            }
            if !pt.value.is_finite() {
                return Err(GraphError::SchemaValidation {
                    json_pointer: format!("/automation/{lane_index}/points/{j}/value"),
                    message: format!("automation point value must be finite, got {}", pt.value),
                    suggestion: None,
                });
            }
            prev_t = Some(pt.time_s);
            points.push(CompiledPoint {
                time_s: pt.time_s,
                value: pt.value,
                curve: pt.curve,
                tangent_out: 0.0,
                tangent_in: 0.0,
            });
        }

        compute_monotone_cubic_tangents(&mut points);

        Ok(Self { target, points })
    }

    /// Returns the parsed automation target.
    pub fn target(&self) -> &AutomationTarget {
        &self.target
    }

    /// Returns the number of breakpoints in this lane.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if the lane has no breakpoints (never true for a validated lane).
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Evaluates the automation curve at `time_s` with **zero heap allocations**.
    ///
    /// - Before the first breakpoint, clamps to the first point's value.
    /// - At or after the last breakpoint, clamps to the last point's value.
    /// - Coincident timestamps (`t_i == t_{i+1}`) are evaluated right-continuously.
    #[inline]
    pub fn eval(&self, time_s: f64) -> f64 {
        let n = self.points.len();
        debug_assert!(n > 0);
        if n == 1 || time_s.is_nan() {
            return self.points[0].value;
        }
        if time_s.is_infinite() {
            return if time_s.is_sign_positive() {
                self.points[n - 1].value
            } else {
                self.points[0].value
            };
        }

        // First index with point.time_s > time_s (right-continuous at breakpoints).
        let idx = self.points.partition_point(|p| p.time_s <= time_s);
        if idx == 0 {
            return self.points[0].value;
        }
        if idx >= n {
            return self.points[n - 1].value;
        }

        let p0 = self.points[idx - 1];
        let p1 = self.points[idx];
        let dt = p1.time_s - p0.time_s;
        if dt <= 0.0 || p0.value == p1.value {
            return p0.value;
        }

        let u = clamp((time_s - p0.time_s) / dt, 0.0, 1.0);
        if u == 0.0 {
            return p0.value;
        }
        if u == 1.0 {
            return p1.value;
        }

        match p0.curve {
            AutomationCurve::Step => p0.value,
            AutomationCurve::Linear => lerp(p0.value, p1.value, u),
            AutomationCurve::Exp => {
                if p0.value > 0.0 && p1.value > 0.0 {
                    exp(lerp(ln(p0.value), ln(p1.value), u))
                } else {
                    // Safe fallback when endpoints are non-positive or cross zero.
                    lerp(p0.value, p1.value, u)
                }
            }
            AutomationCurve::Smoothstep => {
                let s = u * u * (3.0 - 2.0 * u);
                lerp(p0.value, p1.value, s)
            }
            AutomationCurve::Cubic => {
                let u2 = u * u;
                let u3 = u2 * u;
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = u3 - 2.0 * u2 + u;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = u3 - u2;
                let y = h00 * p0.value
                    + h10 * dt * p0.tangent_out
                    + h01 * p1.value
                    + h11 * dt * p1.tangent_in;
                let lo = if p0.value < p1.value {
                    p0.value
                } else {
                    p1.value
                };
                let hi = if p0.value > p1.value {
                    p0.value
                } else {
                    p1.value
                };
                clamp(y, lo, hi)
            }
        }
    }
}

/// Computes Fritsch-Carlson / PCHIP monotone piecewise cubic Hermite tangents over contiguous
/// runs of strictly increasing timestamps (breaking cleanly at vertical jumps where `dt == 0`).
fn compute_monotone_cubic_tangents(points: &mut [CompiledPoint]) {
    let n = points.len();
    if n < 2 {
        return;
    }

    let mut run_start = 0usize;
    while run_start < n {
        let mut run_end = run_start;
        while run_end + 1 < n && points[run_end + 1].time_s > points[run_end].time_s {
            run_end += 1;
        }
        let run_len = run_end - run_start + 1;
        if run_len >= 2 {
            compute_run_pchip(&mut points[run_start..=run_end]);
        }
        run_start = run_end + 1;
    }
}

fn compute_run_pchip(run: &mut [CompiledPoint]) {
    let k = run.len();
    let seg_count = k - 1;
    let mut h = Vec::with_capacity(seg_count);
    let mut delta = Vec::with_capacity(seg_count);

    for i in 0..seg_count {
        let dt = run[i + 1].time_s - run[i].time_s;
        h.push(dt);
        delta.push((run[i + 1].value - run[i].value) / dt);
    }

    let mut m = vec![0.0f64; k];
    if seg_count == 1 {
        m[0] = delta[0];
        m[1] = delta[0];
    } else {
        // Interior knots: Brodlie weighted harmonic mean (strictly monotone).
        for i in 1..seg_count {
            let d0 = delta[i - 1];
            let d1 = delta[i];
            if d0 * d1 <= 0.0 {
                m[i] = 0.0;
            } else {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                m[i] = (w1 + w2) / (w1 / d0 + w2 / d1);
            }
        }

        // Left endpoint: non-overshooting one-sided 3-point formula.
        m[0] = pchip_endpoint_slope(h[0], h[1], delta[0], delta[1]);

        // Right endpoint: symmetric one-sided 3-point formula.
        let last = seg_count - 1;
        m[k - 1] = pchip_endpoint_slope(h[last], h[last - 1], delta[last], delta[last - 1]);
    }

    // Store outgoing/incoming tangents on each point in this run.
    for i in 0..seg_count {
        run[i].tangent_out = m[i];
        run[i + 1].tangent_in = m[i + 1];
    }
}

fn pchip_endpoint_slope(h0: f64, h1: f64, d0: f64, d1: f64) -> f64 {
    if d0 == 0.0 {
        return 0.0;
    }
    let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if s * d0 <= 0.0 {
        return 0.0;
    }
    let limit = 3.0 * fabs(d0);
    if fabs(s) > limit {
        s = if d0 > 0.0 { limit } else { -limit };
    }
    s
}
