//! Deterministic variation jitter validator and resolver (Section 3.5).
//!
//! Supports all three canonical `variations.jitter` target forms:
//! - `macros.<macro_name>`
//! - `nodes.<node_id>.params.<param_name>`
//! - `events.<event_id>.time_s`
//!
//! Every jitter rule draws from its own domain-separated PRNG stream via
//! [`NodeRng::for_jitter`], ensuring adding, removing, or reordering unrelated jitter
//! rules never perturbs another rule's resolved value. All transcendental math routes
//! strictly through pure-Rust [`physfx_core::math`] (`libm`).

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::math::{clamp, exp, ln};
use physfx_core::rng::NodeRng;

use crate::GraphError;
use crate::registry::suggest_nearest;
use crate::schema::{JitterDistribution, Patch};
use crate::validate::{ValidatedEvent, ValidatedNode, ValidatedPatch, escape_json_pointer};

/// Syntactically parsed variation jitter target path.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ParsedJitterTarget {
    Macro(String),
    NodeParam { node_id: String, param: String },
    EventTime { event_id: String },
}

/// Validated variation jitter target resolved against patch macros, nodes, or events.
#[derive(Clone, Debug, PartialEq)]
pub enum JitterTarget {
    Macro {
        name: String,
        slot: u16,
        min: f64,
        max: f64,
    },
    NodeParam {
        node_id: String,
        param: String,
        min: f64,
        max: f64,
    },
    EventTime {
        event_index: usize,
        event_id: String,
    },
}

/// Mutually exclusive jitter range magnitude (either relative fraction or absolute delta).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JitterRange {
    /// Relative fractional range (e.g., `0.08` for ±8%).
    Pct(f64),
    /// Absolute range in target physical units (e.g., `0.005` seconds).
    Abs(f64),
}

/// Validated variation jitter rule.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedJitterRule {
    pub raw_target: String,
    pub target: JitterTarget,
    pub distribution: JitterDistribution,
    pub range_pct: Option<f64>,
    pub range_abs: Option<f64>,
}

impl ValidatedJitterRule {
    /// Returns the validated mutually exclusive range (`Pct` or `Abs`).
    #[inline]
    pub fn range(&self) -> JitterRange {
        match (self.range_pct, self.range_abs) {
            (Some(pct), None) => JitterRange::Pct(pct),
            (None, Some(abs)) => JitterRange::Abs(abs),
            _ => unreachable!("validated jitter rule has exactly one of range_pct or range_abs"),
        }
    }

    /// Returns the clamping bounds `[min, max]` for this target.
    #[inline]
    pub fn bounds(&self, duration_s: f64) -> (f64, f64) {
        match &self.target {
            JitterTarget::Macro { min, max, .. } | JitterTarget::NodeParam { min, max, .. } => {
                (*min, *max)
            }
            JitterTarget::EventTime { .. } => (0.0, duration_s),
        }
    }
}

/// Complete deterministic result of resolving variation jitter against a [`ValidatedPatch`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedJitter {
    /// Effective global seed used for both jitter and per-node PRNG derivation.
    pub effective_seed: u64,
    /// Resolved initial macro values indexed by macro slot.
    pub macro_values: Vec<f64>,
    /// Resolved initial parameter values per node (`node_id -> (param_name -> value)`).
    pub node_params: BTreeMap<String, BTreeMap<String, f64>>,
    /// Resolved event trigger times aligned 1:1 with [`ValidatedPatch::events`].
    pub event_times: Vec<f64>,
    /// Resolved event trigger times keyed by `event_id` in deterministic sorted order.
    pub event_times_by_id: BTreeMap<String, f64>,
    /// Final clamped values for every applied jitter rule (`rule.raw_target -> value`).
    /// Empty when `apply_jitter == false` or when no jitter rules are declared.
    pub jitter_values: BTreeMap<String, f64>,
}

/// Parses a `variations.jitter[].target` string into a [`ParsedJitterTarget`],
/// explicitly rejecting init-time `config` paths and malformed target syntax.
pub fn parse_jitter_target(
    target: &str,
    json_pointer: &str,
) -> Result<ParsedJitterTarget, GraphError> {
    if let Some(macro_name) = target.strip_prefix("macros.") {
        if macro_name.is_empty() || macro_name.contains('.') {
            return Err(GraphError::SchemaValidation {
                json_pointer: json_pointer.to_string(),
                message: format!(
                    "invalid macro jitter target `{target}`; expected `macros.<name>`"
                ),
                suggestion: None,
            });
        }
        return Ok(ParsedJitterTarget::Macro(macro_name.to_string()));
    }

    if let Some(rest) = target.strip_prefix("nodes.") {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() >= 2 && parts[1] == "config" {
            return Err(GraphError::SchemaValidation {
                json_pointer: json_pointer.to_string(),
                message: format!(
                    "cannot jitter init-time `config` field `{target}`; only `macros.<name>`, `nodes.<id>.params.<param>`, or `events.<id>.time_s` may be jittered"
                ),
                suggestion: None,
            });
        }
        if parts.len() == 3 && parts[1] == "params" && !parts[0].is_empty() && !parts[2].is_empty()
        {
            return Ok(ParsedJitterTarget::NodeParam {
                node_id: parts[0].to_string(),
                param: parts[2].to_string(),
            });
        }
        let suggestion = if parts.len() == 3
            && !parts[0].is_empty()
            && !parts[2].is_empty()
            && suggest_nearest(parts[1], ["params"]).is_some()
        {
            Some(format!("nodes.{}.params.{}", parts[0], parts[2]))
        } else {
            None
        };
        return Err(GraphError::SchemaValidation {
            json_pointer: json_pointer.to_string(),
            message: format!(
                "invalid node jitter target `{target}`; expected `nodes.<id>.params.<param>`"
            ),
            suggestion,
        });
    }

    if let Some(rest) = target.strip_prefix("events.") {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() == 2 && !parts[0].is_empty() && parts[1] == "time_s" {
            return Ok(ParsedJitterTarget::EventTime {
                event_id: parts[0].to_string(),
            });
        }
        if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            return Err(GraphError::SchemaValidation {
                json_pointer: json_pointer.to_string(),
                message: format!(
                    "unsupported event jitter field `{}`; only `events.<event_id>.time_s` is supported",
                    parts[1]
                ),
                suggestion: Some(format!("events.{}.time_s", parts[0])),
            });
        }
        return Err(GraphError::SchemaValidation {
            json_pointer: json_pointer.to_string(),
            message: format!(
                "invalid event jitter target `{target}`; expected `events.<event_id>.time_s`"
            ),
            suggestion: None,
        });
    }

    Err(GraphError::SchemaValidation {
        json_pointer: json_pointer.to_string(),
        message: format!(
            "invalid jitter target `{target}`; expected `macros.<name>`, `nodes.<id>.params.<param>`, or `events.<id>.time_s`"
        ),
        suggestion: None,
    })
}

/// Strictly validates all `variations.jitter` rules against resolved patch macros, nodes,
/// config keys, and events, emitting [`GraphError::SchemaValidation`] (Exit Code 3) with
/// RFC 6901 JSON Pointers (`/variations/jitter/<i>/...`) and Levenshtein typo suggestions.
pub fn validate_jitter_rules(
    patch: &Patch,
    macro_slots: &BTreeMap<String, u16>,
    macro_bounds: &[(f64, f64)],
    nodes: &BTreeMap<String, ValidatedNode>,
    config_keys_by_node: &BTreeMap<String, BTreeSet<String>>,
    events: &[ValidatedEvent],
) -> Result<Vec<ValidatedJitterRule>, GraphError> {
    let Some(variations) = &patch.variations else {
        return Ok(Vec::new());
    };

    let mut rules = Vec::with_capacity(variations.jitter.len());
    let mut seen_targets: BTreeSet<String> = BTreeSet::new();

    for (i, rule) in variations.jitter.iter().enumerate() {
        let rule_ptr = format!("/variations/jitter/{i}");
        let target_ptr = format!("/variations/jitter/{i}/target");

        // 1. Validate range specification: exactly one of `range_pct` or `range_abs` must be `Some`,
        //    and its value must be finite and >= 0.0.
        match (rule.range_pct, rule.range_abs) {
            (None, None) => {
                return Err(GraphError::SchemaValidation {
                    json_pointer: rule_ptr,
                    message: "jitter rule must specify exactly one of `range_pct` or `range_abs`"
                        .to_string(),
                    suggestion: None,
                });
            }
            (Some(_), Some(_)) => {
                return Err(GraphError::SchemaValidation {
                    json_pointer: rule_ptr,
                    message: "jitter rule cannot specify both `range_pct` and `range_abs`; specify exactly one"
                        .to_string(),
                    suggestion: None,
                });
            }
            (Some(pct), None) => {
                if !pct.is_finite() || pct < 0.0 {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: format!("/variations/jitter/{i}/range_pct"),
                        message: format!("range_pct must be finite and >= 0.0, got {pct}"),
                        suggestion: None,
                    });
                }
            }
            (None, Some(abs)) => {
                if !abs.is_finite() || abs < 0.0 {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: format!("/variations/jitter/{i}/range_abs"),
                        message: format!("range_abs must be finite and >= 0.0, got {abs}"),
                        suggestion: None,
                    });
                }
            }
        }

        // 2. Parse target path syntax (rejecting `nodes.<id>.config.*` and invalid forms).
        let parsed = parse_jitter_target(&rule.target, &target_ptr)?;

        // 3. Resolve target against declared macros, nodes/params, or events.
        let target = match parsed {
            ParsedJitterTarget::Macro(macro_name) => {
                let Some(&slot) = macro_slots.get(&macro_name) else {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!("jitter targets unknown macro `{macro_name}`"),
                        suggestion: suggest_nearest(
                            &macro_name,
                            macro_slots.keys().map(String::as_str),
                        )
                        .map(|s| format!("macros.{s}")),
                    });
                };
                let (min, max) = macro_bounds[slot as usize];
                JitterTarget::Macro {
                    name: macro_name,
                    slot,
                    min,
                    max,
                }
            }
            ParsedJitterTarget::NodeParam { node_id, param } => {
                let Some(node) = nodes.get(&node_id) else {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!("jitter targets unknown node `{node_id}`"),
                        suggestion: suggest_nearest(&node_id, nodes.keys().map(String::as_str))
                            .map(|s| format!("nodes.{s}.params.{param}")),
                    });
                };
                let Some(&meta) = node.param_metas.get(&param) else {
                    if config_keys_by_node
                        .get(&node_id)
                        .is_some_and(|keys| keys.contains(&param))
                    {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: target_ptr,
                            message: format!(
                                "cannot jitter init-time `config` field `{param}` on node `{node_id}`; only modulatable `params` may be jittered"
                            ),
                            suggestion: None,
                        });
                    }
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!(
                            "jitter targets unknown param `{param}` on node `{node_id}`"
                        ),
                        suggestion: suggest_nearest(
                            &param,
                            node.param_metas.keys().map(String::as_str),
                        )
                        .map(|s| format!("nodes.{node_id}.params.{s}")),
                    });
                };
                JitterTarget::NodeParam {
                    node_id,
                    param,
                    min: meta.min,
                    max: meta.max,
                }
            }
            ParsedJitterTarget::EventTime { event_id } => {
                let mut matches = events
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, e)| (e.id == event_id).then_some(idx));
                let Some(event_index) = matches.next() else {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!("jitter targets unknown event `{event_id}`"),
                        suggestion: suggest_nearest(
                            &event_id,
                            events.iter().map(|e| e.id.as_str()),
                        )
                        .map(|s| format!("events.{s}.time_s")),
                    });
                };
                if matches.next().is_some() {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!(
                            "ambiguous jitter target `{}`: multiple events share id `{event_id}`",
                            rule.target
                        ),
                        suggestion: None,
                    });
                }
                JitterTarget::EventTime {
                    event_index,
                    event_id,
                }
            }
        };

        // 4. Reject duplicate rules targeting the exact same canonical path.
        if !seen_targets.insert(rule.target.clone()) {
            return Err(GraphError::SchemaValidation {
                json_pointer: target_ptr,
                message: format!("duplicate jitter rule targeting `{}`", rule.target),
                suggestion: None,
            });
        }

        // 5. Validate target bounds and distribution compatibility (`LogNormal` requires
        //    finite non-negative bounds with max > 0.0).
        let (min, max) = match &target {
            JitterTarget::Macro { min, max, .. } | JitterTarget::NodeParam { min, max, .. } => {
                (*min, *max)
            }
            JitterTarget::EventTime { .. } => (0.0, patch.render.duration_s),
        };
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(GraphError::SchemaValidation {
                json_pointer: target_ptr,
                message: format!(
                    "jitter target `{}` has invalid physical bounds [{min}..={max}]",
                    rule.target
                ),
                suggestion: None,
            });
        }
        if rule.distribution == JitterDistribution::LogNormal && (min < 0.0 || max <= 0.0) {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/variations/jitter/{i}/distribution"),
                message: format!(
                    "log_normal jitter distribution on `{}` requires non-negative finite bounds with max > 0.0, got [{min}..={max}]",
                    rule.target
                ),
                suggestion: Some("normal_clamped".to_string()),
            });
        }

        rules.push(ValidatedJitterRule {
            raw_target: rule.target.clone(),
            target,
            distribution: rule.distribution,
            range_pct: rule.range_pct,
            range_abs: rule.range_abs,
        });
    }

    Ok(rules)
}

/// Draws a single deterministic jittered sample from `rng` using pure-Rust
/// [`physfx_core::math`] primitives (`clamp`, `exp`, `ln`).
///
/// Exact formulas (Section 3.5):
/// - `Uniform`: `u = rng.next_bipolar_f64()` in `[-1, 1]`;
///   `Pct(p)` -> `base * (1.0 + u * p)`, `Abs(a)` -> `base + u * a`.
/// - `NormalClamped`: `z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0)`;
///   `Pct(p)` -> `base * (1.0 + z * p)`, `Abs(a)` -> `base + z * a`.
/// - `LogNormal`: `z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0)`;
///   for `base > 0.0`: `scale = exp(ln(1.0 + p) * z)` (for `Pct(p)`) or
///   `exp(ln(1.0 + a / base) * z)` (for `Abs(a)`), returning `base * scale`.
///   Safely falls back to `NormalClamped` when `base <= 0.0`.
pub fn apply_jitter_sample(
    base: f64,
    distribution: JitterDistribution,
    range: JitterRange,
    rng: &mut NodeRng,
) -> f64 {
    match range {
        JitterRange::Pct(0.0) | JitterRange::Abs(0.0) => return base,
        _ => {}
    }

    match distribution {
        JitterDistribution::Uniform => {
            let u = rng.next_bipolar_f64();
            match range {
                JitterRange::Pct(pct) => base * (1.0 + u * pct),
                JitterRange::Abs(abs) => base + u * abs,
            }
        }
        JitterDistribution::NormalClamped => {
            let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
            match range {
                JitterRange::Pct(pct) => base * (1.0 + z * pct),
                JitterRange::Abs(abs) => base + z * abs,
            }
        }
        JitterDistribution::LogNormal => {
            let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
            if base > 0.0 {
                if z == 0.0 {
                    return base;
                }
                let scale = match range {
                    JitterRange::Pct(pct) => exp(ln(1.0 + pct) * z),
                    JitterRange::Abs(abs) => exp(ln(1.0 + abs / base) * z),
                };
                base * scale
            } else {
                // Safe fallback to NormalClamped when base <= 0.0.
                match range {
                    JitterRange::Pct(pct) => base * (1.0 + z * pct),
                    JitterRange::Abs(abs) => base + z * abs,
                }
            }
        }
    }
}

/// Clamps a jittered value strictly to `[min, max]`, guarding against `NaN` and `-0.0`.
#[inline]
pub fn clamp_jittered(value: f64, fallback_base: f64, min: f64, max: f64) -> f64 {
    let finite_or_inf = if value.is_nan() { fallback_base } else { value };
    let clamped = clamp(finite_or_inf, min, max);
    if clamped == 0.0 { 0.0 } else { clamped }
}

/// Resolves variation jitter for a [`ValidatedPatch`] in exact Section 3.5 order:
///
/// 1. Starts from post-override macro values and post-expression nominal node parameters.
/// 2. When `apply_jitter == true` and jitter rules are present:
///    - Applies `macros.*` jitter rules with `NodeRng::for_jitter(effective_seed, target, variation_index)`
///      and clamps each macro to `[MacroSpec.min, MacroSpec.max]`.
///    - Re-evaluates dependent node param expressions referencing any jittered macro and clamps
///      their results to `[ParamSpecMeta.min, ParamSpecMeta.max]`.
///    - Applies `nodes.<id>.params.<param>` jitter rules (clamped to `[ParamSpecMeta.min, ParamSpecMeta.max]`)
///      and `events.<id>.time_s` jitter rules (clamped to `[0.0, validated.duration_s]`).
/// 3. Records all applied jitter target values in `jitter_values` (empty when `apply_jitter == false`)
///    and all resolved event times in `event_times_by_id`.
pub fn resolve_jitter(
    validated: &ValidatedPatch,
    effective_seed: u64,
    variation_index: u32,
    apply_jitter: bool,
) -> Result<ResolvedJitter, GraphError> {
    let mut macro_values = validated.macro_values.clone();
    let mut node_params: BTreeMap<String, BTreeMap<String, f64>> = validated
        .nodes
        .iter()
        .map(|(id, n)| (id.clone(), n.resolved_params.clone()))
        .collect();
    let mut event_times: Vec<f64> = validated.events.iter().map(|e| e.time_s).collect();
    let mut jitter_values: BTreeMap<String, f64> = BTreeMap::new();

    if apply_jitter && !validated.jitter_rules.is_empty() {
        // Step 3a: Apply macro jitter rules first so dependent expressions re-evaluate cleanly.
        let mut jittered_macro_slots: BTreeSet<u16> = BTreeSet::new();
        for rule in &validated.jitter_rules {
            if let JitterTarget::Macro { slot, min, max, .. } = &rule.target {
                let mut rng =
                    NodeRng::for_jitter(effective_seed, &rule.raw_target, variation_index);
                let base = macro_values[*slot as usize];
                let sample = apply_jitter_sample(base, rule.distribution, rule.range(), &mut rng);
                let resolved = clamp_jittered(sample, base, *min, *max);
                macro_values[*slot as usize] = resolved;
                jitter_values.insert(rule.raw_target.clone(), resolved);
                jittered_macro_slots.insert(*slot);
            }
        }

        // Step 3b: Re-evaluate node param expressions that reference any jittered macro,
        // clamping to physical parameter bounds before applying direct node-param jitter.
        if !jittered_macro_slots.is_empty() {
            for expr in &validated.param_exprs {
                if !expr
                    .expr
                    .used_macros
                    .iter()
                    .any(|slot| jittered_macro_slots.contains(slot))
                {
                    continue;
                }
                let val =
                    expr.expr
                        .program
                        .eval(&macro_values)
                        .map_err(|e| GraphError::Expression {
                            json_pointer: format!(
                                "/nodes/{}/params/{}",
                                escape_json_pointer(&expr.node_id),
                                escape_json_pointer(&expr.param_name)
                            ),
                            message: format!("failed evaluating jittered macro expression: {e}"),
                        })?;
                if let Some(params) = node_params.get_mut(&expr.node_id) {
                    params.insert(
                        expr.param_name.clone(),
                        clamp_jittered(val, val, expr.min, expr.max),
                    );
                }
            }
        }

        // Step 3c: Apply direct node-param and event-timing jitter rules.
        for rule in &validated.jitter_rules {
            match &rule.target {
                JitterTarget::Macro { .. } => {}
                JitterTarget::NodeParam {
                    node_id,
                    param,
                    min,
                    max,
                } => {
                    let mut rng =
                        NodeRng::for_jitter(effective_seed, &rule.raw_target, variation_index);
                    if let Some(params) = node_params.get_mut(node_id)
                        && let Some(val) = params.get_mut(param)
                    {
                        let base = *val;
                        let sample =
                            apply_jitter_sample(base, rule.distribution, rule.range(), &mut rng);
                        let resolved = clamp_jittered(sample, base, *min, *max);
                        *val = resolved;
                        jitter_values.insert(rule.raw_target.clone(), resolved);
                    }
                }
                JitterTarget::EventTime { event_index, .. } => {
                    let mut rng =
                        NodeRng::for_jitter(effective_seed, &rule.raw_target, variation_index);
                    let base = event_times[*event_index];
                    let sample =
                        apply_jitter_sample(base, rule.distribution, rule.range(), &mut rng);
                    let resolved = clamp_jittered(sample, base, 0.0, validated.duration_s);
                    event_times[*event_index] = resolved;
                    jitter_values.insert(rule.raw_target.clone(), resolved);
                }
            }
        }
    }

    let event_times_by_id: BTreeMap<String, f64> = validated
        .events
        .iter()
        .enumerate()
        .map(|(idx, ev)| (ev.id.clone(), event_times[idx]))
        .collect();

    Ok(ResolvedJitter {
        effective_seed,
        macro_values,
        node_params,
        event_times,
        event_times_by_id,
        jitter_values,
    })
}
