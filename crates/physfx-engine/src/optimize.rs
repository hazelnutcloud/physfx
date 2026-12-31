//! Deterministic parallel reference-matching parameter optimizer (`physfx optimize`).
//!
//! Uses a pure-Rust `#![forbid(unsafe_code)]` CMA-ES implementation over normalized `[0, 1]^d`
//! bounds with `physfx_core::math::*` (`libm`), Jacobi symmetric eigendecomposition,
//! `NodeRng::derive_seed(seed, "optimize", "cmaes", 0)`, and parallel `rayon` candidate evaluation
//! minimizing the Section 7 composite perceptual loss:
//! `mr_stft_loss + log_mel_distance + envelope_l1_db`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use physfx_analysis::{AnalyzeOptions, ReferenceDiff, TelemetryReport};
use physfx_core::math::{clamp, exp, fabs, floor, ln, sqrt};
use physfx_core::rng::NodeRng;
use physfx_core::signal::SampleRate;
use physfx_graph::{
    GraphError, NodeRegistry, ParamValue, Patch, ValidatedPatch, escape_json_pointer,
    suggest_nearest,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::render::{render_patch_with_registry, render_validated_patch};
use crate::validate::check_resource_limits;
use crate::{EngineError, ExecutionControl, RenderRequest, ResourceLimits};

/// Penalty loss assigned to candidates whose render fails or yields non-finite metrics.
const PENALTY_LOSS: f64 = 1.0e9;

/// Initial normalized CMA-ES step size in `[0, 1]^d`.
const INITIAL_SIGMA: f64 = 0.30;

/// Lower and upper safety clamps for the CMA-ES step size in `[0, 1]^d`.
const MIN_SIGMA: f64 = 1.0e-6;
const MAX_SIGMA: f64 = 1.0;

/// Eigenvalue clamps keeping covariance `C = B D^2 B^T` strictly positive-definite.
const MIN_EIGENVALUE: f64 = 1.0e-16;
const MAX_EIGENVALUE: f64 = 1.0e6;

/// Convergence tolerance for classical Jacobi off-diagonal elimination.
const JACOBI_TOL: f64 = 1.0e-13;

/// Request contract for reference-matching parameter optimization (`physfx optimize`).
#[derive(Clone, Debug)]
pub struct OptimizeRequest {
    pub reference_path: PathBuf,
    pub param_patterns: Vec<String>,
    pub budget: u32,
    pub seed: u64,
    pub limits: ResourceLimits,
}

impl Default for OptimizeRequest {
    fn default() -> Self {
        Self {
            reference_path: PathBuf::new(),
            param_patterns: Vec::new(),
            budget: 200,
            seed: 0,
            limits: ResourceLimits::default(),
        }
    }
}

/// Structured optimization summary returned by [`optimize_patch`] and
/// [`optimize_patch_with_registry`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimizeReport {
    pub status: String,
    pub output_path: Option<String>,
    pub evaluations: u32,
    pub generations: u32,
    pub initial_loss: f64,
    pub best_loss: f64,
    pub tuned_params: BTreeMap<String, f64>,
    pub reference_diff: ReferenceDiff,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug)]
enum OptTarget {
    Macro(String),
    NodeParam { node_id: String, param: String },
}

#[derive(Clone, Debug)]
struct OptVar {
    key: String,
    target: OptTarget,
    initial: f64,
    min: f64,
    max: f64,
}

impl OptVar {
    #[inline]
    fn to_unit(&self, physical: f64) -> f64 {
        clamp((physical - self.min) / (self.max - self.min), 0.0, 1.0)
    }

    #[inline]
    fn to_physical(&self, unit: f64) -> f64 {
        clamp(
            self.min + clamp(unit, 0.0, 1.0) * (self.max - self.min),
            self.min,
            self.max,
        )
    }
}

/// Optimizes specified macros and/or node parameters on `patch` against `req.reference_path`
/// using the default built-in [`NodeRegistry`].
pub fn optimize_patch(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    req: &OptimizeRequest,
) -> Result<(Patch, OptimizeReport), EngineError> {
    let registry = physfx_graph::default_registry();
    optimize_patch_with_registry(patch, raw_source, &registry, req)
}

/// Optimizes specified macros and/or node parameters on `patch` against `req.reference_path`
/// using an explicit [`NodeRegistry`] and deterministic parallel CMA-ES (`rayon`).
pub fn optimize_patch_with_registry(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    req: &OptimizeRequest,
) -> Result<(Patch, OptimizeReport), EngineError> {
    optimize_patch_with_control(
        patch,
        raw_source,
        registry,
        req,
        &ExecutionControl::default(),
    )
}

/// Same as [`optimize_patch_with_registry`], with cooperative cancellation and progress
/// notifications (`ExecutionControl`) emitted across baseline and CMA-ES generations.
pub fn optimize_patch_with_control(
    patch: &Patch,
    _raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    req: &OptimizeRequest,
    control: &ExecutionControl,
) -> Result<(Patch, OptimizeReport), EngineError> {
    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let start_instant = Instant::now();

    // 1. Validate optimization budget and resource limits.
    if req.budget == 0 {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/optimize/budget".to_string(),
            message: "optimization budget must be >= 1, got 0".to_string(),
            suggestion: None,
        }));
    }
    if req.budget > req.limits.max_optimize_budget {
        return Err(EngineError::ResourceLimit(format!(
            "optimization budget ({}) exceeds maximum allowed limit ({})",
            req.budget, req.limits.max_optimize_budget
        )));
    }
    check_resource_limits(patch, &req.limits)?;

    // 2. Validate baseline patch once up front.
    let validated = physfx_graph::validate_patch(patch, registry, &BTreeMap::new())?;
    let target_sr = validated.sample_rate;

    // 3. Expand and validate `param_patterns` into sorted unique bounded variables.
    let vars = expand_opt_vars(patch, &validated, registry, &req.param_patterns)?;
    let dim = vars.len();

    // 4. Decode reference audio ONCE and resample ONCE to `patch.render.sample_rate` if needed.
    let mut ref_audio = physfx_io::read_audio_file(&req.reference_path)?;
    if ref_audio.sample_rate != target_sr {
        ref_audio = physfx_io::resample_audio(&ref_audio, target_sr)?;
    }
    let ref_slices = ref_audio.as_slices();
    let reference_report =
        physfx_analysis::analyze_buffer(&ref_slices, target_sr, &AnalyzeOptions::default())?;

    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let total_budget = u64::from(req.budget);
    control.report(
        0,
        total_budget,
        Some(format!(
            "Starting CMA-ES optimization ({dim} params, budget={total_budget})"
        )),
    );

    // 5. Evaluate baseline (`initial_loss`) first — counts as 1 evaluation.
    let initial_x: Vec<f64> = vars.iter().map(|v| v.to_unit(v.initial)).collect();
    let initial_loss = evaluate_candidate(
        patch,
        registry,
        &vars,
        &initial_x,
        &ref_slices,
        &reference_report,
        target_sr,
        &req.limits,
    );

    let mut evaluations: u32 = 1;
    let mut generations: u32 = 0;
    let mut best_x = initial_x.clone();
    let mut best_loss = initial_loss;

    control.report(
        u64::from(evaluations),
        total_budget,
        Some(format!("Baseline evaluated: loss={initial_loss:.4}")),
    );

    // 6. Run deterministic pure-Rust CMA-ES in normalized `[0, 1]^d`.
    if evaluations < req.budget {
        let mut cma = CmaEsState::new(dim, &initial_x, req.seed);
        let lambda_nom = cma.lambda_nom;

        while evaluations < req.budget {
            if control.is_cancelled() {
                return Err(EngineError::Cancelled);
            }

            let remaining = (req.budget - evaluations) as usize;
            let pop_size = lambda_nom.min(remaining);

            // Sample candidates sequentially on the main thread for 100% deterministic RNG order.
            let candidates = cma.sample_population(pop_size);

            // Evaluate all `pop_size` candidates in parallel via `rayon`.
            let mut scored: Vec<(usize, f64)> = candidates
                .par_iter()
                .enumerate()
                .map(|(idx, x)| {
                    if control.is_cancelled() {
                        return (idx, PENALTY_LOSS);
                    }
                    let loss = evaluate_candidate(
                        patch,
                        registry,
                        &vars,
                        x,
                        &ref_slices,
                        &reference_report,
                        target_sr,
                        &req.limits,
                    );
                    (idx, loss)
                })
                .collect();

            if control.is_cancelled() {
                return Err(EngineError::Cancelled);
            }

            // Sort strictly by `(loss, candidate_index)` so state updates are 100% independent
            // of rayon thread scheduling.
            scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            evaluations += pop_size as u32;
            generations += 1;

            if let Some(&(top_idx, top_loss)) = scored.first()
                && top_loss < best_loss
            {
                best_loss = top_loss;
                best_x = candidates[top_idx].clone();
            }

            control.report(
                u64::from(evaluations),
                total_budget,
                Some(format!(
                    "Generation {generations} ({evaluations}/{total_budget} evals): best_loss={best_loss:.4}"
                )),
            );

            if evaluations < req.budget {
                cma.update(&candidates, &scored, generations);
            }
        }
    }

    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // 7. Produce tuned `Patch` clone, collect tuned_params map, and compute final ReferenceDiff.
    let (tuned_patch, tuned_params) = apply_candidate_to_patch(patch, &vars, &best_x);

    let final_req = RenderRequest {
        macro_overrides: BTreeMap::new(),
        stems: Vec::new(),
        analyze: true,
        seed_override: None,
        variation_index: 0,
        apply_jitter: false,
        limits: req.limits.clone(),
    };
    let final_render = render_patch_with_registry(&tuned_patch, None, registry, &final_req)?;
    let final_slices = final_render.main.as_slices();
    let final_telemetry = final_render
        .telemetry
        .as_ref()
        .expect("final optimize render always enables telemetry");
    let reference_diff = physfx_analysis::compute_reference_diff(
        &final_slices,
        &ref_slices,
        target_sr,
        final_telemetry,
        &reference_report,
    )?;

    let elapsed_ms = start_instant.elapsed().as_secs_f64() * 1000.0;
    let report = OptimizeReport {
        status: "ok".to_string(),
        output_path: None,
        evaluations,
        generations,
        initial_loss,
        best_loss,
        tuned_params,
        reference_diff,
        elapsed_ms,
    };

    Ok((tuned_patch, report))
}

fn expand_opt_vars(
    patch: &Patch,
    validated: &ValidatedPatch,
    registry: &NodeRegistry,
    patterns: &[String],
) -> Result<Vec<OptVar>, EngineError> {
    if patterns.is_empty() {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/optimize/params".to_string(),
            message: "at least one parameter pattern must be specified (e.g., `macros.*`)"
                .to_string(),
            suggestion: Some("macros.*".to_string()),
        }));
    }

    let mut vars_map: BTreeMap<String, OptVar> = BTreeMap::new();

    for (idx, raw_entry) in patterns.iter().enumerate() {
        let pat_ptr = format!("/optimize/params/{idx}");
        for raw_pattern in raw_entry.split(',') {
            let pattern = raw_pattern.trim();
            if pattern.is_empty() {
                return Err(EngineError::Graph(GraphError::SchemaValidation {
                    json_pointer: pat_ptr,
                    message: "empty parameter pattern in optimize request".to_string(),
                    suggestion: Some("macros.*".to_string()),
                }));
            }

            if pattern == "macros.*" {
                if patch.macros.is_empty() {
                    return Err(EngineError::Graph(GraphError::SchemaValidation {
                        json_pointer: "/macros".to_string(),
                        message: "pattern `macros.*` matched no variables because the patch declares no macros"
                            .to_string(),
                        suggestion: None,
                    }));
                }
                for (name, spec) in &patch.macros {
                    let ptr = format!("/macros/{}", escape_json_pointer(name));
                    validate_opt_bounds(&ptr, &format!("macros.{name}"), spec.min, spec.max)?;
                    let key = format!("macros.{name}");
                    vars_map.insert(
                        key.clone(),
                        OptVar {
                            key,
                            target: OptTarget::Macro(name.clone()),
                            initial: spec.default,
                            min: spec.min,
                            max: spec.max,
                        },
                    );
                }
                continue;
            }

            if let Some(macro_name) = pattern.strip_prefix("macros.") {
                if macro_name.is_empty() || macro_name.contains('.') {
                    return Err(EngineError::Graph(GraphError::SchemaValidation {
                        json_pointer: pat_ptr,
                        message: format!(
                            "invalid macro pattern `{pattern}`; expected `macros.*` or `macros.<name>`"
                        ),
                        suggestion: None,
                    }));
                }
                let Some(spec) = patch.macros.get(macro_name) else {
                    let suggestion =
                        suggest_nearest(macro_name, patch.macros.keys().map(String::as_str))
                            .map(|s| format!("macros.{s}"));
                    return Err(EngineError::Graph(GraphError::SchemaValidation {
                        json_pointer: format!("/macros/{}", escape_json_pointer(macro_name)),
                        message: format!(
                            "unknown macro `{macro_name}` in optimize pattern `{pattern}`"
                        ),
                        suggestion,
                    }));
                };
                let ptr = format!("/macros/{}", escape_json_pointer(macro_name));
                validate_opt_bounds(&ptr, pattern, spec.min, spec.max)?;
                let key = format!("macros.{macro_name}");
                vars_map.insert(
                    key.clone(),
                    OptVar {
                        key,
                        target: OptTarget::Macro(macro_name.to_string()),
                        initial: spec.default,
                        min: spec.min,
                        max: spec.max,
                    },
                );
                continue;
            }

            if let Some(rest) = pattern.strip_prefix("nodes.") {
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() >= 2 && parts[1] == "config" {
                    let node_id = parts[0];
                    let field_suffix = if parts.len() >= 3 {
                        format!("/{}", escape_json_pointer(parts[2]))
                    } else {
                        String::new()
                    };
                    return Err(EngineError::Graph(GraphError::SchemaValidation {
                        json_pointer: format!(
                            "/nodes/{}/config{field_suffix}",
                            escape_json_pointer(node_id)
                        ),
                        message: format!(
                            "cannot optimize init-time `config` target `{pattern}`; only `macros.*`, `macros.<name>`, or `nodes.<id>.params.<param>` may be optimized"
                        ),
                        suggestion: None,
                    }));
                }

                if parts.len() == 3
                    && parts[1] == "params"
                    && !parts[0].is_empty()
                    && !parts[2].is_empty()
                {
                    let node_id = parts[0];
                    let param_name = parts[2];

                    let Some(vnode) = validated.nodes.get(node_id) else {
                        let suggestion =
                            suggest_nearest(node_id, validated.nodes.keys().map(String::as_str))
                                .map(|s| format!("nodes.{s}.params.{param_name}"));
                        return Err(EngineError::Graph(GraphError::SchemaValidation {
                            json_pointer: format!("/nodes/{}", escape_json_pointer(node_id)),
                            message: format!(
                                "unknown node `{node_id}` in optimize pattern `{pattern}`"
                            ),
                            suggestion,
                        }));
                    };

                    if param_name == "*" {
                        if vnode.param_metas.is_empty() {
                            return Err(EngineError::Graph(GraphError::SchemaValidation {
                                json_pointer: format!(
                                    "/nodes/{}/params",
                                    escape_json_pointer(node_id)
                                ),
                                message: format!(
                                    "pattern `{pattern}` matched no parameters because node `{node_id}` exposes no modulatable params"
                                ),
                                suggestion: None,
                            }));
                        }
                        for (pname, meta) in &vnode.param_metas {
                            let ptr = format!(
                                "/nodes/{}/params/{}",
                                escape_json_pointer(node_id),
                                escape_json_pointer(pname)
                            );
                            let key = format!("nodes.{node_id}.params.{pname}");
                            validate_opt_bounds(&ptr, &key, meta.min, meta.max)?;
                            let initial = vnode
                                .resolved_params
                                .get(pname)
                                .copied()
                                .unwrap_or(meta.default);
                            vars_map.insert(
                                key.clone(),
                                OptVar {
                                    key,
                                    target: OptTarget::NodeParam {
                                        node_id: node_id.to_string(),
                                        param: pname.clone(),
                                    },
                                    initial,
                                    min: meta.min,
                                    max: meta.max,
                                },
                            );
                        }
                        continue;
                    }

                    let Some(meta) = vnode.param_metas.get(param_name) else {
                        let config_keys = node_config_keys(patch, registry, node_id);
                        if config_keys.contains(param_name) {
                            return Err(EngineError::Graph(GraphError::SchemaValidation {
                                json_pointer: format!(
                                    "/nodes/{}/params/{}",
                                    escape_json_pointer(node_id),
                                    escape_json_pointer(param_name)
                                ),
                                message: format!(
                                    "`{param_name}` on node `{node_id}` is an init-time `config` field, not a modulatable `params` field"
                                ),
                                suggestion: None,
                            }));
                        }
                        let suggestion = suggest_nearest(
                            param_name,
                            vnode.param_metas.keys().map(String::as_str),
                        )
                        .map(|s| format!("nodes.{node_id}.params.{s}"));
                        return Err(EngineError::Graph(GraphError::SchemaValidation {
                            json_pointer: format!(
                                "/nodes/{}/params/{}",
                                escape_json_pointer(node_id),
                                escape_json_pointer(param_name)
                            ),
                            message: format!(
                                "unknown param `{param_name}` on node `{node_id}` in optimize pattern `{pattern}`"
                            ),
                            suggestion,
                        }));
                    };

                    let ptr = format!(
                        "/nodes/{}/params/{}",
                        escape_json_pointer(node_id),
                        escape_json_pointer(param_name)
                    );
                    validate_opt_bounds(&ptr, pattern, meta.min, meta.max)?;
                    let initial = vnode
                        .resolved_params
                        .get(param_name)
                        .copied()
                        .unwrap_or(meta.default);
                    let key = format!("nodes.{node_id}.params.{param_name}");
                    vars_map.insert(
                        key.clone(),
                        OptVar {
                            key,
                            target: OptTarget::NodeParam {
                                node_id: node_id.to_string(),
                                param: param_name.to_string(),
                            },
                            initial,
                            min: meta.min,
                            max: meta.max,
                        },
                    );
                    continue;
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
                return Err(EngineError::Graph(GraphError::SchemaValidation {
                    json_pointer: pat_ptr,
                    message: format!(
                        "invalid node optimize pattern `{pattern}`; expected `nodes.<id>.params.<param>`"
                    ),
                    suggestion,
                }));
            }

            let suggestion = if suggest_nearest(pattern, ["macros.*"]).is_some() {
                Some("macros.*".to_string())
            } else {
                None
            };
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: pat_ptr,
                message: format!(
                    "invalid optimize parameter pattern `{pattern}`; expected `macros.*`, `macros.<name>`, or `nodes.<id>.params.<param>`"
                ),
                suggestion,
            }));
        }
    }

    if vars_map.is_empty() {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/optimize/params".to_string(),
            message: "parameter patterns matched zero optimizable variables".to_string(),
            suggestion: Some("macros.*".to_string()),
        }));
    }

    Ok(vars_map.into_values().collect())
}

fn node_config_keys(patch: &Patch, registry: &NodeRegistry, node_id: &str) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    if let Some(inst) = patch.nodes.get(node_id) {
        keys.extend(inst.config.keys().cloned());
        if let Some(info) = registry.schema_info(&inst.node_type)
            && let Some(props) = info
                .config_schema
                .get("properties")
                .and_then(serde_json::Value::as_object)
        {
            keys.extend(props.keys().cloned());
        }
    }
    keys
}

fn validate_opt_bounds(
    json_pointer: &str,
    target_label: &str,
    min: f64,
    max: f64,
) -> Result<(), EngineError> {
    if !min.is_finite() || !max.is_finite() || max <= min {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: json_pointer.to_string(),
            message: format!(
                "optimize target `{target_label}` must have finite non-degenerate bounds (min < max), got [{min}..={max}]"
            ),
            suggestion: None,
        }));
    }
    Ok(())
}

fn apply_candidate_to_patch(
    base_patch: &Patch,
    vars: &[OptVar],
    x_unit: &[f64],
) -> (Patch, BTreeMap<String, f64>) {
    let mut cand = base_patch.clone();
    let mut tuned_params = BTreeMap::new();

    for (var, &u) in vars.iter().zip(x_unit.iter()) {
        let val = var.to_physical(u);
        tuned_params.insert(var.key.clone(), val);
        match &var.target {
            OptTarget::Macro(name) => {
                if let Some(spec) = cand.macros.get_mut(name) {
                    spec.default = val;
                }
            }
            OptTarget::NodeParam { node_id, param } => {
                if let Some(node) = cand.nodes.get_mut(node_id) {
                    node.params.insert(param.clone(), ParamValue::Number(val));
                }
            }
        }
    }

    (cand, tuned_params)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    base_patch: &Patch,
    registry: &NodeRegistry,
    vars: &[OptVar],
    x_unit: &[f64],
    ref_slices: &[&[f32]],
    reference_report: &TelemetryReport,
    target_sr: SampleRate,
    limits: &ResourceLimits,
) -> f64 {
    let (cand_patch, _) = apply_candidate_to_patch(base_patch, vars, x_unit);
    let Ok(validated) = physfx_graph::validate_patch(&cand_patch, registry, &BTreeMap::new())
    else {
        return PENALTY_LOSS;
    };

    let render_req = RenderRequest {
        macro_overrides: BTreeMap::new(),
        stems: Vec::new(),
        analyze: false,
        seed_override: None,
        variation_index: 0,
        apply_jitter: false,
        limits: limits.clone(),
    };
    let empty_stems = BTreeSet::new();
    let Ok(rendered) = render_validated_patch(
        &cand_patch,
        &validated,
        &empty_stems,
        String::new(),
        registry,
        &render_req,
    ) else {
        return PENALTY_LOSS;
    };

    let cand_slices = rendered.main.as_slices();
    let Ok(diff) = physfx_analysis::compute_reference_diff(
        &cand_slices,
        ref_slices,
        target_sr,
        reference_report,
        reference_report,
    ) else {
        return PENALTY_LOSS;
    };

    match (
        diff.mr_stft_loss,
        diff.log_mel_distance,
        diff.envelope_l1_db,
    ) {
        (Some(mr), Some(mel), Some(env)) => {
            let loss = mr + mel + env;
            if loss.is_finite() { loss } else { PENALTY_LOSS }
        }
        _ => PENALTY_LOSS,
    }
}

/// Pure-Rust deterministic CMA-ES optimizer operating in normalized `[0, 1]^d`.
struct CmaEsState {
    dim: usize,
    lambda_nom: usize,
    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    /// Symmetric covariance matrix `C` stored row-major (`dim * dim`).
    cov: Vec<f64>,
    /// Orthonormal eigenvector matrix `B` stored row-major (`B[row * dim + col]` is `col`-th eigenvector).
    eig_vecs: Vec<f64>,
    /// Principal axis standard deviations `D = sqrt(diag(Lambda))`.
    eig_stds: Vec<f64>,
    chi_n: f64,
    rng: NodeRng,
}

impl CmaEsState {
    fn new(dim: usize, initial_mean: &[f64], seed: u64) -> Self {
        let d_f = dim as f64;
        let lambda_nom = ((4.0 + floor(3.0 * ln(d_f))) as usize).max(4);
        let chi_n = sqrt(d_f) * (1.0 - 1.0 / (4.0 * d_f) + 1.0 / (21.0 * d_f * d_f));

        let mut cov = vec![0.0f64; dim * dim];
        let mut eig_vecs = vec![0.0f64; dim * dim];
        for i in 0..dim {
            cov[i * dim + i] = 1.0;
            eig_vecs[i * dim + i] = 1.0;
        }

        let rng = NodeRng::from_seed(NodeRng::derive_seed(seed, "optimize", "cmaes", 0));

        Self {
            dim,
            lambda_nom,
            mean: initial_mean.to_vec(),
            sigma: INITIAL_SIGMA,
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            cov,
            eig_vecs,
            eig_stds: vec![1.0; dim],
            chi_n,
            rng,
        }
    }

    /// Samples `pop_size` feasible candidates smoothly reflected into `[0, 1]^d`.
    fn sample_population(&mut self, pop_size: usize) -> Vec<Vec<f64>> {
        let d = self.dim;
        let mut candidates = Vec::with_capacity(pop_size);
        let mut z = vec![0.0f64; d];
        let mut dz = vec![0.0f64; d];

        for _ in 0..pop_size {
            for j in 0..d {
                z[j] = self.rng.next_normal_f64();
                dz[j] = self.eig_stds[j] * z[j];
            }

            let mut x = Vec::with_capacity(d);
            for i in 0..d {
                let mut y_i = 0.0f64;
                let row_offset = i * d;
                for (j, &dz_j) in dz.iter().enumerate() {
                    y_i += self.eig_vecs[row_offset + j] * dz_j;
                }
                let raw = self.mean[i] + self.sigma * y_i;
                x.push(reflect_unit_interval(raw));
            }
            candidates.push(x);
        }

        candidates
    }

    /// Updates CMA-ES mean, evolution paths, step size, covariance matrix, and eigensystem
    /// from deterministically sorted `(candidate_idx, loss)` results.
    fn update(&mut self, candidates: &[Vec<f64>], scored: &[(usize, f64)], generation: u32) {
        let d = self.dim;
        let d_f = d as f64;
        let pop_size = candidates.len();
        if pop_size == 0 {
            return;
        }

        let mu = (pop_size / 2).max(1);
        let weights = recombination_weights(pop_size, mu);
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

        let c_sigma = (mu_eff + 2.0) / (d_f + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (sqrt((mu_eff - 1.0) / (d_f + 1.0)) - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / d_f) / (d_f + 4.0 + 2.0 * mu_eff / d_f);
        let c_1 = 2.0 / ((d_f + 1.3) * (d_f + 1.3) + mu_eff);
        let c_mu_raw = 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d_f + 2.0) * (d_f + 2.0) + mu_eff);
        let c_mu = clamp(c_mu_raw, 0.0, 1.0 - c_1);

        // 1. Weighted recombination of top-`mu` feasible candidates.
        let mut new_mean = vec![0.0f64; d];
        for (rank, &(cand_idx, _)) in scored.iter().take(mu).enumerate() {
            let w = weights[rank];
            let cand = &candidates[cand_idx];
            for (dst, &val) in new_mean.iter_mut().zip(cand.iter()) {
                *dst += w * val;
            }
        }
        for v in &mut new_mean {
            *v = clamp(*v, 0.0, 1.0);
        }

        let inv_sigma = 1.0 / self.sigma.max(MIN_SIGMA);
        let mut y_w = vec![0.0f64; d];
        for i in 0..d {
            y_w[i] = (new_mean[i] - self.mean[i]) * inv_sigma;
        }

        // 2. Compute `C^{-1/2} y_w = B D^{-1} B^T y_w`.
        let mut bt_yw = vec![0.0f64; d];
        for j in 0..d {
            let mut sum = 0.0f64;
            for (i, &yw_i) in y_w.iter().enumerate() {
                sum += self.eig_vecs[i * d + j] * yw_i;
            }
            bt_yw[j] = sum / self.eig_stds[j].max(1.0e-12);
        }
        let mut inv_sqrt_c_yw = vec![0.0f64; d];
        for (i, dst) in inv_sqrt_c_yw.iter_mut().enumerate() {
            let row_offset = i * d;
            let mut sum = 0.0f64;
            for (j, &v) in bt_yw.iter().enumerate() {
                sum += self.eig_vecs[row_offset + j] * v;
            }
            *dst = sum;
        }

        // 3. Update isotropic evolution path `p_sigma`.
        let p_sigma_gain = sqrt(c_sigma * (2.0 - c_sigma) * mu_eff);
        let mut p_sigma_norm_sq = 0.0f64;
        for i in 0..d {
            self.p_sigma[i] = (1.0 - c_sigma) * self.p_sigma[i] + p_sigma_gain * inv_sqrt_c_yw[i];
            p_sigma_norm_sq += self.p_sigma[i] * self.p_sigma[i];
        }
        let p_sigma_norm = sqrt(p_sigma_norm_sq);

        // 4. Heaviside stall indicator `h_sigma`.
        let decay_pow = pow_int(1.0 - c_sigma, 2 * u64::from(generation));
        let denom = sqrt((1.0 - decay_pow).max(1.0e-12));
        let h_sigma = if (p_sigma_norm / denom) < (1.4 + 2.0 / (d_f + 1.0)) * self.chi_n {
            1.0
        } else {
            0.0
        };

        // 5. Update anisotropic evolution path `p_c`.
        let p_c_gain = h_sigma * sqrt(c_c * (2.0 - c_c) * mu_eff);
        for i in 0..d {
            self.p_c[i] = (1.0 - c_c) * self.p_c[i] + p_c_gain * y_w[i];
        }

        // 6. Rank-one + rank-mu covariance matrix update (enforcing exact symmetry).
        let delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c);
        let cov_retain = 1.0 - c_1 - c_mu + c_1 * delta_h;

        let mut rank_mu = vec![0.0f64; d * d];
        for (rank, &(cand_idx, _)) in scored.iter().take(mu).enumerate() {
            let w = weights[rank];
            let cand = &candidates[cand_idx];
            for i in 0..d {
                let yi = (cand[i] - self.mean[i]) * inv_sigma;
                let row = i * d;
                for j in i..d {
                    let yj = (cand[j] - self.mean[j]) * inv_sigma;
                    rank_mu[row + j] += w * yi * yj;
                }
            }
        }

        let mut cov_finite = true;
        for i in 0..d {
            let row = i * d;
            for j in i..d {
                let updated = cov_retain * self.cov[row + j]
                    + c_1 * self.p_c[i] * self.p_c[j]
                    + c_mu * rank_mu[row + j];
                if !updated.is_finite() {
                    cov_finite = false;
                }
                self.cov[row + j] = updated;
                self.cov[j * d + i] = updated;
            }
        }
        if !cov_finite {
            self.cov.fill(0.0);
            for i in 0..d {
                self.cov[i * d + i] = 1.0;
            }
        }

        // 7. Step-size adaptation via Cumulative Step-size Adaptation (CSA).
        let sigma_exponent = clamp(
            (c_sigma / d_sigma) * (p_sigma_norm / self.chi_n - 1.0),
            -2.0,
            2.0,
        );
        self.sigma = clamp(self.sigma * exp(sigma_exponent), MIN_SIGMA, MAX_SIGMA);
        self.mean = new_mean;

        // 8. Refresh eigendecomposition `C = B D^2 B^T`.
        let (vecs, evals) = jacobi_symmetric_eigendecomp(&self.cov, d);
        self.eig_vecs = vecs;
        for (dst, &ev) in self.eig_stds.iter_mut().zip(evals.iter()) {
            let clamped_ev = clamp(ev, MIN_EIGENVALUE, MAX_EIGENVALUE);
            *dst = sqrt(clamped_ev);
        }
    }
}

fn recombination_weights(pop_size: usize, mu: usize) -> Vec<f64> {
    if mu <= 1 {
        return vec![1.0];
    }
    let half_plus = 0.5 * ((pop_size as f64) + 1.0);
    let mut raw = Vec::with_capacity(mu);
    let mut sum = 0.0f64;
    for i in 0..mu {
        let w = (ln(half_plus) - ln((i + 1) as f64)).max(1.0e-12);
        raw.push(w);
        sum += w;
    }
    for w in &mut raw {
        *w /= sum;
    }
    raw
}

/// Reflects any finite real coordinate smoothly into `[0, 1]` using a period-2 triangle wave,
/// preventing boundary pile-up while remaining strictly deterministic.
#[inline]
fn reflect_unit_interval(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.5;
    }
    if (0.0..=1.0).contains(&x) {
        return x;
    }
    let shifted = x - 2.0 * floor(x * 0.5);
    let reflected = if shifted <= 1.0 {
        shifted
    } else {
        2.0 - shifted
    };
    clamp(reflected, 0.0, 1.0)
}

#[inline]
fn pow_int(mut base: f64, mut exp_n: u64) -> f64 {
    let mut acc = 1.0f64;
    while exp_n > 0 {
        if (exp_n & 1) == 1 {
            acc *= base;
        }
        base *= base;
        exp_n >>= 1;
    }
    acc
}

/// Pure-Rust deterministic Jacobi eigendecomposition for a symmetric `d x d` matrix `C`
/// stored row-major. Returns `(eigenvectors_row_major, eigenvalues)` such that
/// `C ≈ B * diag(eigenvalues) * B^T` with `B^T B = I`.
fn jacobi_symmetric_eigendecomp(sym_matrix: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    debug_assert_eq!(sym_matrix.len(), d * d);

    if d == 0 {
        return (Vec::new(), Vec::new());
    }
    if d == 1 {
        return (vec![1.0], vec![sym_matrix[0]]);
    }

    let mut a = sym_matrix.to_vec();
    // Enforce exact symmetry before Jacobi rotations.
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = 0.5 * (a[i * d + j] + a[j * d + i]);
            a[i * d + j] = avg;
            a[j * d + i] = avg;
        }
    }

    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }

    let max_iters = 64 * d * d;
    for _ in 0..max_iters {
        // Locate largest off-diagonal magnitude deterministically.
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0f64;
        for i in 0..d {
            let row = i * d;
            for j in (i + 1)..d {
                let mag = fabs(a[row + j]);
                if mag > max_off {
                    max_off = mag;
                    p = i;
                    q = j;
                }
            }
        }

        if max_off <= JACOBI_TOL || !max_off.is_finite() {
            break;
        }

        let app = a[p * d + p];
        let aqq = a[q * d + q];
        let apq = a[p * d + q];

        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / sqrt(1.0 + t * t);
        let s = t * c;

        // Update diagonal and zero out `(p, q)` / `(q, p)`.
        a[p * d + p] = app - t * apq;
        a[q * d + q] = aqq + t * apq;
        a[p * d + q] = 0.0;
        a[q * d + p] = 0.0;

        // Update remaining off-diagonal entries symmetrically.
        for r in 0..d {
            if r == p || r == q {
                continue;
            }
            let arp = a[r * d + p];
            let arq = a[r * d + q];
            let new_rp = c * arp - s * arq;
            let new_rq = s * arp + c * arq;
            a[r * d + p] = new_rp;
            a[p * d + r] = new_rp;
            a[r * d + q] = new_rq;
            a[q * d + r] = new_rq;
        }

        // Accumulate rotation into eigenvector columns `p` and `q`.
        for r in 0..d {
            let vrp = v[r * d + p];
            let vrq = v[r * d + q];
            v[r * d + p] = c * vrp - s * vrq;
            v[r * d + q] = s * vrp + c * vrq;
        }
    }

    let eigenvalues: Vec<f64> = (0..d).map(|i| a[i * d + i]).collect();
    (v, eigenvalues)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_unit_interval_maps_all_reals_smoothly_into_box() {
        assert!(fabs(reflect_unit_interval(0.0) - 0.0) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(1.0) - 1.0) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(0.35) - 0.35) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(1.2) - 0.8) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(-0.2) - 0.2) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(2.3) - 0.3) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(-1.4) - 0.6) < 1.0e-12);
        assert!(fabs(reflect_unit_interval(f64::NAN) - 0.5) < 1.0e-12);
    }

    #[test]
    fn jacobi_eigendecomposition_reconstructs_symmetric_psd_matrix() {
        let d = 3usize;
        let c = vec![
            4.0, 1.5, -0.5, //
            1.5, 3.0, 0.8, //
            -0.5, 0.8, 2.0,
        ];
        let (b, evals) = jacobi_symmetric_eigendecomp(&c, d);

        // Verify orthonormality B^T B == I.
        for i in 0..d {
            for j in 0..d {
                let mut dot = 0.0;
                for r in 0..d {
                    dot += b[r * d + i] * b[r * d + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    fabs(dot - expected) < 1.0e-11,
                    "B^T B[{i},{j}] = {dot}, expected {expected}"
                );
            }
        }

        // Verify reconstruction B diag(evals) B^T == C.
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0;
                for k in 0..d {
                    acc += b[i * d + k] * evals[k] * b[j * d + k];
                }
                assert!(
                    fabs(acc - c[i * d + j]) < 1.0e-11,
                    "reconstructed C[{i},{j}] = {acc}, expected {}",
                    c[i * d + j]
                );
            }
        }
    }

    #[test]
    fn cmaes_minimizes_1d_and_3d_quadratic_deterministically() {
        // 1D test
        let mut cma1 = CmaEsState::new(1, &[0.1], 42);
        let target1 = [0.73];
        let mut best1 = f64::INFINITY;
        for g in 1..=20 {
            let pop = cma1.sample_population(cma1.lambda_nom);
            let mut scored: Vec<(usize, f64)> = pop
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let delta = x[0] - target1[0];
                    (i, delta * delta)
                })
                .collect();
            scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            best1 = best1.min(scored[0].1);
            cma1.update(&pop, &scored, g);
        }
        assert!(best1 < 1.0e-6, "1D CMA-ES failed to converge: {best1}");

        // 3D rotated elliptic test
        let mut cma3 = CmaEsState::new(3, &[0.1, 0.9, 0.2], 99);
        let target3 = [0.65, 0.30, 0.80];
        let mut best3 = f64::INFINITY;
        for g in 1..=35 {
            let pop = cma3.sample_population(cma3.lambda_nom);
            let mut scored: Vec<(usize, f64)> = pop
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let d0 = x[0] - target3[0];
                    let d1 = x[1] - target3[1];
                    let d2 = x[2] - target3[2];
                    (i, 10.0 * d0 * d0 + d1 * d1 + 0.2 * d2 * d2)
                })
                .collect();
            scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            best3 = best3.min(scored[0].1);
            cma3.update(&pop, &scored, g);
        }
        assert!(best3 < 1.0e-4, "3D CMA-ES failed to converge: {best3}");
    }
}
