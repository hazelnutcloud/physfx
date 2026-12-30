//! Patch validation facade with resource-limit enforcement and PDC dry-run compilation.

use std::collections::BTreeMap;

use physfx_graph::{CompileOptions, NodeRegistry, Patch};
use serde::{Deserialize, Serialize};

use crate::{EngineError, ResourceLimits};

/// Structured report produced by [`validate_patch`] and [`validate_patch_with_registry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub status: String,
    pub patch_name: String,
    pub schema_version: String,
    pub sample_rate: u32,
    pub channels: u8,
    pub duration_s: f64,
    pub node_count: usize,
    pub execution_order: Vec<String>,
    pub pdc_total_latency_samples: usize,
    pub outputs: Vec<String>,
    pub resolved_macros: BTreeMap<String, f64>,
}

/// Enforces [`ResourceLimits`] (`duration_s` and `sample_rate`) before graph compilation or rendering.
///
/// Non-finite or non-positive values are left to schema validation (Exit Code 3), while valid
/// finite requests exceeding configured caps return [`EngineError::ResourceLimit`] (Exit Code 6).
pub fn check_resource_limits(patch: &Patch, limits: &ResourceLimits) -> Result<(), EngineError> {
    if patch.render.duration_s.is_finite() && patch.render.duration_s > limits.max_duration_s {
        return Err(EngineError::ResourceLimit(format!(
            "duration_s ({}) exceeds maximum allowed limit ({} s)",
            patch.render.duration_s, limits.max_duration_s
        )));
    }
    if patch.render.sample_rate > limits.max_sample_rate {
        return Err(EngineError::ResourceLimit(format!(
            "sample_rate ({}) exceeds maximum allowed limit ({} Hz)",
            patch.render.sample_rate, limits.max_sample_rate
        )));
    }
    Ok(())
}

/// Validates a [`Patch`] against the default built-in [`NodeRegistry`], macro overrides, and
/// [`ResourceLimits`], performing a dry-run graph compilation to compute exact PDC latency.
pub fn validate_patch(
    patch: &Patch,
    macro_overrides: &BTreeMap<String, f64>,
    limits: &ResourceLimits,
) -> Result<ValidationReport, EngineError> {
    let registry = physfx_graph::default_registry();
    validate_patch_with_registry(patch, &registry, macro_overrides, limits)
}

/// Validates a [`Patch`] against an explicit [`NodeRegistry`], macro overrides, and
/// [`ResourceLimits`], performing a dry-run graph compilation to verify node `prepare()` and
/// compute exact PDC latency without rendering audio.
pub fn validate_patch_with_registry(
    patch: &Patch,
    registry: &NodeRegistry,
    macro_overrides: &BTreeMap<String, f64>,
    limits: &ResourceLimits,
) -> Result<ValidationReport, EngineError> {
    check_resource_limits(patch, limits)?;

    let validated = physfx_graph::validate_patch(patch, registry, macro_overrides)?;

    let compile_opts = CompileOptions {
        macro_overrides: macro_overrides.clone(),
        variation_index: 0,
        apply_jitter: false,
        ..CompileOptions::default()
    };
    let graph = physfx_graph::compile_validated_graph(patch, &validated, registry, &compile_opts)?;

    Ok(ValidationReport {
        status: "ok".to_string(),
        patch_name: patch.meta.name.clone(),
        schema_version: patch.schema_version.clone(),
        sample_rate: validated.sample_rate.as_u32(),
        channels: validated.channels.as_usize() as u8,
        duration_s: validated.duration_s,
        node_count: validated.nodes.len(),
        execution_order: graph
            .execution_order()
            .into_iter()
            .map(str::to_string)
            .collect(),
        pdc_total_latency_samples: graph.total_pdc_latency_samples(),
        outputs: graph
            .output_names()
            .into_iter()
            .map(str::to_string)
            .collect(),
        resolved_macros: graph.resolved_macros().clone(),
    })
}
