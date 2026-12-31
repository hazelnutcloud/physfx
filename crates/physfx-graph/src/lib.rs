#![forbid(unsafe_code)]

//! `physfx-graph`: Declarative `.physfx.json` (v2.0) schema, strict validation,
//! expression compiler, DAG topological planner, automatic PDC latency compensation,
//! and sample-accurate event/automation scheduling.

pub mod automation;
pub mod builtins;
pub mod compiler;
pub mod expr_compiler;
pub mod jitter;
pub mod registry;
pub mod runtime;
pub mod schema;
pub mod validate;

use thiserror::Error;

pub use automation::{AutomationTarget, CompiledAutomationLane, parse_automation_target};
pub use builtins::{
    FirearmBlastFactory, PistonEngine1DFactory, register_all_builtins, register_phase1_builtins,
    register_phase2_builtins, register_phase3a_builtins, register_phase3b_builtins,
};
pub use compiler::{CompileOptions, compile_graph, compile_validated_graph};
pub use expr_compiler::{CompiledExpr, compile_expr, compile_expr_with_deps, expr_macro_slots};
pub use jitter::{
    JitterRange, JitterTarget, ParsedJitterTarget, ResolvedJitter, ValidatedJitterRule,
    apply_jitter_sample, clamp_jittered, parse_jitter_target, resolve_jitter,
    validate_jitter_rules,
};
pub use registry::{
    NodeFactory, NodeRegistry, NodeSchemaInfo, ParamSpecMeta, all_nodes_json_schema,
    default_registry, full_schema_bundle, levenshtein_distance, material_presets_json,
    suggest_nearest,
};
pub use runtime::{CompiledGraph, MAX_LIVE_EVENTS_PER_NODE, NodeParamHandle, RuntimeError};
pub use schema::{
    AutomationCurve, AutomationLane, AutomationPoint, BitDepth, ConnectionSpec, EventSpec,
    JitterDistribution, JitterRule, MacroSpec, NodeInstance, NormalizeConfig, NormalizeMode,
    ParamValue, Patch, PatchMeta, PostProcessConfig, RenderConfig, VariationSpec,
};
pub use validate::{
    CompiledParamExpr, ConnectionDestination, MAX_PORTS_PER_NODE, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE,
    ResolvedConnection, ResolvedOutput, ValidatedEvent, ValidatedNode, ValidatedPatch,
    escape_json_pointer, join_json_pointer, validate_patch,
};

/// Errors emitted during patch parsing, validation, or graph compilation.
#[derive(Debug, Error)]
pub enum GraphError {
    #[error("patch schema error at `{json_pointer}`: {message}")]
    SchemaValidation {
        json_pointer: String,
        message: String,
        suggestion: Option<String>,
    },
    #[error("graph topology error: {0}")]
    Topology(String),
    #[error("expression compile error at `{json_pointer}`: {message}")]
    Expression {
        json_pointer: String,
        message: String,
    },
}

/// Parses a JSON patch string into a strictly typed [`Patch`] (`deny_unknown_fields`),
/// extracting exact JSON Pointers and nearest-field typo suggestions on schema errors.
pub fn parse_patch_json(input: &str) -> Result<Patch, GraphError> {
    match serde_json::from_str::<Patch>(input) {
        Ok(patch) => Ok(patch),
        Err(err) => {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(input)
                && let Some(diag) = validate::diagnose_patch_value(&value)
            {
                return Err(diag);
            }
            Err(validate::fallback_serde_error(err.to_string()))
        }
    }
}

/// Parses a TOML patch string into a strictly typed [`Patch`] (`deny_unknown_fields`),
/// extracting exact JSON Pointers and nearest-field typo suggestions on schema errors.
pub fn parse_patch_toml(input: &str) -> Result<Patch, GraphError> {
    match toml::from_str::<Patch>(input) {
        Ok(patch) => Ok(patch),
        Err(err) => {
            if let Ok(toml_val) = toml::from_str::<toml::Value>(input)
                && let Ok(json_val) = serde_json::to_value(toml_val)
                && let Some(diag) = validate::diagnose_patch_value(&json_val)
            {
                return Err(diag);
            }
            Err(validate::fallback_serde_error(err.to_string()))
        }
    }
}

/// Generates JSON Schema Draft 2020-12 for the root [`Patch`] format.
pub fn patch_json_schema() -> schemars::Schema {
    schemars::schema_for!(Patch)
}

/// Returns the combined static descriptor catalog across physics, FX, and utility crates
/// for compact agent discovery (`physfx schema --list`).
pub fn all_node_descriptors() -> Vec<&'static physfx_core::signal::NodeDescriptor> {
    let mut list = Vec::new();
    list.extend_from_slice(physfx_physics::descriptors());
    list.extend_from_slice(physfx_fx::descriptors());
    list
}
