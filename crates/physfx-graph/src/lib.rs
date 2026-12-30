#![forbid(unsafe_code)]

//! `physfx-graph`: Declarative `.physfx.json` (v2.0) schema, strict validation,
//! expression compiler, DAG topological planner, automatic PDC latency compensation,
//! and sample-accurate event/automation scheduling.

pub mod schema;

use thiserror::Error;

pub use schema::{
    AutomationCurve, AutomationLane, AutomationPoint, BitDepth, ConnectionSpec, EventSpec,
    JitterDistribution, JitterRule, MacroSpec, NodeInstance, NormalizeConfig, NormalizeMode,
    ParamValue, Patch, PatchMeta, PostProcessConfig, RenderConfig, VariationSpec,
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

/// Parses a JSON or TOML patch string into a strictly typed [`Patch`] (`deny_unknown_fields`).
pub fn parse_patch_json(input: &str) -> Result<Patch, GraphError> {
    serde_json::from_str(input).map_err(|e| GraphError::SchemaValidation {
        json_pointer: String::from("/"),
        message: e.to_string(),
        suggestion: None,
    })
}

/// Parses a TOML patch string into a strictly typed [`Patch`] (`deny_unknown_fields`).
pub fn parse_patch_toml(input: &str) -> Result<Patch, GraphError> {
    toml::from_str(input).map_err(|e| GraphError::SchemaValidation {
        json_pointer: String::from("/"),
        message: e.to_string(),
        suggestion: None,
    })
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
