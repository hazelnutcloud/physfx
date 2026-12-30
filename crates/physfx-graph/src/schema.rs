//! Canonical v2.0 `.physfx.json` patch schema with `#[serde(deny_unknown_fields)]`
//! and `schemars` Draft 2020-12 derivation.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Root declarative patch document (schema version `"2.0"`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    pub schema_version: String,
    pub meta: PatchMeta,
    pub render: RenderConfig,
    #[serde(default)]
    pub macros: BTreeMap<String, MacroSpec>,
    #[serde(default)]
    pub variations: Option<VariationSpec>,
    #[serde(default)]
    pub events: Vec<EventSpec>,
    #[serde(default)]
    pub automation: Vec<AutomationLane>,
    pub nodes: BTreeMap<String, NodeInstance>,
    pub connections: Vec<ConnectionSpec>,
    pub outputs: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PatchMeta {
    pub name: String,
    pub category: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BitDepth {
    Pcm16,
    #[default]
    Pcm24,
    F32,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenderConfig {
    pub sample_rate: u32,
    pub channels: u8,
    #[serde(default)]
    pub bit_depth: BitDepth,
    pub duration_s: f64,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub post_process: Option<PostProcessConfig>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PostProcessConfig {
    #[serde(default)]
    pub trim_leading_silence: bool,
    #[serde(default)]
    pub auto_trim_tail_db: Option<f64>,
    #[serde(default)]
    pub tail_fade_out_ms: Option<f64>,
    #[serde(default)]
    pub normalize: Option<NormalizeConfig>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NormalizeMode {
    PeakDbtp,
    MomentaryMaxLufs,
    MaxRms50msDbfs,
    IntegratedLufs,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalizeConfig {
    pub mode: NormalizeMode,
    #[serde(default)]
    pub target_lufs: Option<f64>,
    #[serde(default)]
    pub target_dbfs: Option<f64>,
    #[serde(default)]
    pub true_peak_ceiling_dbtp: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MacroSpec {
    pub default: f64,
    pub min: f64,
    pub max: f64,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VariationSpec {
    #[serde(default)]
    pub jitter: Vec<JitterRule>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JitterDistribution {
    #[default]
    Uniform,
    NormalClamped,
    LogNormal,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JitterRule {
    pub target: String,
    #[serde(default)]
    pub distribution: JitterDistribution,
    #[serde(default)]
    pub range_pct: Option<f64>,
    #[serde(default)]
    pub range_abs: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventSpec {
    pub id: String,
    pub time_s: f64,
    pub target: String,
    pub velocity: f64,
    #[serde(default)]
    pub tag: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AutomationCurve {
    Step,
    #[default]
    Linear,
    Exp,
    Smoothstep,
    Cubic,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AutomationPoint {
    pub time_s: f64,
    pub value: f64,
    #[serde(default)]
    pub curve: AutomationCurve,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AutomationLane {
    pub target: String,
    pub points: Vec<AutomationPoint>,
}

/// Either a numeric literal or a macro expression string compiled into `ExprProgram`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ParamValue {
    Number(f64),
    Expr(String),
}

/// Declarative node instance with separated init-time `config` and modulatable `params`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeInstance {
    #[serde(rename = "type")]
    pub node_type: String,
    #[serde(default)]
    pub config: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub params: BTreeMap<String, ParamValue>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConnectionSpec {
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub gain_db: f64,
}
