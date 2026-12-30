//! Node factory trait, schema metadata contract, deterministic node registry,
//! Levenshtein typo suggestions, and Draft 2020-12 per-node JSON Schema generation.

use std::collections::BTreeMap;

use physfx_core::node::DspNode;
use physfx_core::signal::NodeDescriptor;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::GraphError;

/// Static metadata describing a single modulatable (`params`) parameter on a DSP node.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ParamSpecMeta {
    pub name: &'static str,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    pub unit: &'static str,
    pub description: &'static str,
}

/// Complete declarative schema information for a registered DSP node type.
#[derive(Clone, Debug)]
pub struct NodeSchemaInfo {
    pub descriptor: &'static NodeDescriptor,
    pub config_schema: Value,
    pub params: &'static [ParamSpecMeta],
}

/// Factory contract implemented by each concrete (or mock/test) DSP node type.
pub trait NodeFactory: Send + Sync {
    /// Returns static descriptor, init-time `config` JSON Schema, and modulatable `params` metadata.
    fn schema_info(&self) -> NodeSchemaInfo;

    /// Instantiates a new [`DspNode`] configured with init-time `config` and initially resolved
    /// `params` (defaults overridden by patch values, macro expressions, and optional jitter).
    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError>;

    /// Optional init-time `config` validator invoked during [`crate::validate::validate_patch`].
    ///
    /// Concrete factories may override this to deserialize their strongly typed `#[serde(deny_unknown_fields)]`
    /// config struct during validation without instantiating full DSP state.
    fn validate_config(
        &self,
        _node_id: &str,
        _config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Ok(())
    }

    /// Optional cross-parameter validator invoked during [`crate::validate::validate_patch`]
    /// after all individual `params` and macro expressions have been resolved and bounds-checked.
    fn validate_params(
        &self,
        _node_id: &str,
        _config: &BTreeMap<String, Value>,
        _resolved_params: &BTreeMap<String, f64>,
    ) -> Result<(), GraphError> {
        Ok(())
    }
}

/// Deterministic registry mapping node `type` names to their [`NodeFactory`] implementations.
#[derive(Default)]
pub struct NodeRegistry {
    factories: BTreeMap<String, Box<dyn NodeFactory>>,
}

impl NodeRegistry {
    /// Creates an empty node registry.
    pub fn new() -> Self {
        Self {
            factories: BTreeMap::new(),
        }
    }

    /// Registers a [`NodeFactory`] under its `descriptor.type_name`.
    pub fn register<F: NodeFactory + 'static>(&mut self, factory: F) -> &mut Self {
        self.register_boxed(Box::new(factory))
    }

    /// Registers a boxed [`NodeFactory`] under its `descriptor.type_name`.
    pub fn register_boxed(&mut self, factory: Box<dyn NodeFactory>) -> &mut Self {
        let type_name = factory.schema_info().descriptor.type_name.to_string();
        self.factories.insert(type_name, factory);
        self
    }

    /// Looks up a factory by exact node type name.
    pub fn get(&self, node_type: &str) -> Option<&dyn NodeFactory> {
        self.factories.get(node_type).map(|f| f.as_ref())
    }

    /// Returns `true` if `node_type` is registered.
    pub fn contains(&self, node_type: &str) -> bool {
        self.factories.contains_key(node_type)
    }

    /// Number of registered node types.
    pub fn len(&self) -> usize {
        self.factories.len()
    }

    /// Returns `true` when no factories are registered.
    pub fn is_empty(&self) -> bool {
        self.factories.is_empty()
    }

    /// Returns full schema info for `node_type`, if registered.
    pub fn schema_info(&self, node_type: &str) -> Option<NodeSchemaInfo> {
        self.get(node_type).map(NodeFactory::schema_info)
    }

    /// Returns all registered node descriptors in deterministic sorted order.
    pub fn descriptors(&self) -> Vec<&'static NodeDescriptor> {
        self.factories
            .values()
            .map(|f| f.schema_info().descriptor)
            .collect()
    }

    /// Iterates over registered node type names in deterministic sorted order.
    pub fn node_types(&self) -> impl Iterator<Item = &str> {
        self.factories.keys().map(String::as_str)
    }

    /// Suggests the nearest registered node type for a likely typo.
    pub fn suggest_node_type(&self, query: &str) -> Option<String> {
        suggest_nearest(query, self.node_types())
    }

    /// Generates a JSON Schema Draft 2020-12 document for `physfx schema --node <Name>`
    /// showing separated init-time `config`, modulatable `params` (with `min`/`max` + `ExprString` union),
    /// and typed `ports`.
    pub fn node_json_schema(&self, node_type: &str) -> Option<Value> {
        let info = self.schema_info(node_type)?;
        let desc = info.descriptor;

        let mut param_props = Map::new();
        for p in info.params {
            let mut num_branch = Map::new();
            num_branch.insert("type".to_string(), json!("number"));
            if p.min.is_finite() {
                num_branch.insert("minimum".to_string(), json!(p.min));
            }
            if p.max.is_finite() {
                num_branch.insert("maximum".to_string(), json!(p.max));
            }

            let mut param_obj = Map::new();
            param_obj.insert("description".to_string(), json!(p.description));
            param_obj.insert("unit".to_string(), json!(p.unit));
            if p.default.is_finite() {
                param_obj.insert("default".to_string(), json!(p.default));
            }
            if p.min.is_finite() {
                param_obj.insert("minimum".to_string(), json!(p.min));
            }
            if p.max.is_finite() {
                param_obj.insert("maximum".to_string(), json!(p.max));
            }
            param_obj.insert(
                "oneOf".to_string(),
                json!([
                    Value::Object(num_branch),
                    { "type": "string", "$ref": "#/$defs/ExprString" }
                ]),
            );
            param_props.insert(p.name.to_string(), Value::Object(param_obj));
        }

        let ports: Vec<Value> = desc
            .ports
            .iter()
            .map(|port| {
                json!({
                    "name": port.name,
                    "port_type": port.port_type,
                    "direction": port.direction,
                    "domain": port.domain,
                })
            })
            .collect();

        let config_schema = normalize_config_schema(info.config_schema);

        Some(json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": desc.type_name,
            "summary": desc.summary,
            "description": desc.summary,
            "category": desc.category,
            "type": "object",
            "additionalProperties": false,
            "required": ["type"],
            "properties": {
                "type": { "const": desc.type_name },
                "config": config_schema,
                "params": {
                    "type": "object",
                    "description": "Continuous modulatable runtime parameters (literal number or macro ExprString).",
                    "additionalProperties": false,
                    "properties": Value::Object(param_props),
                },
            },
            "ports": ports,
            "$defs": {
                "ExprString": {
                    "type": "string",
                    "description": "Deterministic macro expression string referencing macros.<name> and pure libm functions."
                }
            }
        }))
    }

    /// Generates a combined JSON Schema Draft 2020-12 document covering every registered
    /// node type in deterministic sorted order.
    pub fn all_nodes_json_schema(&self) -> Value {
        all_nodes_json_schema(self)
    }
}

/// Generates a combined JSON Schema Draft 2020-12 document covering every node registered
/// in `registry` (deterministic sorted order), suitable for agent discovery and tooling.
pub fn all_nodes_json_schema(registry: &NodeRegistry) -> Value {
    let mut nodes_map = Map::new();
    let mut defs_map = Map::new();
    let mut union_refs = Vec::with_capacity(registry.len());

    defs_map.insert(
        "ExprString".to_string(),
        json!({
            "type": "string",
            "description": "Deterministic macro expression string referencing macros.<name> and pure libm functions."
        }),
    );

    for node_type in registry.node_types() {
        if let Some(full_schema) = registry.node_json_schema(node_type) {
            let mut def_entry = full_schema.clone();
            if let Some(obj) = def_entry.as_object_mut() {
                obj.remove("$schema");
                obj.remove("$defs");
            }
            defs_map.insert(node_type.to_string(), def_entry);
            nodes_map.insert(node_type.to_string(), full_schema);
            union_refs.push(json!({
                "$ref": format!("#/$defs/{}", crate::validate::escape_json_pointer(node_type))
            }));
        }
    }

    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "PhysFX Node Catalog Schema",
        "description": "JSON Schema Draft 2020-12 definitions for all registered PhysFX DSP nodes.",
        "oneOf": union_refs,
        "nodes": Value::Object(nodes_map),
        "$defs": Value::Object(defs_map)
    })
}

/// Returns a structured JSON catalog of canonical physical material modal presets
/// exposed by `physfx-physics` (`ModalBank`).
pub fn material_presets_json() -> Value {
    let entries: Vec<Value> = physfx_physics::solids::material_presets()
        .iter()
        .map(|preset| {
            json!({
                "material": preset.name,
                "description": preset.description,
                "base_freq_hz": preset.base_freq_hz,
                "rayleigh_alpha0": preset.rayleigh_alpha0,
                "rayleigh_beta": preset.rayleigh_beta,
                "residual_decay_ms": preset.residual_decay_ms,
                "residual_cutoff_hz": preset.residual_cutoff_hz,
                "anchor_mode_count": preset.anchor_ratios.len(),
            })
        })
        .collect();
    Value::Array(entries)
}

/// Generates a complete Draft 2020-12 schema bundle for `physfx schema --all`,
/// combining the root [`crate::Patch`] schema, every registered node schema, and
/// canonical physical material presets.
pub fn full_schema_bundle(registry: &NodeRegistry) -> Value {
    let patch_schema =
        serde_json::to_value(crate::patch_json_schema()).unwrap_or_else(|_| json!({}));
    let mut nodes_map = Map::new();
    for node_type in registry.node_types() {
        if let Some(schema) = registry.node_json_schema(node_type) {
            nodes_map.insert(node_type.to_string(), schema);
        }
    }

    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "PhysFX v2.0 Complete Schema Bundle",
        "schema_version": "2.0",
        "patch": patch_schema,
        "nodes": Value::Object(nodes_map),
        "materials": material_presets_json(),
    })
}

fn normalize_config_schema(mut schema: Value) -> Value {
    match &mut schema {
        Value::Object(map) => {
            map.entry("type".to_string())
                .or_insert_with(|| json!("object"));
            map.entry("additionalProperties".to_string())
                .or_insert_with(|| json!(false));
            schema
        }
        _ => json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {}
        }),
    }
}

/// Returns the default built-in node registry populated with all Phase 1, Phase 2, Phase 3A, and Phase 3B DSP nodes (22 nodes).
pub fn default_registry() -> NodeRegistry {
    let mut registry = NodeRegistry::new();
    crate::builtins::register_all_builtins(&mut registry);
    registry
}

/// Computes the exact Levenshtein edit distance between two strings (over Unicode scalar values).
pub fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}

/// Finds the closest matching candidate to `query` using case-insensitive Levenshtein distance
/// (with exact-case distance and lexicographical order as deterministic tie-breakers).
pub fn suggest_nearest<'a>(
    query: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    let q_len = query.chars().count();
    if q_len == 0 {
        return None;
    }
    let max_dist = match q_len {
        1..=2 => 1,
        3..=5 => 2,
        6..=10 => 3,
        _ => 4,
    };

    let query_lower = query.to_lowercase();
    let mut best: Option<(usize, usize, &str)> = None;

    for cand in candidates {
        let cand_lower = cand.to_lowercase();
        let ci_dist = levenshtein_distance(&query_lower, &cand_lower);
        if ci_dist > max_dist {
            continue;
        }
        let exact_dist = levenshtein_distance(query, cand);
        let key = (ci_dist, exact_dist, cand);
        match best {
            None => best = Some(key),
            Some(prev) if key < prev => best = Some(key),
            _ => {}
        }
    }

    best.map(|(_, _, s)| s.to_string())
}
