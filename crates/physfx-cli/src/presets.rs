//! Built-in Phase 1 starter patches and canonical physical material modal tables embedded at
//! compile time so `physfx preset list` and `physfx preset init` work from any working directory.

use physfx_engine::EngineError;
use physfx_graph::{GraphError, suggest_nearest};
use physfx_io::IoError;
use serde_json::{Value, json};

const FRIEDLANDER_BLAST_JSON: &str = include_str!("../../../presets/friedlander_blast.physfx.json");
const STEEL_IMPACT_JSON: &str = include_str!("../../../presets/steel_impact.physfx.json");
const PHASE1_GUNSHOT_CORE_JSON: &str =
    include_str!("../../../presets/phase1_gunshot_core.physfx.json");
const UTILITY_SYNTH_SWEEP_JSON: &str =
    include_str!("../../../presets/utility_synth_sweep.physfx.json");

/// Metadata for an embedded starter patch preset.
#[derive(Clone, Copy, Debug)]
pub struct StarterPatchMeta {
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub file: &'static str,
    pub contents: &'static str,
}

const STARTER_PATCHES: &[StarterPatchMeta] = &[
    StarterPatchMeta {
        name: "friedlander_blast",
        category: "weapon.explosion",
        description: "Modified Friedlander TNT-yield blast overpressure wave with GameFeelMaster and offline loudness normalization",
        file: "presets/friedlander_blast.physfx.json",
        contents: FRIEDLANDER_BLAST_JSON,
    },
    StarterPatchMeta {
        name: "phase1_gunshot_core",
        category: "weapon.gunshot",
        description: "Phase 1 rifle gunshot core with FriedlanderBlast, steel ModalBank bolt mechanics, macro expressions, automation, and main/dry/mech stems",
        file: "presets/phase1_gunshot_core.physfx.json",
        contents: PHASE1_GUNSHOT_CORE_JSON,
    },
    StarterPatchMeta {
        name: "steel_impact",
        category: "impact.metal",
        description: "Hertzian ContactExciter striking a 48-mode steel ModalBank through GameFeelMaster with main and dry outputs",
        file: "presets/steel_impact.physfx.json",
        contents: STEEL_IMPACT_JSON,
    },
    StarterPatchMeta {
        name: "utility_synth_sweep",
        category: "utility.synth",
        description: "Full Phase 1 utility showcase (Oscillator, Noise, Envelope, ControlMix, Filter, 4x Waveshaper) with ControlRate modulation, automation, and PDC alignment",
        file: "presets/utility_synth_sweep.physfx.json",
        contents: UTILITY_SYNTH_SWEEP_JSON,
    },
];

pub const CANONICAL_MATERIALS_PRESET_NAME: &str = "canonical_materials";
pub const CANONICAL_MATERIALS_FILE: &str = "presets/materials/canonical_materials.json";

/// Resolved preset payload ready to emit to stdout or a file.
#[derive(Clone, Debug)]
pub struct ResolvedPreset {
    pub name: String,
    pub kind: &'static str,
    pub contents: String,
}

/// Returns all built-in starter patch descriptors in deterministic sorted order.
pub fn starter_patches() -> &'static [StarterPatchMeta] {
    STARTER_PATCHES
}

/// Formats `physfx_graph::material_presets_json()` as deterministic pretty JSON with a trailing newline.
pub fn canonical_materials_pretty() -> Result<String, EngineError> {
    let val = physfx_graph::material_presets_json();
    let mut s = serde_json::to_string_pretty(&val).map_err(IoError::Serialize)?;
    s.push('\n');
    Ok(s)
}

/// Builds the machine-readable JSON catalog returned by `physfx preset list --json`.
pub fn list_presets_json() -> Value {
    let patches: Vec<Value> = STARTER_PATCHES
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "category": p.category,
                "description": p.description,
                "file": p.file,
            })
        })
        .collect();

    let material_entries = physfx_graph::material_presets_json();
    json!({
        "status": "ok",
        "patches": patches,
        "materials": [
            {
                "name": CANONICAL_MATERIALS_PRESET_NAME,
                "description": "Canonical physical material modal tables (steel, aluminum, concrete, glass, wood, brass)",
                "file": CANONICAL_MATERIALS_FILE,
                "entries": material_entries,
            }
        ]
    })
}

/// Resolves a preset by name (starter patch or `canonical_materials`), returning Exit Code 3
/// (`GraphError::SchemaValidation`) with a Levenshtein typo suggestion if unknown.
pub fn resolve_preset(name: &str) -> Result<ResolvedPreset, EngineError> {
    for patch in STARTER_PATCHES {
        if patch.name == name {
            return Ok(ResolvedPreset {
                name: patch.name.to_string(),
                kind: "patch",
                contents: patch.contents.to_string(),
            });
        }
    }

    if name == CANONICAL_MATERIALS_PRESET_NAME || name == "materials" {
        return Ok(ResolvedPreset {
            name: CANONICAL_MATERIALS_PRESET_NAME.to_string(),
            kind: "materials",
            contents: canonical_materials_pretty()?,
        });
    }

    let candidates = STARTER_PATCHES
        .iter()
        .map(|p| p.name)
        .chain(std::iter::once(CANONICAL_MATERIALS_PRESET_NAME));
    let suggestion = suggest_nearest(name, candidates);

    Err(EngineError::Graph(GraphError::SchemaValidation {
        json_pointer: "/preset".to_string(),
        message: format!("unknown preset `{name}`"),
        suggestion,
    }))
}
