//! Built-in starter patches and canonical physical material modal tables embedded at
//! compile time so both `physfx preset` (CLI) and the `preset` MCP tool work identically
//! from any working directory.

use physfx_graph::{GraphError, suggest_nearest};
use physfx_io::IoError;
use serde_json::{Value, json};

use crate::EngineError;

const ASSAULT_RIFLE_556_DOWNRANGE_JSON: &str =
    include_str!("../../../presets/assault_rifle_556_downrange.physfx.json");
const BRAKE_SQUEAL_JSON: &str = include_str!("../../../presets/brake_squeal.physfx.json");
const EXPLOSION_ARTILLERY_JSON: &str =
    include_str!("../../../presets/explosion_artillery.physfx.json");
const FRIEDLANDER_BLAST_JSON: &str = include_str!("../../../presets/friedlander_blast.physfx.json");
const HELI_ROTOR_JSON: &str = include_str!("../../../presets/heli_rotor.physfx.json");
const JET_TURBINE_PASS_JSON: &str = include_str!("../../../presets/jet_turbine_pass.physfx.json");
const LIGHTNING_STRIKE_JSON: &str = include_str!("../../../presets/lightning_strike.physfx.json");
const PHASE1_GUNSHOT_CORE_JSON: &str =
    include_str!("../../../presets/phase1_gunshot_core.physfx.json");
const POURING_WATER_JSON: &str = include_str!("../../../presets/pouring_water.physfx.json");
const STEEL_IMPACT_JSON: &str = include_str!("../../../presets/steel_impact.physfx.json");
const SWORD_WHOOSH_JSON: &str = include_str!("../../../presets/sword_whoosh.physfx.json");
const UTILITY_SYNTH_SWEEP_JSON: &str =
    include_str!("../../../presets/utility_synth_sweep.physfx.json");
const V8_MUSCLE_LOOP_JSON: &str = include_str!("../../../presets/v8_muscle_loop.physfx.json");
const V8_MUSCLE_SWEEP_JSON: &str = include_str!("../../../presets/v8_muscle_sweep.physfx.json");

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
        name: "assault_rifle_556_downrange",
        category: "weapon.gunshot",
        description: "Canonical Section 5.1 supersonic 5.56mm rifle shot with Mach-cone BallisticNWave crack, AtmosphericPropagation, steel bolt mechanics, OutdoorTerrain tail, jitter, and 4 stems",
        file: "presets/assault_rifle_556_downrange.physfx.json",
        contents: ASSAULT_RIFLE_556_DOWNRANGE_JSON,
    },
    StarterPatchMeta {
        name: "brake_squeal",
        category: "contact.friction",
        description: "Two-way coupled steel disc brake stick-slip squeal (CoupledFrictionModal) with slide_velocity_mps deceleration automation, IndoorShoebox space, and GameFeelMaster",
        file: "presets/brake_squeal.physfx.json",
        contents: BRAKE_SQUEAL_JSON,
    },
    StarterPatchMeta {
        name: "explosion_artillery",
        category: "weapon.explosion",
        description: "Artillery detonation combining TNT-yield FriedlanderBlast shockwave, Ffowcs Williams FireballTurbulence crackle, AtmosphericPropagation, OutdoorTerrain tail, and GameFeelMaster",
        file: "presets/explosion_artillery.physfx.json",
        contents: EXPLOSION_ARTILLERY_JSON,
    },
    StarterPatchMeta {
        name: "friedlander_blast",
        category: "weapon.explosion",
        description: "Modified Friedlander TNT-yield blast overpressure wave with GameFeelMaster and offline loudness normalization",
        file: "presets/friedlander_blast.physfx.json",
        contents: FRIEDLANDER_BLAST_JSON,
    },
    StarterPatchMeta {
        name: "heli_rotor",
        category: "engine.rotor",
        description: "Twin-rotor helicopter combining 4-blade main RotorBladeBank (FW-H + descent BVI slap) and 5:1 gearbox-locked tail RotorBladeBank through SpatialPanner, OutdoorTerrain, and GameFeelMaster",
        file: "presets/heli_rotor.physfx.json",
        contents: HELI_ROTOR_JSON,
    },
    StarterPatchMeta {
        name: "jet_turbine_pass",
        category: "engine.turbine",
        description: "Overhead fighter jet Doppler flyby combining dual-spool TurbineSpool (intake whine + buzz-saw sweeping into roaring aft jet + afterburner), Doppler AtmosphericPropagation, SpatialPanner, OutdoorTerrain, and GameFeelMaster",
        file: "presets/jet_turbine_pass.physfx.json",
        contents: JET_TURBINE_PASS_JSON,
    },
    StarterPatchMeta {
        name: "lightning_strike",
        category: "weather.electric",
        description: "Close cloud-to-ground lightning strike combining SingleBolt ElectricArc plasma whip-crack, multi-path staggered FriedlanderBlast thunderclaps, rolling sky rumble, AtmosphericPropagation, mountain valley tail, and GameFeelMaster",
        file: "presets/lightning_strike.physfx.json",
        contents: LIGHTNING_STRIKE_JSON,
    },
    StarterPatchMeta {
        name: "phase1_gunshot_core",
        category: "weapon.gunshot",
        description: "Close-up shooter-perspective rifle gunshot with FriedlanderBlast propellant shock + gas bark, crisp damped steel ModalBank bolt mechanics, automation, and main/dry/mech stems",
        file: "presets/phase1_gunshot_core.physfx.json",
        contents: PHASE1_GUNSHOT_CORE_JSON,
    },
    StarterPatchMeta {
        name: "pouring_water",
        category: "fluid.liquid",
        description: "Continuous natural pouring water combining 64-voice MinnaertBubbleStream (warm glugging bubble radii, rising pinch-off chirp, gurgling flow bed), IndoorShoebox space, and GameFeelMaster",
        file: "presets/pouring_water.physfx.json",
        contents: POURING_WATER_JSON,
    },
    StarterPatchMeta {
        name: "steel_impact",
        category: "impact.metal",
        description: "Heavy steel-on-steel impact (hammer or blade striking a resonant steel bar/plate) with Hertzian contact clack, 48-mode steel ModalBank, tight room reflections, and GameFeelMaster",
        file: "presets/steel_impact.physfx.json",
        contents: STEEL_IMPACT_JSON,
    },
    StarterPatchMeta {
        name: "sword_whoosh",
        category: "weapon.melee",
        description: "Melee blade swing combining Strouhal vortex-shedding AeolianWhoosh (animated airspeed_mps), SpatialPanner azimuth sweep, and GameFeelMaster",
        file: "presets/sword_whoosh.physfx.json",
        contents: SWORD_WHOOSH_JSON,
    },
    StarterPatchMeta {
        name: "utility_synth_sweep",
        category: "utility.synth",
        description: "Full Phase 1 utility showcase (Oscillator, Noise, Envelope, ControlMix, Filter, 4x Waveshaper) with ControlRate modulation, automation, and PDC alignment",
        file: "presets/utility_synth_sweep.physfx.json",
        contents: UTILITY_SYNTH_SWEEP_JSON,
    },
    StarterPatchMeta {
        name: "v8_muscle_loop",
        category: "engine.piston",
        description: "Steady-state 5.0L 4-stroke crossplane V8 loop and RTPC sweep patch (PistonEngine1D) with unequal primary headers, dual Helmholtz muffler chambers, SpatialPanner, OutdoorTerrain, and GameFeelMaster",
        file: "presets/v8_muscle_loop.physfx.json",
        contents: V8_MUSCLE_LOOP_JSON,
    },
    StarterPatchMeta {
        name: "v8_muscle_sweep",
        category: "engine.piston",
        description: "5.0L 4-stroke crossplane V8 muscle car rev sweep (PistonEngine1D) with continuous RPM/throttle automation, off-throttle overrun pops, unequal headers, dual Helmholtz mufflers, SpatialPanner, OutdoorTerrain, and GameFeelMaster",
        file: "presets/v8_muscle_sweep.physfx.json",
        contents: V8_MUSCLE_SWEEP_JSON,
    },
];

pub const CANONICAL_MATERIALS_PRESET_NAME: &str = "canonical_materials";
pub const CANONICAL_MATERIALS_FILE: &str = "presets/materials/canonical_materials.json";

/// Resolved preset payload ready to emit to stdout, return over MCP, or write to disk.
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

/// Builds the machine-readable JSON catalog returned by `physfx preset list --json` and MCP `preset`.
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
