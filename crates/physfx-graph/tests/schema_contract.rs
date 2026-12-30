//! Phase 0 schema contract tests for `physfx-graph`.

use physfx_graph::{parse_patch_json, patch_json_schema};

#[test]
fn canonical_v2_rifle_patch_parses_and_rejects_unknown_fields() {
    let patch_json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "assault_rifle_556_downrange",
        "category": "weapon.gunshot",
        "description": "Supersonic 5.56mm rifle shot"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "bit_depth": "pcm24",
        "duration_s": 1.8,
        "seed": 42019,
        "post_process": {
          "trim_leading_silence": false,
          "auto_trim_tail_db": -72.0,
          "tail_fade_out_ms": 15.0,
          "normalize": {
            "mode": "momentary_max_lufs",
            "target_lufs": -14.0,
            "true_peak_ceiling_dbtp": -1.0
          }
        }
      },
      "macros": {
        "listener_distance_m": { "default": 25.0, "min": 1.0, "max": 500.0 },
        "barrel_length_m": { "default": 0.40, "min": 0.15, "max": 0.75 }
      },
      "variations": {
        "jitter": [
          { "target": "nodes.muzzle_blast.params.positive_phase_ms", "distribution": "log_normal", "range_pct": 0.08 }
        ]
      },
      "events": [
        { "id": "ignition", "time_s": 0.002, "target": "muzzle_blast", "velocity": 1.0 }
      ],
      "automation": [
        {
          "target": "macros.listener_distance_m",
          "points": [
            { "time_s": 0.0, "value": 25.0, "curve": "linear" },
            { "time_s": 1.0, "value": 50.0, "curve": "smoothstep" }
          ]
        }
      ],
      "nodes": {
        "muzzle_blast": {
          "type": "FriedlanderBlast",
          "config": { "mode": "Parametric" },
          "params": {
            "peak_pressure_kpa": 45.0,
            "positive_phase_ms": "0.85 + 0.6 * macros.barrel_length_m"
          }
        }
      },
      "connections": [],
      "outputs": {
        "main": "muzzle_blast.out"
      }
    }"#;

    let patch = parse_patch_json(patch_json).expect("valid v2.0 patch should parse");
    assert_eq!(patch.schema_version, "2.0");
    assert_eq!(patch.automation.len(), 1);

    // Unknown fields must be rejected immediately (`deny_unknown_fields`).
    let bad_json = patch_json.replace("\"seed\": 42019,", "\"seed\": 42019, \"bogus_field\": 1,");
    assert!(parse_patch_json(&bad_json).is_err());

    // JSON Schema Draft 2020-12 must serialize cleanly.
    let schema = patch_json_schema();
    let rendered = serde_json::to_string(&schema).unwrap();
    assert!(rendered.contains("schema_version"));
}
