mod common;

use std::collections::BTreeMap;

use common::mock_registry;
use physfx_graph::{
    AutomationCurve, AutomationLane, AutomationPoint, ConnectionSpec, GraphError, ParamValue,
    default_registry, parse_patch_json, parse_patch_toml, validate_patch,
};

fn base_valid_json() -> &'static str {
    r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "test_patch",
        "category": "test",
        "description": "Base valid test patch"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "duration_s": 0.5,
        "seed": 42
      },
      "macros": {
        "intensity": { "default": 0.5, "min": 0.0, "max": 1.0 }
      },
      "events": [
        { "id": "hit", "time_s": 0.01, "target": "src", "velocity": 1.0 }
      ],
      "nodes": {
        "src": {
          "type": "MockImpulseSource",
          "config": { "auto_fire": false },
          "params": { "gain": "1.0 + macros.intensity" }
        },
        "fx": {
          "type": "MockLatencyFx",
          "config": { "latency_samples": 16 },
          "params": { "gain": 1.0 }
        },
        "bus": {
          "type": "MockStereoBus",
          "config": {},
          "params": { "gain": 1.0 }
        }
      },
      "connections": [
        { "from": "src.out", "to": "fx.in", "gain_db": 0.0 },
        { "from": "fx.out", "to": "bus.in", "gain_db": 0.0 }
      ],
      "outputs": {
        "main": "bus.out"
      }
    }"#
}

#[test]
fn valid_patch_passes_and_default_registry_contains_phase1_builtins() {
    let reg = mock_registry();
    let patch = parse_patch_json(base_valid_json()).unwrap();
    let validated = validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();
    assert_eq!(validated.topo_order, vec!["src", "fx", "bus"]);

    let defaults = default_registry();
    assert_eq!(defaults.len(), 23);
    for expected in [
        "FriedlanderBlast",
        "BallisticNWave",
        "FireballTurbulence",
        "FirearmBlast",
        "ModalBank",
        "ContactExciter",
        "CoupledFrictionModal",
        "AeolianWhoosh",
        "ElectricArc",
        "MinnaertBubbleStream",
        "RotorBladeBank",
        "TurbineSpool",
        "PistonEngine1D",
        "AtmosphericPropagation",
        "AcousticSpace",
        "SpatialPanner",
        "GameFeelMaster",
        "utility.Oscillator",
        "utility.Noise",
        "utility.Filter",
        "utility.Envelope",
        "utility.Waveshaper",
        "utility.ControlMix",
    ] {
        assert!(
            defaults.contains(expected),
            "default_registry() missing built-in `{expected}`"
        );
    }
}

#[test]
fn parse_patch_json_and_toml_suggest_nearest_field_on_unknown_fields() {
    // Unknown field inside `render`: `sampl_rate` -> `/render/sampl_rate`, suggestion `sample_rate`
    let bad_json = base_valid_json().replace("\"sample_rate\"", "\"sampl_rate\"");
    let err = parse_patch_json(&bad_json).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/render/sampl_rate");
            assert_eq!(suggestion.as_deref(), Some("sample_rate"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Unknown field inside a node instance: `paramz` -> `/nodes/src/paramz`, suggestion `params`
    let bad_node = base_valid_json().replace(
        "\"params\": { \"gain\": \"1.0",
        "\"paramz\": { \"gain\": \"1.0",
    );
    let err = parse_patch_json(&bad_node).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/src/paramz");
            assert_eq!(suggestion.as_deref(), Some("params"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Unknown enum variant in TOML
    let bad_toml = r#"
schema_version = "2.0"
connections = []
[meta]
name = "t"
category = "c"
[render]
sample_rate = 48000
channels = 2
bit_depth = "pcm25"
duration_s = 1.0
[nodes]
[outputs]
"#;
    let err = parse_patch_toml(bad_toml).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/render/bit_depth");
            assert!(
                matches!(suggestion.as_deref(), Some("pcm24" | "pcm16")),
                "unexpected suggestion: {suggestion:?}"
            );
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}

#[test]
fn exit3_schema_bounds_and_macro_override_validation() {
    let reg = mock_registry();
    let patch = parse_patch_json(base_valid_json()).unwrap();

    // Out-of-bounds macro override -> SchemaValidation (Exit 3)
    let mut overrides = BTreeMap::new();
    overrides.insert("intensity".to_string(), 1.5);
    let err = validate_patch(&patch, &reg, &overrides).unwrap_err();
    match err {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/macros/intensity");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Unknown macro override with typo suggestion -> SchemaValidation (Exit 3)
    let mut bad_override = BTreeMap::new();
    bad_override.insert("intensitty".to_string(), 0.5);
    let err = validate_patch(&patch, &reg, &bad_override).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/macros/intensitty");
            assert_eq!(suggestion.as_deref(), Some("intensity"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Unknown node type with typo suggestion
    let mut bad_type = patch.clone();
    bad_type.nodes.get_mut("fx").unwrap().node_type = "MockLatncyFx".to_string();
    let err = validate_patch(&bad_type, &reg, &BTreeMap::new()).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/fx/type");
            assert_eq!(suggestion.as_deref(), Some("MockLatencyFx"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Param placed in config or unknown config key
    let mut bad_cfg = patch.clone();
    bad_cfg
        .nodes
        .get_mut("fx")
        .unwrap()
        .config
        .insert("latncy_samples".to_string(), serde_json::json!(8));
    let err = validate_patch(&bad_cfg, &reg, &BTreeMap::new()).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/fx/config/latncy_samples");
            assert_eq!(suggestion.as_deref(), Some("latency_samples"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Static param out of bounds
    let mut bad_param = patch.clone();
    bad_param
        .nodes
        .get_mut("fx")
        .unwrap()
        .params
        .insert("gain".to_string(), ParamValue::Number(50.0));
    let err = validate_patch(&bad_param, &reg, &BTreeMap::new()).unwrap_err();
    match err {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/nodes/fx/params/gain");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Bad schema_version
    let mut bad_ver = patch.clone();
    bad_ver.schema_version = "1.0".to_string();
    assert!(matches!(
        validate_patch(&bad_ver, &reg, &BTreeMap::new()),
        Err(GraphError::SchemaValidation { json_pointer, .. }) if json_pointer == "/schema_version"
    ));

    // Bad channels & duration
    let mut bad_ch = patch.clone();
    bad_ch.render.channels = 4;
    assert!(matches!(
        validate_patch(&bad_ch, &reg, &BTreeMap::new()),
        Err(GraphError::SchemaValidation { json_pointer, .. }) if json_pointer == "/render/channels"
    ));

    let mut bad_dur = patch.clone();
    bad_dur.render.duration_s = 0.0;
    assert!(matches!(
        validate_patch(&bad_dur, &reg, &BTreeMap::new()),
        Err(GraphError::SchemaValidation { json_pointer, .. }) if json_pointer == "/render/duration_s"
    ));
}

#[test]
fn exit3_rejects_automating_config_fields() {
    let reg = mock_registry();

    // Direct `nodes.fx.config.latency_samples`
    let mut p1 = parse_patch_json(base_valid_json()).unwrap();
    p1.automation.push(AutomationLane {
        target: "nodes.fx.config.latency_samples".to_string(),
        points: vec![AutomationPoint {
            time_s: 0.0,
            value: 16.0,
            curve: AutomationCurve::Linear,
        }],
    });
    let err = validate_patch(&p1, &reg, &BTreeMap::new()).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/automation/0/target");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Sneaky `nodes.fx.params.latency_samples` where `latency_samples` is actually a config field
    let mut p2 = parse_patch_json(base_valid_json()).unwrap();
    p2.automation.push(AutomationLane {
        target: "nodes.fx.params.latency_samples".to_string(),
        points: vec![AutomationPoint {
            time_s: 0.0,
            value: 16.0,
            curve: AutomationCurve::Linear,
        }],
    });
    let err = validate_patch(&p2, &reg, &BTreeMap::new()).unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/automation/0/target");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}

#[test]
fn exit4_cycle_detection_missing_port_direction_and_type_mismatch() {
    let reg = mock_registry();

    // 1. Cycle detection (fx -> fx2 -> fx)
    let mut cyc = parse_patch_json(base_valid_json()).unwrap();
    cyc.nodes
        .insert("fx2".to_string(), cyc.nodes.get("fx").unwrap().clone());
    cyc.connections.push(ConnectionSpec {
        from: "fx.out".to_string(),
        to: "fx2.in".to_string(),
        gain_db: 0.0,
    });
    cyc.connections.push(ConnectionSpec {
        from: "fx2.out".to_string(),
        to: "fx.in".to_string(),
        gain_db: 0.0,
    });
    let err = validate_patch(&cyc, &reg, &BTreeMap::new()).unwrap_err();
    assert!(
        matches!(&err, GraphError::Topology(msg) if msg.contains("cycle")),
        "expected cycle Topology error, got {err:?}"
    );

    // 2. Self-loop cycle
    let mut self_loop = parse_patch_json(base_valid_json()).unwrap();
    self_loop.connections.push(ConnectionSpec {
        from: "fx.out".to_string(),
        to: "fx.in".to_string(),
        gain_db: 0.0,
    });
    assert!(matches!(
        validate_patch(&self_loop, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("self-loop")
    ));

    // 3. Missing port
    let mut missing = parse_patch_json(base_valid_json()).unwrap();
    missing.connections[0].to = "fx.nonexistent".to_string();
    assert!(matches!(
        validate_patch(&missing, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("unknown")
    ));

    // 4. Wrong port direction (Input used as source)
    let mut wrong_dir = parse_patch_json(base_valid_json()).unwrap();
    wrong_dir.connections[0].from = "fx.in".to_string();
    assert!(matches!(
        validate_patch(&wrong_dir, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("Input port")
    ));

    // 5. Type mismatch: EventTrigger -> AudioMono
    let mut ev_mismatch = parse_patch_json(base_valid_json()).unwrap();
    ev_mismatch.nodes.insert(
        "ev".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockEventEmitter".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    ev_mismatch.connections.push(ConnectionSpec {
        from: "ev.trig_out".to_string(),
        to: "fx.in".to_string(),
        gain_db: 0.0,
    });
    assert!(matches!(
        validate_patch(&ev_mismatch, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("incompatible port types")
    ));

    // 6. Type mismatch: ControlRate -> AudioMono
    let mut ctrl_mismatch = parse_patch_json(base_valid_json()).unwrap();
    ctrl_mismatch.nodes.insert(
        "ctrl".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    ctrl_mismatch.connections.push(ConnectionSpec {
        from: "ctrl.out".to_string(),
        to: "fx.in".to_string(),
        gain_db: 0.0,
    });
    assert!(matches!(
        validate_patch(&ctrl_mismatch, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("incompatible port types")
    ));
}

#[test]
fn exit4_multi_writer_control_rate_is_rejected() {
    let reg = mock_registry();

    // Case A: Two ControlRate connections into same ControlRate input port
    let mut p = parse_patch_json(base_valid_json()).unwrap();
    p.nodes.insert(
        "c1".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    p.nodes.insert(
        "c2".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    p.nodes.insert(
        "scale".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlScale".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    p.connections.push(ConnectionSpec {
        from: "c1.out".to_string(),
        to: "scale.in".to_string(),
        gain_db: 0.0,
    });
    p.connections.push(ConnectionSpec {
        from: "c2.out".to_string(),
        to: "scale.in".to_string(),
        gain_db: 0.0,
    });
    let err = validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err();
    assert!(
        matches!(&err, GraphError::Topology(msg) if msg.contains("multi-writer") && msg.contains("ControlMix")),
        "expected multi-writer Topology error, got {err:?}"
    );

    // Case B: Two ControlRate connections modulating the same node param
    let mut p2 = parse_patch_json(base_valid_json()).unwrap();
    p2.nodes.insert(
        "c1".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    p2.nodes.insert(
        "c2".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    p2.connections.push(ConnectionSpec {
        from: "c1.out".to_string(),
        to: "fx.params.gain".to_string(),
        gain_db: 0.0,
    });
    p2.connections.push(ConnectionSpec {
        from: "c2.out".to_string(),
        to: "fx.gain".to_string(),
        gain_db: 0.0,
    });
    let err = validate_patch(&p2, &reg, &BTreeMap::new()).unwrap_err();
    assert!(
        matches!(&err, GraphError::Topology(msg) if msg.contains("multi-writer")),
        "expected multi-writer param Topology error, got {err:?}"
    );
}

#[test]
fn node_json_schema_emits_draft_2020_12_with_config_params_and_ports() {
    let reg = mock_registry();
    let schema = reg.node_json_schema("MockLatencyFx").unwrap();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["title"], "MockLatencyFx");
    assert!(schema["properties"]["config"]["properties"]["latency_samples"].is_object());
    assert_eq!(
        schema["properties"]["params"]["properties"]["gain"]["minimum"],
        0.0
    );
    assert_eq!(
        schema["properties"]["params"]["properties"]["gain"]["maximum"],
        10.0
    );
    assert_eq!(
        schema["properties"]["params"]["properties"]["gain"]["oneOf"][1]["$ref"],
        "#/$defs/ExprString"
    );
    assert_eq!(schema["ports"].as_array().unwrap().len(), 2);
}

#[test]
fn outputs_and_mixed_control_automation_conflicts_are_caught() {
    let reg = mock_registry();

    // Missing "main" output -> SchemaValidation at /outputs
    let mut no_main = parse_patch_json(base_valid_json()).unwrap();
    no_main.outputs.clear();
    no_main
        .outputs
        .insert("dry".to_string(), "src.out".to_string());
    assert!(matches!(
        validate_patch(&no_main, &reg, &BTreeMap::new()),
        Err(GraphError::SchemaValidation { json_pointer, .. }) if json_pointer == "/outputs"
    ));

    // Non-audio output port -> Topology (Exit 4)
    let mut ctrl_out = parse_patch_json(base_valid_json()).unwrap();
    ctrl_out.nodes.insert(
        "c".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    ctrl_out
        .outputs
        .insert("bad".to_string(), "c.out".to_string());
    assert!(matches!(
        validate_patch(&ctrl_out, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("non-audio")
    ));

    // Audio port attempting to modulate a node param -> Topology (Exit 4)
    let mut audio_to_param = parse_patch_json(base_valid_json()).unwrap();
    audio_to_param.connections.push(ConnectionSpec {
        from: "src.out".to_string(),
        to: "fx.params.gain".to_string(),
        gain_db: 0.0,
    });
    assert!(matches!(
        validate_patch(&audio_to_param, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("ControlRate")
    ));

    // Automation lane + ControlRate connection targeting the same node param -> multi-writer Topology (Exit 4)
    let mut conflict = parse_patch_json(base_valid_json()).unwrap();
    conflict.nodes.insert(
        "c".to_string(),
        physfx_graph::NodeInstance {
            node_type: "MockControlGen".to_string(),
            config: BTreeMap::new(),
            params: BTreeMap::new(),
        },
    );
    conflict.automation.push(AutomationLane {
        target: "nodes.fx.params.gain".to_string(),
        points: vec![AutomationPoint {
            time_s: 0.0,
            value: 1.0,
            curve: AutomationCurve::Linear,
        }],
    });
    conflict.connections.push(ConnectionSpec {
        from: "c.out".to_string(),
        to: "fx.params.gain".to_string(),
        gain_db: 0.0,
    });
    assert!(matches!(
        validate_patch(&conflict, &reg, &BTreeMap::new()),
        Err(GraphError::Topology(msg)) if msg.contains("multi-writer")
    ));
}
