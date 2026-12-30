use physfx_graph::{
    AutomationCurve, AutomationLane, AutomationPoint, AutomationTarget, CompiledAutomationLane,
    GraphError,
};

fn pt(time_s: f64, value: f64, curve: AutomationCurve) -> AutomationPoint {
    AutomationPoint {
        time_s,
        value,
        curve,
    }
}

fn lane(target: &str, points: Vec<AutomationPoint>) -> AutomationLane {
    AutomationLane {
        target: target.to_string(),
        points,
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

#[test]
fn step_and_linear_curves_with_boundary_clamping() {
    let compiled = CompiledAutomationLane::compile(
        &lane(
            "macros.rpm",
            vec![
                pt(1.0, 1000.0, AutomationCurve::Step),
                pt(2.0, 3000.0, AutomationCurve::Linear),
                pt(4.0, 5000.0, AutomationCurve::Linear),
            ],
        ),
        0,
    )
    .unwrap();

    assert_eq!(compiled.target(), &AutomationTarget::Macro("rpm".into()));

    // Clamp before first point and after last point
    assert_close(compiled.eval(0.0), 1000.0, 1e-12);
    assert_close(compiled.eval(-5.0), 1000.0, 1e-12);
    assert_close(compiled.eval(1.0), 1000.0, 1e-12);
    assert_close(compiled.eval(1.9999), 1000.0, 1e-12);
    // Exact step at t = 2.0
    assert_close(compiled.eval(2.0), 3000.0, 1e-12);
    // Linear segment [2.0, 4.0]
    assert_close(compiled.eval(2.5), 3500.0, 1e-12);
    assert_close(compiled.eval(3.0), 4000.0, 1e-12);
    assert_close(compiled.eval(4.0), 5000.0, 1e-12);
    assert_close(compiled.eval(10.0), 5000.0, 1e-12);
    // Infinite / NaN clamping safety
    assert_close(compiled.eval(f64::NEG_INFINITY), 1000.0, 1e-12);
    assert_close(compiled.eval(f64::INFINITY), 5000.0, 1e-12);
    assert_close(compiled.eval(f64::NAN), 1000.0, 1e-12);
}

#[test]
fn exp_curve_positive_and_safe_fallback() {
    // Positive endpoints: geometric mean at midpoint sqrt(100 * 900) = 300
    let pos = CompiledAutomationLane::compile(
        &lane(
            "macros.freq",
            vec![
                pt(0.0, 100.0, AutomationCurve::Exp),
                pt(2.0, 900.0, AutomationCurve::Linear),
            ],
        ),
        0,
    )
    .unwrap();
    assert_close(pos.eval(0.0), 100.0, 1e-12);
    assert_close(pos.eval(1.0), 300.0, 1e-10);
    assert_close(pos.eval(2.0), 900.0, 1e-12);

    // Zero or negative endpoint: safe linear fallback (never NaN!)
    let fallback = CompiledAutomationLane::compile(
        &lane(
            "nodes.filt.params.gain_db",
            vec![
                pt(0.0, -6.0, AutomationCurve::Exp),
                pt(1.0, 6.0, AutomationCurve::Exp),
                pt(2.0, 0.0, AutomationCurve::Linear),
            ],
        ),
        0,
    )
    .unwrap();
    assert_close(fallback.eval(0.5), 0.0, 1e-12);
    assert_close(fallback.eval(1.5), 3.0, 1e-12);
}

#[test]
fn smoothstep_curve_exact_polynomial() {
    let smooth = CompiledAutomationLane::compile(
        &lane(
            "macros.mix",
            vec![
                pt(0.0, 0.0, AutomationCurve::Smoothstep),
                pt(1.0, 1.0, AutomationCurve::Linear),
            ],
        ),
        0,
    )
    .unwrap();

    // 3t^2 - 2t^3
    assert_close(smooth.eval(0.0), 0.0, 1e-12);
    assert_close(smooth.eval(0.25), 3.0 * 0.0625 - 2.0 * 0.015625, 1e-12);
    assert_close(smooth.eval(0.5), 0.5, 1e-12);
    assert_close(smooth.eval(0.75), 3.0 * 0.5625 - 2.0 * 0.421875, 1e-12);
    assert_close(smooth.eval(1.0), 1.0, 1e-12);
}

#[test]
fn cubic_curve_is_monotone_and_never_overshoots_plateaus() {
    // Classic overshoot trap for unconstrained Catmull-Rom: ramp 0 -> 1 then flat plateau 1 -> 1
    let cubic = CompiledAutomationLane::compile(
        &lane(
            "macros.throttle",
            vec![
                pt(0.0, 0.0, AutomationCurve::Cubic),
                pt(1.0, 1.0, AutomationCurve::Cubic),
                pt(2.0, 1.0, AutomationCurve::Cubic),
                pt(2.2, 0.0, AutomationCurve::Linear),
            ],
        ),
        0,
    )
    .unwrap();

    // Verify monotonicity on [0, 1] and strict bounds [0, 1] everywhere (no overshoot!)
    let mut prev = -1.0;
    for k in 0..=100 {
        let t = k as f64 * 0.01;
        let y = cubic.eval(t);
        assert!((0.0..=1.0).contains(&y), "overshoot at t={t}: y={y}");
        assert!(y >= prev - 1e-12, "non-monotone at t={t}: {y} < {prev}");
        prev = y;
    }
    // Flat plateau [1, 2] stays strictly at 1.0
    for k in 0..=50 {
        let t = 1.0 + k as f64 * 0.02;
        assert_close(cubic.eval(t), 1.0, 1e-12);
    }
    // Rapid non-uniform drop [2.0, 2.2] stays strictly within [0.0, 1.0]
    for k in 0..=50 {
        let t = 2.0 + k as f64 * 0.004;
        let y = cubic.eval(t);
        assert!(
            (0.0..=1.0).contains(&y),
            "overshoot on steep drop at t={t}: {y}"
        );
    }
}

#[test]
fn coincident_timestamps_produce_clean_right_continuous_jumps() {
    let jump = CompiledAutomationLane::compile(
        &lane(
            "macros.x",
            vec![
                pt(0.0, 1.0, AutomationCurve::Linear),
                pt(1.0, 1.0, AutomationCurve::Linear),
                pt(1.0, 5.0, AutomationCurve::Linear),
                pt(2.0, 9.0, AutomationCurve::Linear),
            ],
        ),
        0,
    )
    .unwrap();

    assert_close(jump.eval(0.5), 1.0, 1e-12);
    assert_close(jump.eval(0.999999), 1.0, 1e-12);
    assert_close(jump.eval(1.0), 5.0, 1e-12);
    assert_close(jump.eval(1.5), 7.0, 1e-12);
    assert_close(jump.eval(2.0), 9.0, 1e-12);
}

#[test]
fn automation_validation_errors_report_exact_json_pointers() {
    // Empty points
    let err = CompiledAutomationLane::compile(&lane("macros.x", vec![]), 2).unwrap_err();
    match err {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/automation/2/points");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Decreasing time_s
    let err = CompiledAutomationLane::compile(
        &lane(
            "macros.x",
            vec![
                pt(0.0, 0.0, AutomationCurve::Linear),
                pt(1.5, 1.0, AutomationCurve::Linear),
                pt(1.2, 2.0, AutomationCurve::Linear),
            ],
        ),
        1,
    )
    .unwrap_err();
    match err {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/automation/1/points/2/time_s");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Negative time_s
    let err = CompiledAutomationLane::compile(
        &lane("macros.x", vec![pt(-0.1, 0.0, AutomationCurve::Linear)]),
        0,
    )
    .unwrap_err();
    match err {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/automation/0/points/0/time_s");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Reject automating config fields
    let err = CompiledAutomationLane::compile(
        &lane(
            "nodes.blast.config.mode",
            vec![pt(0.0, 1.0, AutomationCurve::Linear)],
        ),
        3,
    )
    .unwrap_err();
    match err {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/automation/3/target");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}
