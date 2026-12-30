use std::collections::BTreeMap;

use physfx_core::math::{PI, cos, db_to_lin, exp, lin_to_db, ln, pow, sin, sqrt};
use physfx_graph::{GraphError, compile_expr, compile_expr_with_deps, expr_macro_slots};

fn slots(names: &[&str]) -> BTreeMap<String, u16> {
    let mut sorted: Vec<&str> = names.to_vec();
    sorted.sort_unstable();
    sorted
        .into_iter()
        .enumerate()
        .map(|(i, n)| (n.to_string(), i as u16))
        .collect()
}

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

#[test]
fn canonical_spec_expressions_compile_and_eval() {
    let m = slots(&["barrel_length_m", "x"]);
    // Sorted slots: barrel_length_m -> 0, x -> 1
    assert_eq!(m["barrel_length_m"], 0);
    assert_eq!(m["x"], 1);

    let c1 = compile_expr_with_deps(
        "0.85 + 0.6 * macros.barrel_length_m",
        &m,
        "/nodes/muzzle_blast/params/positive_phase_ms",
    )
    .unwrap();
    assert_eq!(c1.used_macros, vec![0]);
    assert_eq!(expr_macro_slots(&c1.program), vec![0]);
    assert_close(c1.program.eval(&[0.40, 0.0]).unwrap(), 1.09, 1e-12);

    let c2 = compile_expr_with_deps(
        "clamp(db_to_lin(-6.0) * sin(macros.x), 0.0, 1.0)",
        &m,
        "/nodes/test/params/gain",
    )
    .unwrap();
    assert_eq!(c2.used_macros, vec![1]);
    let expected = (db_to_lin(-6.0) * sin(PI * 0.5)).clamp(0.0, 1.0);
    assert_close(c2.program.eval(&[0.0, PI * 0.5]).unwrap(), expected, 1e-12);
    // Negative sine gets clamped to 0.0
    assert_close(c2.program.eval(&[0.0, -PI * 0.5]).unwrap(), 0.0, 1e-12);
}

#[test]
fn operator_precedence_associativity_unary_and_scientific_notation() {
    let m = BTreeMap::new();

    let p = compile_expr("2 + 3 * 4 - 10 / 2", &m, "/p").unwrap();
    assert_close(p.eval(&[]).unwrap(), 9.0, 1e-12);

    // Left associativity for subtraction and division
    let p = compile_expr("10 - 3 - 2", &m, "/p").unwrap();
    assert_close(p.eval(&[]).unwrap(), 5.0, 1e-12);

    let p = compile_expr("24 / 6 / 2", &m, "/p").unwrap();
    assert_close(p.eval(&[]).unwrap(), 2.0, 1e-12);

    // Parentheses & unary minus/plus
    let p = compile_expr("-(2 + 3) * -(+4) + --1", &m, "/p").unwrap();
    assert_close(p.eval(&[]).unwrap(), 21.0, 1e-12);

    // Scientific notation, leading dot, trailing dot
    let p = compile_expr("1.5e-3 + 2.5E+2 + .5 + 5.", &m, "/p").unwrap();
    assert_close(p.eval(&[]).unwrap(), 255.5015, 1e-12);
}

#[test]
fn all_thirteen_builtin_functions_match_libm() {
    let m = slots(&["a", "b", "c"]);
    let vars = [2.0, 5.0, 0.25];

    let cases: &[(&str, f64)] = &[
        ("min(macros.a, macros.b)", 2.0),
        ("max(macros.a, macros.b)", 5.0),
        ("clamp(macros.b, 0.0, macros.a)", 2.0),
        ("lerp(macros.a, macros.b, macros.c)", 2.75),
        ("abs(-7.5)", 7.5),
        ("sqrt(macros.b)", sqrt(5.0)),
        ("pow(macros.a, macros.b)", pow(2.0, 5.0)),
        ("exp(macros.c)", exp(0.25)),
        ("ln(macros.b)", ln(5.0)),
        ("sin(macros.c)", sin(0.25)),
        ("cos(macros.c)", cos(0.25)),
        ("db_to_lin(-12.0)", db_to_lin(-12.0)),
        ("lin_to_db(macros.c)", lin_to_db(0.25)),
    ];

    for &(expr, expected) in cases {
        let prog = compile_expr(expr, &m, "/test").unwrap();
        let actual = prog.eval(&vars).unwrap();
        assert_close(actual, expected, 1e-12);
    }
}

#[test]
fn errors_include_exact_json_pointer_and_clear_diagnostics() {
    let m = slots(&["barrel_length_m", "distance_m"]);
    let ptr = "/nodes/muzzle_blast/params/positive_phase_ms";

    // Unknown macro with typo suggestion
    let err = compile_expr("macros.barel_length_m + 1.0", &m, ptr).unwrap_err();
    match err {
        GraphError::Expression {
            json_pointer,
            message,
        } => {
            assert_eq!(json_pointer, ptr);
            assert!(
                message.contains("macros.barrel_length_m"),
                "expected suggestion in `{message}`"
            );
        }
        other => panic!("expected Expression error, got {other:?}"),
    }

    // Bare macro name missing `macros.` prefix
    let err = compile_expr("barrel_length_m * 2.0", &m, ptr).unwrap_err();
    match err {
        GraphError::Expression {
            json_pointer,
            message,
        } => {
            assert_eq!(json_pointer, ptr);
            assert!(message.contains("macros.barrel_length_m"), "{message}");
        }
        other => panic!("expected Expression error, got {other:?}"),
    }

    // Unknown function with typo suggestion
    let err = compile_expr("clmp(1.0, 0.0, 2.0)", &m, ptr).unwrap_err();
    match err {
        GraphError::Expression {
            json_pointer,
            message,
        } => {
            assert_eq!(json_pointer, ptr);
            assert!(message.contains("clamp"), "{message}");
        }
        other => panic!("expected Expression error, got {other:?}"),
    }

    // Wrong arity
    for bad in [
        "sin()",
        "sin(1, 2)",
        "min(1)",
        "clamp(1, 2)",
        "lerp(1, 2, 3, 4)",
    ] {
        let err = compile_expr(bad, &m, ptr).unwrap_err();
        match err {
            GraphError::Expression {
                json_pointer,
                message,
            } => {
                assert_eq!(json_pointer, ptr);
                assert!(message.contains("expects"), "bad `{bad}` -> `{message}`");
            }
            other => panic!("expected Expression error for `{bad}`, got {other:?}"),
        }
    }

    // Syntax errors
    for bad in [
        "",
        "   ",
        "1 +",
        "(1 + 2",
        "1 + 2)",
        "1e+",
        "1e400",
        "1.2.3",
        "min(1, )",
        "macros.",
        "nodes.foo",
        "1 @ 2",
    ] {
        let err = compile_expr(bad, &m, ptr).unwrap_err();
        match err {
            GraphError::Expression { json_pointer, .. } => assert_eq!(json_pointer, ptr),
            other => panic!("expected Expression error for `{bad}`, got {other:?}"),
        }
    }
}

#[test]
fn stack_overflow_and_deep_nesting_return_expression_error() {
    let m = BTreeMap::new();
    let ptr = "/nodes/n/params/p";

    // 33 nested clamp(1, 2, ...) exceeds VM stack depth 64 while staying under parser depth 64.
    let mut vm_overflow = String::from("0.5");
    for _ in 0..33 {
        vm_overflow = format!("clamp(0.0, 1.0, {vm_overflow})");
    }
    let err = compile_expr(&vm_overflow, &m, ptr).unwrap_err();
    match err {
        GraphError::Expression {
            json_pointer,
            message,
        } => {
            assert_eq!(json_pointer, ptr);
            assert!(
                message.contains("overflow"),
                "expected stack overflow error, got `{message}`"
            );
        }
        other => panic!("expected Expression error, got {other:?}"),
    }

    // 80 nested parentheses exceed MAX_PARSE_DEPTH without crashing Rust stack.
    let deep = format!("{}1.0{}", "(".repeat(80), ")".repeat(80));
    let err = compile_expr(&deep, &m, ptr).unwrap_err();
    assert!(matches!(err, GraphError::Expression { json_pointer, .. } if json_pointer == ptr));
}
