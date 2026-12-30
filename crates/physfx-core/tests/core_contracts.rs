//! Phase 0 contract verification tests for `physfx-core`:
//! - Deterministic PRNG isolation & prefix-collision resistance
//! - Exact round-trip PDC latency & unity DC gain for 1x/2x/4x/8x `Oversampler`
//! - Expression bytecode VM & acoustics math helpers

use physfx_core::prelude::*;

#[test]
fn node_rng_is_deterministic_and_isolated() {
    let mut a1 = NodeRng::for_node(42019, "muzzle_blast", 0);
    let mut a2 = NodeRng::for_node(42019, "muzzle_blast", 0);
    let mut b = NodeRng::for_node(42019, "bolt_body", 0);
    let mut v1 = NodeRng::for_node(42019, "muzzle_blast", 1);

    for _ in 0..64 {
        assert_eq!(a1.next_u64(), a2.next_u64());
    }
    assert_ne!(a1.next_u64(), b.next_u64());
    assert_ne!(a1.next_u64(), v1.next_u64());

    // Prefix collision resistance: ("ab", "c") != ("a", "bc").
    assert_ne!(
        NodeRng::derive_seed(1, "ab", "c", 0),
        NodeRng::derive_seed(1, "a", "bc", 0)
    );
}

#[test]
fn oversampler_round_trip_latency_is_exact_and_unity_dc() {
    for factor in [
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        let mut os = Oversampler::new(factor, 64);
        let mut input = [0.0f32; 64];
        input[0] = 1.0;
        let mut output = [0.0f32; 64];

        os.process_block(&input, &mut output, |_| {});

        let (peak_idx, &peak_val) = output
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        assert_eq!(
            peak_idx,
            os.latency_samples(),
            "latency mismatch for {factor:?}: peak at {peak_idx}, reported {}",
            os.latency_samples()
        );
        assert!(
            peak_val > 0.45,
            "unexpectedly small impulse peak for {factor:?}: {peak_val}"
        );

        os.reset();
        let dc_in = [1.0f32; 64];
        let mut dc_out = [0.0f32; 64];
        os.process_block(&dc_in, &mut dc_out, |_| {});
        os.process_block(&dc_in, &mut dc_out, |_| {});
        let settled = dc_out[63];
        assert!(
            (settled - 1.0).abs() < 1e-5,
            "DC gain error for {factor:?}: got {settled}"
        );
    }
}

#[test]
fn expr_vm_evaluates_deterministically() {
    let prog = ExprProgram::new(vec![
        ExprOp::PushConst(0.85),
        ExprOp::PushConst(0.6),
        ExprOp::LoadVar(0),
        ExprOp::Mul,
        ExprOp::Add,
    ])
    .unwrap();

    let val = prog.eval(&[0.40]).unwrap();
    assert!((val - 1.09).abs() < 1e-12);
}

#[test]
fn math_acoustics_helpers() {
    let c20 = speed_of_sound_mps(20.0);
    assert!((c20 - 343.2).abs() < 0.2, "c(20C) = {c20}");
    let c0 = speed_of_sound_mps(0.0);
    assert!((c0 - 331.3).abs() < 1e-9);

    let pa_94 = spl_to_pa(94.0);
    assert!((pa_94 - 1.00237).abs() < 0.01);
    assert!((pa_to_spl(pa_94) - 94.0).abs() < 1e-9);

    let (l, r) = equal_power_pan(0.0);
    assert!((l * l + r * r - 1.0).abs() < 1e-12);
}
