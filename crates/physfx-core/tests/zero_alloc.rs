//! Dedicated single-test binary enforcing zero heap allocations on `physfx-core` hot paths.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_core::prelude::*;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs<F: FnOnce()>(label: &str, f: F) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(count, 0, "hot path `{label}` performed {count} heap allocations");
}

#[test]
fn core_dsp_hot_paths_perform_zero_heap_allocations() {
    let sr = SampleRate::HZ_48000;
    let mut os = Oversampler::new(OversampleFactor::X4, 64);
    let mut rng = NodeRng::for_node(7, "hot_test", 0);
    let mut smoother = OnePoleSmoother::new(0.0, 5.0, sr);
    smoother.set_target(1.0);
    let mut svf = ZdfSvf::new();
    svf.set_params(SvfMode::LowPass, 1500.0, 0.707, 0.0, sr);
    let mut delay = DelayLine64::new(512);
    let prog = ExprProgram::new(vec![
        ExprOp::PushConst(0.85),
        ExprOp::PushConst(0.6),
        ExprOp::LoadVar(0),
        ExprOp::Mul,
        ExprOp::Add,
    ])
    .unwrap();
    let mut input = [0.0f32; 64];
    let mut output = [0.0f32; 64];
    let vars = [0.40f64];

    assert_zero_allocs("core hot-path DSP loop", || {
        let gain = prog.eval(&vars).unwrap();
        for s in input.iter_mut() {
            let n = rng.next_normal_f64() * 0.2 * smoother.next_sample();
            delay.push(svf.process_sample(n));
            *s = (delay.read_hermite(12.35) * gain) as f32;
        }
        os.process_block(&input, &mut output, |buf| {
            for x in buf.iter_mut() {
                *x = physfx_core::math::tanh(*x);
            }
        });
        assert!(validate_block_finite(&output).is_ok());
    });
}
