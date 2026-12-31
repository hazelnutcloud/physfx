//! Real C99 + C++11 header compilation and linked binary execution test:
//! 1. Verifies `include/physfx.h` compiles with zero warnings under strict C99 (`-std=c99 -Wall -Wextra -Werror`)
//!    and strict C++11 (`c++ -std=c++11 -Wall -Wextra -Werror -x c++ -fsyntax-only` when `c++` is available).
//! 2. Links `tests/c_harness.c` against `libphysfx_ffi.a`, executes the native C binary, and asserts
//!    **bit-identical IEEE-754 PCM output** against direct Rust `physfx_graph::CompiledGraph`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_core::signal::AudioSlice;
use physfx_graph::{CompileOptions, CompiledGraph, default_registry, parse_patch_json};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fnv1a_f32_bits(samples: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &s in samples {
        for b in s.to_bits().to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn workspace_root() -> PathBuf {
    crate_root()
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn find_staticlib() -> Option<PathBuf> {
    let root = workspace_root();
    let mut candidates = vec![
        root.join("target/debug/libphysfx_ffi.a"),
        root.join("target/release/libphysfx_ffi.a"),
    ];
    if let Ok(target_dir) = std::env::var("CARGO_TARGET_DIR") {
        let td = PathBuf::from(target_dir);
        candidates.push(td.join("debug/libphysfx_ffi.a"));
        candidates.push(td.join("release/libphysfx_ffi.a"));
    }
    for c in &candidates {
        if c.is_file() {
            return Some(c.clone());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        while let Some(dir) = cur {
            let candidate = dir.join("libphysfx_ffi.a");
            if candidate.is_file() {
                return Some(candidate);
            }
            cur = dir.parent();
        }
    }
    None
}

#[test]
fn c99_harness_links_physfx_h_and_matches_rust_bit_for_bit() {
    let include_dir = crate_root().join("include");
    let header_path = include_dir.join("physfx.h");
    let harness_c = crate_root().join("tests/c_harness.c");
    let patch_path = workspace_root().join("presets/assault_rifle_556_downrange.physfx.json");
    let Some(staticlib) = find_staticlib() else {
        panic!("could not locate libphysfx_ffi.a; run `cargo build -p physfx-ffi` first");
    };

    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let out_bin = std::env::temp_dir().join(format!(
        "physfx_c_harness_{}_{}",
        std::process::id(),
        id
    ));

    // 1. Strict C99 compile + link against `libphysfx_ffi.a`.
    let cc_out = Command::new("cc")
        .args([
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            &include_dir.to_string_lossy(),
            &harness_c.to_string_lossy(),
            &staticlib.to_string_lossy(),
            "-lpthread",
            "-ldl",
            "-lm",
            "-o",
            &out_bin.to_string_lossy(),
        ])
        .output()
        .expect("invoke system C compiler `cc`");
    assert!(
        cc_out.status.success(),
        "C99 compile/link failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cc_out.stdout),
        String::from_utf8_lossy(&cc_out.stderr)
    );

    // 2. Verify C++11 header compatibility (`extern "C"` guards, zero warnings) if `c++` exists.
    if let Ok(cpp_out) = Command::new("c++")
        .args([
            "-std=c++11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "c++",
            "-fsyntax-only",
            &header_path.to_string_lossy(),
        ])
        .output()
    {
        assert!(
            cpp_out.status.success(),
            "C++11 header syntax check failed:\n{}",
            String::from_utf8_lossy(&cpp_out.stderr)
        );
    }

    // 3. Execute the compiled C99 binary on canonical rifle preset.
    let run_out = Command::new(&out_bin)
        .arg(&patch_path)
        .output()
        .expect("run compiled c_harness");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        run_out.status.success(),
        "c_harness failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // 4. Compute exact reference hash in Rust `CompiledGraph` and assert bit-identity!
    let patch_text = std::fs::read_to_string(&patch_path).expect("read preset");
    let patch = parse_patch_json(&patch_text).expect("parse preset");
    let mut ref_graph =
        CompiledGraph::compile_with_options(&patch, &default_registry(), &CompileOptions::default())
            .expect("compile preset");

    let mut ref_pcm = vec![0.0f32; 1024 * 2];
    for b in 0..16 {
        ref_graph.process_block(64).unwrap();
        let AudioSlice::Stereo(l, r) = ref_graph.main_output() else {
            panic!("expected stereo");
        };
        for i in 0..64 {
            ref_pcm[(b * 64 + i) * 2] = l[i];
            ref_pcm[(b * 64 + i) * 2 + 1] = r[i];
        }
    }
    let expected_hash = fnv1a_f32_bits(&ref_pcm);
    let expected_line = format!(
        "HASH={expected_hash:016x} PDC={} SR=48000",
        ref_graph.total_pdc_latency_samples()
    );
    let actual_line = String::from_utf8_lossy(&run_out.stdout).trim().to_string();
    assert_eq!(
        actual_line, expected_line,
        "C99 binary output diverged from Rust CompiledGraph"
    );
}
