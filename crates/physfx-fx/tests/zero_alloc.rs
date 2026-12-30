//! Dedicated test binary verifying zero heap allocations on every `physfx-fx` hot path
//! (`DspNode::process`, `DspNode::set_param_by_id`, and `DspNode::reset`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_core::prelude::*;
use physfx_fx::mastering::{GameFeelMaster, GameFeelMasterConfig, GameFeelMasterParams};
use physfx_fx::propagation::{
    AtmosphericPropagation, AtmosphericPropagationConfig, AtmosphericPropagationParams,
};
use physfx_fx::space::{
    AcousticSpace, AcousticSpaceConfig, AcousticSpaceParams, SpaceMode, TerrainPreset,
};
use physfx_fx::spatial::{SpatialPanner, SpatialPannerConfig, SpatialPannerParams};
use physfx_fx::utility::{
    ControlMix, ControlMixConfig, ControlMixOp, ControlMixParams, Envelope, EnvelopeConfig,
    EnvelopeCurve, EnvelopeParams, Filter, FilterConfig, FilterParams, FilterType, Noise,
    NoiseColor, NoiseConfig, NoiseParams, Oscillator, OscillatorConfig, OscillatorParams,
    ShapeMode, Waveform, Waveshaper, WaveshaperConfig, WaveshaperParams,
};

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
    assert_eq!(
        count, 0,
        "hot path `{label}` performed {count} heap allocations"
    );
}

fn prep_ctx(node_id: &str) -> PrepareContext {
    PrepareContext {
        sample_rate: SampleRate::HZ_48000,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: 42019,
        variation_index: 0,
        node_id: String::from(node_id),
    }
}

#[test]
fn all_physfx_fx_nodes_zero_alloc_on_hot_path() {
    let sr = SampleRate::HZ_48000;
    let frames = DEFAULT_BLOCK_SIZE;

    // 1. GameFeelMaster (4x oversampling, 2ms lookahead, all stages active)
    let mut master = GameFeelMaster::new(
        GameFeelMasterConfig {
            oversample_factor: OversampleFactor::X4,
            lookahead_ms: 2.0,
        },
        GameFeelMasterParams {
            mic_sensitivity_spl_db: 138.0,
            mic_overload: 0.65,
            transient_attack: 0.5,
            sub_punch_db: 12.0,
            sub_start_hz: 92.0,
            sub_end_hz: 40.0,
            sub_decay_ms: 75.0,
            true_peak_dbtp: -1.0,
        },
    )
    .unwrap();
    master.prepare(&prep_ctx("master")).unwrap();

    // 2. Oscillator (4x oversampled PolyBLEP Saw with FM)
    let mut osc = Oscillator::new(
        OscillatorConfig {
            waveform: Waveform::Saw,
            oversample_factor: OversampleFactor::X4,
        },
        OscillatorParams {
            freq_hz: 440.0,
            fm_depth_hz: 150.0,
            phase_offset: 0.1,
            amplitude_pa: 2.0,
        },
    )
    .unwrap();
    osc.prepare(&prep_ctx("osc")).unwrap();

    // 3. Noise (all 4 colors)
    let mut noise_white = Noise::new(
        NoiseConfig {
            color: NoiseColor::White,
        },
        NoiseParams::default(),
    )
    .unwrap();
    let mut noise_pink = Noise::new(
        NoiseConfig {
            color: NoiseColor::Pink,
        },
        NoiseParams::default(),
    )
    .unwrap();
    let mut noise_brown = Noise::new(
        NoiseConfig {
            color: NoiseColor::Brown,
        },
        NoiseParams::default(),
    )
    .unwrap();
    let mut noise_velvet = Noise::new(
        NoiseConfig {
            color: NoiseColor::Velvet,
        },
        NoiseParams {
            density_hz: 3000.0,
            amplitude_pa: 1.5,
        },
    )
    .unwrap();
    noise_white.prepare(&prep_ctx("nw")).unwrap();
    noise_pink.prepare(&prep_ctx("np")).unwrap();
    noise_brown.prepare(&prep_ctx("nb")).unwrap();
    noise_velvet.prepare(&prep_ctx("nv")).unwrap();

    // 4. Filter (24 dB/oct LowPass)
    let mut filter = Filter::new(
        FilterConfig {
            filter_type: FilterType::LowPass,
            slope_db_oct: 24,
        },
        FilterParams {
            cutoff_hz: 1200.0,
            q: 2.5,
            gain_db: 0.0,
        },
    )
    .unwrap();
    filter.prepare(&prep_ctx("flt")).unwrap();

    // 5. Envelope (Exponential ADSR with both control_out and audio_out)
    let mut env = Envelope::new(
        EnvelopeConfig {
            curve_mode: EnvelopeCurve::Exponential,
        },
        EnvelopeParams {
            attack_ms: 2.0,
            decay_ms: 40.0,
            sustain: 0.4,
            release_ms: 60.0,
        },
    )
    .unwrap();
    env.prepare(&prep_ctx("env")).unwrap();

    // 6. Waveshaper (4x oversampled Wavefold)
    let mut shaper = Waveshaper::new(
        WaveshaperConfig {
            shape_mode: ShapeMode::Wavefold,
            oversample_factor: OversampleFactor::X4,
        },
        WaveshaperParams {
            drive_db: 18.0,
            asymmetry: 0.3,
            mix: 0.75,
        },
    )
    .unwrap();
    shaper.prepare(&prep_ctx("ws")).unwrap();

    // 7. ControlMix (3-input Lerp)
    let mut cmix = ControlMix::new(
        ControlMixConfig {
            op: ControlMixOp::Lerp,
            input_count: 3,
        },
        ControlMixParams::default(),
    )
    .unwrap();
    cmix.prepare(&prep_ctx("cmix")).unwrap();

    // 8. AtmosphericPropagation (both propagation delay modes)
    let mut prop_delayed = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: true,
            max_distance_m: 600.0,
        },
        AtmosphericPropagationParams {
            distance_m: 25.0,
            source_height_m: 1.5,
            listener_height_m: 1.6,
            ground_flow_resistivity: 200.0,
            temp_c: 20.0,
            humidity_pct: 50.0,
            pressure_kpa: 101.325,
        },
    )
    .unwrap();
    prop_delayed.prepare(&prep_ctx("prop_d")).unwrap();

    let mut prop_zero_lat = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: false,
            max_distance_m: 600.0,
        },
        AtmosphericPropagationParams::default(),
    )
    .unwrap();
    prop_zero_lat.prepare(&prep_ctx("prop_z")).unwrap();

    // 9. AcousticSpace (both IndoorShoebox and OutdoorTerrain)
    let mut space_indoor = AcousticSpace::new(
        AcousticSpaceConfig {
            space_mode: SpaceMode::IndoorShoebox,
            room_dimensions_m: [12.0, 8.0, 4.0],
            terrain_preset: TerrainPreset::OpenValley,
        },
        AcousticSpaceParams {
            wall_absorption: 0.3,
            rt60_s: 1.5,
            early_mix: 0.4,
            wet_mix: 0.8,
        },
    )
    .unwrap();
    space_indoor.prepare(&prep_ctx("space_in")).unwrap();

    let mut space_outdoor = AcousticSpace::new(
        AcousticSpaceConfig {
            space_mode: SpaceMode::OutdoorTerrain,
            room_dimensions_m: [8.0, 6.0, 3.2],
            terrain_preset: TerrainPreset::Mountain,
        },
        AcousticSpaceParams {
            wall_absorption: 0.25,
            rt60_s: 2.0,
            early_mix: 0.45,
            wet_mix: 1.0,
        },
    )
    .unwrap();
    space_outdoor.prepare(&prep_ctx("space_out")).unwrap();

    // 10. SpatialPanner (ITD enabled)
    let mut panner = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: 35.0,
            width: 1.2,
        },
    )
    .unwrap();
    panner.prepare(&prep_ctx("panner")).unwrap();

    // Pre-allocate all I/O buffers before entering the allocation guard.
    let mut stereo_in = AudioBuf::new(ChannelCount::Stereo, frames);
    let mut stereo_out = AudioBuf::new(ChannelCount::Stereo, frames);
    let mut mono_a = AudioBuf::new(ChannelCount::Mono, frames);
    let mut mono_b = AudioBuf::new(ChannelCount::Mono, frames);
    let mut mono_c = AudioBuf::new(ChannelCount::Mono, frames);
    let mut ctrl_in_0 = [0.25f64; DEFAULT_BLOCK_SIZE];
    let mut ctrl_in_1 = [0.75f64; DEFAULT_BLOCK_SIZE];
    let mut ctrl_in_2 = [0.50f64; DEFAULT_BLOCK_SIZE];
    let mut ctrl_out = [0.0f64; DEFAULT_BLOCK_SIZE];

    if let AudioSliceMut::Stereo(l, r) = stereo_in.as_slice_mut(frames) {
        for i in 0..frames {
            let v = if i < 8 { 500.0 } else { 25.0 };
            l[i] = v;
            r[i] = -v * 0.8;
        }
    }
    if let AudioSliceMut::Mono(m) = mono_a.as_slice_mut(frames) {
        for (i, s) in m.iter_mut().enumerate() {
            *s = ((i as f32) * 0.1).sin();
        }
    }

    let events_trig = [BlockEvent {
        sample_offset: 5,
        payload: EventPayload {
            velocity: 0.9,
            tag: 0,
        },
    }];
    let events_rel = [BlockEvent {
        sample_offset: 20,
        payload: EventPayload {
            velocity: 0.0,
            tag: 1,
        },
    }];

    // Pre-resolve param IDs (compile-time step in physfx-graph).
    let master_ov_id = master.param_id("mic_overload").unwrap();
    let osc_freq_id = osc.param_id("freq_hz").unwrap();
    let noise_amp_id = noise_velvet.param_id("amplitude_pa").unwrap();
    let flt_cut_id = filter.param_id("cutoff_hz").unwrap();
    let env_dec_id = env.param_id("decay_ms").unwrap();
    let ws_drive_id = shaper.param_id("drive_db").unwrap();
    let cmix_bias_id = cmix.param_id("bias").unwrap();
    let prop_dist_id = prop_delayed.param_id("distance_m").unwrap();
    let prop_temp_id = prop_delayed.param_id("temp_c").unwrap();
    let prop_hum_id = prop_delayed.param_id("humidity_pct").unwrap();
    let prop_res_id = prop_delayed.param_id("ground_flow_resistivity").unwrap();
    let space_rt60_id = space_indoor.param_id("rt60_s").unwrap();
    let space_abs_id = space_indoor.param_id("wall_absorption").unwrap();
    let space_wet_id = space_indoor.param_id("wet_mix").unwrap();
    let pan_az_id = panner.param_id("azimuth_deg").unwrap();
    let pan_width_id = panner.param_id("width").unwrap();

    assert_zero_allocs("all 10 physfx-fx nodes hot path", || {
        for block in 0..32u64 {
            let cursor = block * (frames as u64);

            // Live parameter modulation across all 10 nodes
            master
                .set_param_by_id(master_ov_id, 0.2 + 0.02 * (block as f64))
                .unwrap();
            osc.set_param_by_id(osc_freq_id, 220.0 + 10.0 * (block as f64))
                .unwrap();
            noise_velvet
                .set_param_by_id(noise_amp_id, 1.0 + 0.05 * (block as f64))
                .unwrap();
            filter
                .set_param_by_id(flt_cut_id, 800.0 + 50.0 * (block as f64))
                .unwrap();
            env.set_param_by_id(env_dec_id, 40.0 + (block as f64))
                .unwrap();
            shaper
                .set_param_by_id(ws_drive_id, 12.0 + 0.5 * (block as f64))
                .unwrap();
            cmix.set_param_by_id(cmix_bias_id, 0.01 * (block as f64))
                .unwrap();
            prop_delayed
                .set_param_by_id(prop_dist_id, 25.0 + 2.5 * (block as f64))
                .unwrap();
            prop_delayed
                .set_param_by_id(prop_temp_id, 15.0 + 0.5 * (block as f64))
                .unwrap();
            prop_delayed
                .set_param_by_id(prop_hum_id, 40.0 + 1.0 * (block as f64))
                .unwrap();
            prop_delayed
                .set_param_by_id(prop_res_id, 150.0 + 20.0 * (block as f64))
                .unwrap();
            prop_zero_lat
                .set_param_by_id(prop_dist_id, 10.0 + 1.5 * (block as f64))
                .unwrap();
            space_indoor
                .set_param_by_id(space_rt60_id, 1.0 + 0.05 * (block as f64))
                .unwrap();
            space_indoor
                .set_param_by_id(space_abs_id, 0.2 + 0.01 * (block as f64))
                .unwrap();
            space_outdoor
                .set_param_by_id(space_rt60_id, 1.5 + 0.08 * (block as f64))
                .unwrap();
            space_outdoor
                .set_param_by_id(space_wet_id, 0.5 + 0.01 * (block as f64))
                .unwrap();
            panner
                .set_param_by_id(pan_az_id, -90.0 + 5.0 * (block as f64))
                .unwrap();
            panner
                .set_param_by_id(pan_width_id, 0.5 + 0.04 * (block as f64))
                .unwrap();

            // GameFeelMaster
            {
                let in_slices = [stereo_in.as_slice(frames)];
                let mut out_slices = [stereo_out.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                master.process(&mut ctx).unwrap();
            }

            // Oscillator
            {
                let in_slices = [mono_a.as_slice(frames)];
                let mut out_slices = [mono_b.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                osc.process(&mut ctx).unwrap();
            }

            // Noise (all 4 colors)
            for n in [
                &mut noise_white,
                &mut noise_pink,
                &mut noise_brown,
                &mut noise_velvet,
            ] {
                let mut out_slices = [mono_c.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &[],
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                n.process(&mut ctx).unwrap();
            }

            // Filter
            {
                let in_slices = [mono_b.as_slice(frames)];
                let mut out_slices = [mono_c.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                filter.process(&mut ctx).unwrap();
            }

            // Envelope (with trigger on even blocks, release on odd blocks)
            {
                let evs: &[BlockEvent] = if block % 2 == 0 {
                    &events_trig
                } else {
                    &events_rel
                };
                let in_slices = [mono_b.as_slice(frames)];
                let mut out_slices = [mono_c.as_slice_mut(frames)];
                let mut ctrl_outs: [&mut [f64]; 1] = [&mut ctrl_out[..frames]];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut ctrl_outs,
                    events: evs,
                };
                env.process(&mut ctx).unwrap();
            }

            // Waveshaper
            {
                let in_slices = [mono_b.as_slice(frames)];
                let mut out_slices = [mono_c.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                shaper.process(&mut ctx).unwrap();
            }

            // ControlMix
            {
                ctrl_in_0[0] = (block as f64) * 0.01;
                ctrl_in_1[0] = 1.0 - ctrl_in_0[0];
                ctrl_in_2[0] = 0.5;
                let ctrl_ins: [&[f64]; 3] = [
                    &ctrl_in_0[..frames],
                    &ctrl_in_1[..frames],
                    &ctrl_in_2[..frames],
                ];
                let mut ctrl_outs: [&mut [f64]; 1] = [&mut ctrl_out[..frames]];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &[],
                    audio_out: &mut [],
                    control_in: &ctrl_ins,
                    control_out: &mut ctrl_outs,
                    events: &[],
                };
                cmix.process(&mut ctx).unwrap();
            }

            // AtmosphericPropagation (delayed & zero-latency modes)
            for p in [&mut prop_delayed, &mut prop_zero_lat] {
                let in_slices = [mono_a.as_slice(frames)];
                let mut out_slices = [mono_c.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                p.process(&mut ctx).unwrap();
            }

            // AcousticSpace (IndoorShoebox & OutdoorTerrain)
            for sp in [&mut space_indoor, &mut space_outdoor] {
                let in_slices = [stereo_in.as_slice(frames)];
                let mut out_slices = [stereo_out.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                sp.process(&mut ctx).unwrap();
            }

            // SpatialPanner
            {
                let in_slices = [mono_a.as_slice(frames)];
                let mut out_slices = [stereo_out.as_slice_mut(frames)];
                let mut ctx = ProcessContext {
                    sample_rate: sr,
                    block_frames: frames,
                    sample_cursor: cursor,
                    audio_in: &in_slices,
                    audio_out: &mut out_slices,
                    control_in: &[],
                    control_out: &mut [],
                    events: &[],
                };
                panner.process(&mut ctx).unwrap();
            }
        }

        // Verify reset() also allocates zero heap memory.
        master.reset();
        osc.reset();
        noise_white.reset();
        noise_pink.reset();
        noise_brown.reset();
        noise_velvet.reset();
        filter.reset();
        env.reset();
        shaper.reset();
        cmix.reset();
        prop_delayed.reset();
        prop_zero_lat.reset();
        space_indoor.reset();
        space_outdoor.reset();
        panner.reset();
    });
}
