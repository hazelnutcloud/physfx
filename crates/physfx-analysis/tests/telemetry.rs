//! Integration and invariant tests for `physfx-analysis`.

use std::fmt::{self, Write as _};

use physfx_analysis::{
    AnalysisError, AnalyzeOptions, TelemetryReport, analyze_buffer, measure_loop_seam_click_db,
    measure_loudness,
};
use physfx_core::math::{TAU, cos, exp, fabs, ln, sin};
use physfx_core::rng::NodeRng;
use physfx_core::signal::SampleRate;
use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};

// ---------------------------------------------------------------------------
// Strict RFC 8259 JSON serializer for testing `Serialize` without adding
// `serde_json` to `Cargo.toml`. Fails on any NaN or Infinity float!
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct JsonTestError(String);

impl fmt::Display for JsonTestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JsonTestError {}

impl ser::Error for JsonTestError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct StrictJsonSerializer {
    out: String,
}

impl StrictJsonSerializer {
    fn to_json_string<T: Serialize>(value: &T) -> Result<String, JsonTestError> {
        let mut ser = Self { out: String::new() };
        value.serialize(&mut ser)?;
        Ok(ser.out)
    }

    fn write_escaped_str(&mut self, v: &str) {
        self.out.push('"');
        for ch in v.chars() {
            match ch {
                '"' => self.out.push_str("\\\""),
                '\\' => self.out.push_str("\\\\"),
                '\n' => self.out.push_str("\\n"),
                '\r' => self.out.push_str("\\r"),
                '\t' => self.out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(self.out, "\\u{:04x}", c as u32);
                }
                c => self.out.push(c),
            }
        }
        self.out.push('"');
    }
}

struct SeqSer<'a> {
    ser: &'a mut StrictJsonSerializer,
    first: bool,
}

impl<'a> SerializeSeq for SeqSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        if !self.first {
            self.ser.out.push(',');
        }
        self.first = false;
        value.serialize(&mut *self.ser)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.ser.out.push(']');
        Ok(())
    }
}

impl<'a> SerializeTuple for SeqSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl<'a> SerializeTupleStruct for SeqSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl<'a> SerializeTupleVariant for SeqSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.ser.out.push_str("]}");
        Ok(())
    }
}

struct MapSer<'a> {
    ser: &'a mut StrictJsonSerializer,
    first: bool,
}

impl<'a> SerializeMap for MapSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        if !self.first {
            self.ser.out.push(',');
        }
        self.first = false;
        key.serialize(&mut *self.ser)
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.ser.out.push(':');
        value.serialize(&mut *self.ser)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.ser.out.push('}');
        Ok(())
    }
}

impl<'a> SerializeStruct for MapSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        if !self.first {
            self.ser.out.push(',');
        }
        self.first = false;
        self.ser.write_escaped_str(key);
        self.ser.out.push(':');
        value.serialize(&mut *self.ser)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.ser.out.push('}');
        Ok(())
    }
}

impl<'a> SerializeStructVariant for MapSer<'a> {
    type Ok = ();
    type Error = JsonTestError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeStruct::serialize_field(self, key, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.ser.out.push_str("}}");
        Ok(())
    }
}

impl<'a> Serializer for &'a mut StrictJsonSerializer {
    type Ok = ();
    type Error = JsonTestError;

    type SerializeSeq = SeqSer<'a>;
    type SerializeTuple = SeqSer<'a>;
    type SerializeTupleStruct = SeqSer<'a>;
    type SerializeTupleVariant = SeqSer<'a>;
    type SerializeMap = MapSer<'a>;
    type SerializeStruct = MapSer<'a>;
    type SerializeStructVariant = MapSer<'a>;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        self.out.push_str(if v { "true" } else { "false" });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(JsonTestError(format!("non-finite f32 in JSON: {v}")));
        }
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(JsonTestError(format!("non-finite f64 in JSON: {v}")));
        }
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        let mut buf = [0u8; 4];
        self.write_escaped_str(v.encode_utf8(&mut buf));
        Ok(())
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        self.write_escaped_str(v);
        Ok(())
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        self.out.push('[');
        for (i, b) in v.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            let _ = write!(self.out, "{b}");
        }
        self.out.push(']');
        Ok(())
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        self.out.push_str("null");
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        self.out.push_str("null");
        Ok(())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        self.out.push_str("null");
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.write_escaped_str(variant);
        Ok(())
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.out.push('{');
        self.write_escaped_str(variant);
        self.out.push(':');
        value.serialize(&mut *self)?;
        self.out.push('}');
        Ok(())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        self.out.push('[');
        Ok(SeqSer {
            ser: self,
            first: true,
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        self.out.push('{');
        self.write_escaped_str(variant);
        self.out.push_str(":[");
        Ok(SeqSer {
            ser: self,
            first: true,
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        self.out.push('{');
        Ok(MapSer {
            ser: self,
            first: true,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.out.push('{');
        Ok(MapSer {
            ser: self,
            first: true,
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        self.out.push('{');
        self.write_escaped_str(variant);
        self.out.push_str(":{");
        Ok(MapSer {
            ser: self,
            first: true,
        })
    }
}

/// Asserts that `report` serializes cleanly to finite JSON and contains every Section 7 key.
fn assert_valid_section7_json(report: &TelemetryReport) -> String {
    let json = StrictJsonSerializer::to_json_string(report)
        .expect("TelemetryReport must serialize to strict finite JSON");

    let required_keys = [
        "\"status\":\"ok\"",
        "\"output_path\":",
        "\"render_time_ms\":",
        "\"duration_s\":",
        "\"pdc_total_latency_samples\":",
        "\"sanity\":{",
        "\"has_nan_or_inf\":",
        "\"is_silent\":",
        "\"clipped_samples\":",
        "\"dc_offset\":",
        "\"loop_seam_click_db\":",
        "\"physical_arrival_delay_s\":",
        "\"loudness\":{",
        "\"momentary_max_lufs\":",
        "\"peak_rms_50ms_dbfs\":",
        "\"integrated_lufs\":",
        "\"short_term_max_lufs\":",
        "\"true_peak_dbtp\":",
        "\"crest_factor_db\":",
        "\"temporal\":{",
        "\"attack_10_to_90_ms\":",
        "\"peak_time_ms\":",
        "\"trimmed_peak_time_ms\":",
        "\"effective_decay_t60_ms\":",
        "\"pressure_derivative_skewness\":",
        "\"envelope_rms_db_100ms_bins\":[",
        "\"spectral\":{",
        "\"fundamental_hz\":",
        "\"harmonicity\":",
        "\"segments\":{",
        "\"onset_0_50ms\":{",
        "\"body_50_250ms\":{",
        "\"tail_250ms_plus\":{",
        "\"centroid_hz\":",
        "\"rolloff_85_hz\":",
        "\"flatness\":",
        "\"band_energy_ratio\":{",
        "\"sub\":",
        "\"bass\":",
        "\"mid\":",
        "\"high\":",
        "\"air\":",
        "\"reference_diff\":{\"enabled\":false}",
    ];
    for key in required_keys {
        assert!(
            json.contains(key),
            "missing expected Section 7 JSON token `{key}` in:\n{json}"
        );
    }
    json
}

fn gen_sine(freq_hz: f64, amp: f64, sr: SampleRate, num_frames: usize) -> Vec<f32> {
    let sr_f = sr.as_f64();
    (0..num_frames)
        .map(|i| (amp * sin(TAU * freq_hz * (i as f64) / sr_f)) as f32)
        .collect()
}

// ---------------------------------------------------------------------------
// 1. 1 kHz Sine Wave Tests (Spectral, Pitch, Loudness, Transient-Safe Gate)
// ---------------------------------------------------------------------------

#[test]
fn sine_1khz_short_and_long_loudness_spectral_pitch() {
    let sr = SampleRate::HZ_48000;
    let amp = 0.5;

    // 1.0 s clip (< 3.0 s): short_term_max_lufs MUST be None, momentary_max_lufs MUST be Some.
    let buf_1s = gen_sine(1000.0, amp, sr, 48_000);
    let opts = AnalyzeOptions {
        output_path: Some("sine_1khz.wav".to_string()),
        render_time_ms: 12.5,
        pdc_total_latency_samples: 64,
        trimmed_peak_time_ms: None,
        physical_arrival_delay_s: Some(0.05),
        measure_loop_seam: false,
    };
    let report = analyze_buffer(&[&buf_1s], sr, &opts).expect("analysis succeeds");
    assert_valid_section7_json(&report);

    // Metadata & Sanity
    assert_eq!(report.status, "ok");
    assert_eq!(report.output_path.as_deref(), Some("sine_1khz.wav"));
    assert!((report.duration_s - 1.0).abs() < 1.0e-9);
    assert_eq!(report.pdc_total_latency_samples, 64);
    assert!(!report.sanity.has_nan_or_inf);
    assert!(!report.sanity.is_silent);
    assert_eq!(report.sanity.clipped_samples, 0);
    assert!(fabs(report.sanity.dc_offset) < 1.0e-5);
    assert!(report.sanity.loop_seam_click_db.is_none());
    assert_eq!(report.sanity.physical_arrival_delay_s, Some(0.05));

    // Loudness & Crest Factor
    assert!(report.loudness.momentary_max_lufs.is_some());
    assert!(report.loudness.integrated_lufs.is_some());
    assert!(
        report.loudness.short_term_max_lufs.is_none(),
        "short_term_max_lufs must be None when duration < 3.0s"
    );
    assert!(
        fabs(report.loudness.crest_factor_db - 3.0103) < 0.05,
        "expected ~3.01 dB crest factor, got {}",
        report.loudness.crest_factor_db
    );
    assert!(
        fabs(report.loudness.true_peak_dbtp - (-6.0206)) < 0.1,
        "expected ~-6.02 dBTP, got {}",
        report.loudness.true_peak_dbtp
    );
    assert!(
        fabs(report.loudness.peak_rms_50ms_dbfs - (-9.0309)) < 0.1,
        "expected ~-9.03 dBFS 50ms RMS, got {}",
        report.loudness.peak_rms_50ms_dbfs
    );

    // Standalone `measure_loudness` matches `analyze_buffer().loudness` exactly.
    let standalone = measure_loudness(&[&buf_1s], sr).expect("measure_loudness succeeds");
    assert_eq!(
        standalone.momentary_max_lufs,
        report.loudness.momentary_max_lufs
    );
    assert_eq!(standalone.integrated_lufs, report.loudness.integrated_lufs);
    assert_eq!(
        standalone.short_term_max_lufs,
        report.loudness.short_term_max_lufs
    );
    assert_eq!(
        standalone.true_peak_dbtp.to_bits(),
        report.loudness.true_peak_dbtp.to_bits()
    );
    assert_eq!(
        standalone.peak_rms_50ms_dbfs.to_bits(),
        report.loudness.peak_rms_50ms_dbfs.to_bits()
    );
    assert_eq!(
        standalone.crest_factor_db.to_bits(),
        report.loudness.crest_factor_db.to_bits()
    );

    // Temporal: steady sine wave should NOT claim a T60 decay, and skewness is ~0.
    assert!(
        report.temporal.effective_decay_t60_ms.is_none(),
        "steady sine must return None for effective_decay_t60_ms, got {:?}",
        report.temporal.effective_decay_t60_ms
    );
    assert!(
        fabs(report.temporal.pressure_derivative_skewness) < 0.05,
        "symmetric sine derivative skewness should be ~0, got {}",
        report.temporal.pressure_derivative_skewness
    );
    assert_eq!(report.temporal.envelope_rms_db_100ms_bins.len(), 10);
    for &bin_db in &report.temporal.envelope_rms_db_100ms_bins {
        assert!(fabs(bin_db - (-9.0309)) < 0.1);
    }

    // Spectral: accurate centroid (~1000 Hz), fundamental (~1000 Hz), high harmonicity, mid ~1.0.
    let f0 = report
        .spectral
        .fundamental_hz
        .expect("1 kHz sine should yield fundamental_hz");
    assert!(
        fabs(f0 - 1000.0) < 2.0,
        "expected fundamental ~1000 Hz, got {f0}"
    );
    assert!(
        report.spectral.harmonicity > 0.95,
        "expected high harmonicity, got {}",
        report.spectral.harmonicity
    );

    for (name, seg) in [
        ("onset", &report.spectral.segments.onset_0_50ms),
        ("body", &report.spectral.segments.body_50_250ms),
        ("tail", &report.spectral.segments.tail_250ms_plus),
    ] {
        assert!(
            fabs(seg.centroid_hz - 1000.0) < 15.0,
            "{name} centroid expected ~1000 Hz, got {}",
            seg.centroid_hz
        );
        assert!(
            fabs(seg.rolloff_85_hz - 1000.0) < 30.0,
            "{name} rolloff_85 expected ~1000 Hz, got {}",
            seg.rolloff_85_hz
        );
        assert!(
            seg.flatness < 0.05,
            "{name} pure tone flatness should be near 0, got {}",
            seg.flatness
        );
        assert!(
            seg.band_energy_ratio.mid > 0.98,
            "{name} mid energy ratio expected ~1.0, got {}",
            seg.band_energy_ratio.mid
        );
        let band_sum = seg.band_energy_ratio.sub
            + seg.band_energy_ratio.bass
            + seg.band_energy_ratio.mid
            + seg.band_energy_ratio.high
            + seg.band_energy_ratio.air;
        assert!(
            fabs(band_sum - 1.0) < 1.0e-9,
            "{name} band ratios must sum to 1.0, got {band_sum}"
        );
    }

    // 2.9 s clip (< 3.0 s): short_term_max_lufs STILL None.
    let buf_2p9s = gen_sine(1000.0, amp, sr, 139_200);
    let rep_2p9s = analyze_buffer(&[&buf_2p9s], sr, &AnalyzeOptions::default()).unwrap();
    assert!(rep_2p9s.loudness.short_term_max_lufs.is_none());
    assert!(rep_2p9s.loudness.momentary_max_lufs.is_some());

    // 3.5 s clip (>= 3.0 s): short_term_max_lufs MUST be Some and close to momentary/integrated.
    let buf_3p5s = gen_sine(1000.0, amp, sr, 168_000);
    let rep_3p5s = analyze_buffer(&[&buf_3p5s], sr, &AnalyzeOptions::default()).unwrap();
    let st = rep_3p5s
        .loudness
        .short_term_max_lufs
        .expect("short_term_max_lufs must be Some for >= 3.5s clip");
    let mom = rep_3p5s
        .loudness
        .momentary_max_lufs
        .expect("momentary_max_lufs must be Some for 3.5s clip");
    assert!(
        fabs(st - mom) < 0.5,
        "steady sine short-term ({st}) and momentary ({mom}) should agree"
    );

    // 350 ms clip (< 400 ms): momentary_max_lufs MUST be None.
    let buf_350ms = gen_sine(1000.0, amp, sr, 16_800);
    let rep_350ms = analyze_buffer(&[&buf_350ms], sr, &AnalyzeOptions::default()).unwrap();
    assert!(rep_350ms.loudness.momentary_max_lufs.is_none());
    assert!(rep_350ms.loudness.short_term_max_lufs.is_none());
}

#[test]
fn spectral_bands_complex_harmonic_pitch_and_white_noise() {
    let sr = SampleRate::HZ_48000;
    let n = 24_000; // 0.5 s

    // Sub (45 Hz), Bass (120 Hz), High (4000 Hz), Air (12000 Hz)
    for (freq, expected_band) in [
        (45.0, "sub"),
        (120.0, "bass"),
        (4000.0, "high"),
        (12000.0, "air"),
    ] {
        let buf = gen_sine(freq, 0.5, sr, n);
        let rep = analyze_buffer(&[&buf], sr, &AnalyzeOptions::default()).unwrap();
        let b = &rep.spectral.segments.body_50_250ms.band_energy_ratio;
        let dominant = match expected_band {
            "sub" => b.sub,
            "bass" => b.bass,
            "high" => b.high,
            "air" => b.air,
            _ => unreachable!(),
        };
        assert!(
            dominant > 0.95,
            "freq {freq} Hz expected dominant band `{expected_band}` > 0.95, got {b:?}"
        );
    }

    // Complex harmonic waveform (220 Hz fundamental + 440 Hz + 660 Hz + 880 Hz):
    // YIN/MPM must pick 220 Hz fundamental (not 440 Hz harmonic or 110 Hz subharmonic).
    let complex: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr.as_f64();
            let v = 0.45 * sin(TAU * 220.0 * t)
                + 0.30 * sin(TAU * 440.0 * t + 0.4)
                + 0.15 * sin(TAU * 660.0 * t + 1.1)
                + 0.10 * sin(TAU * 880.0 * t + 2.0);
            v as f32
        })
        .collect();
    let rep_complex = analyze_buffer(&[&complex], sr, &AnalyzeOptions::default()).unwrap();
    let f0 = rep_complex
        .spectral
        .fundamental_hz
        .expect("harmonic wave must detect fundamental");
    assert!(
        fabs(f0 - 220.0) < 2.0,
        "expected fundamental ~220 Hz, got {f0}"
    );
    assert!(rep_complex.spectral.harmonicity > 0.90);

    // Non-integer period test: 440 Hz at 44.1 kHz (period = 100.227 samples).
    let sr_441 = SampleRate::HZ_44100;
    let sine_440 = gen_sine(440.0, 0.5, sr_441, 22_050);
    let rep_440 = analyze_buffer(&[&sine_440], sr_441, &AnalyzeOptions::default()).unwrap();
    let f0_440 = rep_440.spectral.fundamental_hz.unwrap();
    assert!(
        fabs(f0_440 - 440.0) < 1.0,
        "expected ~440 Hz at 44.1 kHz, got {f0_440}"
    );

    // Broadband deterministic white noise: high flatness, low harmonicity, fundamental_hz == None.
    let mut rng = NodeRng::for_node(12345, "noise_test", 0);
    let noise: Vec<f32> = (0..48_000)
        .map(|_| (rng.next_bipolar_f64() * 0.4) as f32)
        .collect();
    let rep_noise = analyze_buffer(&[&noise], sr, &AnalyzeOptions::default()).unwrap();
    assert!(
        rep_noise.spectral.fundamental_hz.is_none(),
        "white noise must have fundamental_hz == None, got {:?}",
        rep_noise.spectral.fundamental_hz
    );
    assert!(
        rep_noise.spectral.harmonicity < 0.35,
        "white noise harmonicity should be low, got {}",
        rep_noise.spectral.harmonicity
    );
    assert!(
        rep_noise.spectral.segments.body_50_250ms.flatness > 0.65,
        "white noise spectral flatness should be high, got {}",
        rep_noise.spectral.segments.body_50_250ms.flatness
    );
}

// ---------------------------------------------------------------------------
// 2. Exponentially Decaying Burst (T60 & Attack 10-90%)
// ---------------------------------------------------------------------------

#[test]
fn exponentially_decaying_burst_t60_and_attack() {
    let sr = SampleRate::HZ_48000;
    let sr_f = sr.as_f64();
    let n = 48_000 * 2; // 2.0 s

    // 10 ms linear attack ramp (so 10%-to-90% = 8.0 ms), followed by exponential decay with exact
    // T60 = 500 ms (amplitude decays by 60 dB = 1e-3 in 0.5 s).
    let attack_s = 0.010;
    let target_t60_s = 0.500;
    let tau = target_t60_s / ln(1000.0);

    let unipolar_burst: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr_f;
            let env = if t <= attack_s {
                t / attack_s
            } else {
                exp(-(t - attack_s) / tau)
            };
            (0.8 * env) as f32
        })
        .collect();

    let opts = AnalyzeOptions {
        trimmed_peak_time_ms: Some(4.25),
        ..Default::default()
    };
    let rep = analyze_buffer(&[&unipolar_burst], sr, &opts).unwrap();
    assert_valid_section7_json(&rep);

    assert!(
        fabs(rep.temporal.peak_time_ms - 10.0) < 0.1,
        "expected peak_time_ms ~10.0 ms, got {}",
        rep.temporal.peak_time_ms
    );
    assert_eq!(rep.temporal.trimmed_peak_time_ms, 4.25);
    assert!(
        fabs(rep.temporal.attack_10_to_90_ms - 8.0) < 0.1,
        "expected attack_10_to_90_ms ~8.0 ms, got {}",
        rep.temporal.attack_10_to_90_ms
    );

    let t60 = rep
        .temporal
        .effective_decay_t60_ms
        .expect("exponential burst must produce effective_decay_t60_ms");
    assert!(
        fabs(t60 - 500.0) < 15.0,
        "expected T60 ~500 ms, got {t60} ms"
    );

    // Modulated burst: 800 Hz carrier with 10 ms attack and T60 = 600 ms.
    let target_t60_mod_s = 0.600;
    let tau_mod = target_t60_mod_s / ln(1000.0);
    let mod_burst: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr_f;
            let env = if t <= attack_s {
                t / attack_s
            } else {
                exp(-(t - attack_s) / tau_mod)
            };
            (0.85 * env * sin(TAU * 800.0 * t)) as f32
        })
        .collect();
    let rep_mod = analyze_buffer(&[&mod_burst], sr, &AnalyzeOptions::default()).unwrap();
    let t60_mod = rep_mod
        .temporal
        .effective_decay_t60_ms
        .expect("modulated exponential burst must produce T60");
    assert!(
        fabs(t60_mod - 600.0) < 25.0,
        "expected modulated burst T60 ~600 ms, got {t60_mod} ms"
    );
    assert!(
        fabs(rep_mod.temporal.attack_10_to_90_ms - 8.0) < 1.0,
        "expected modulated attack ~8.0 ms, got {} ms",
        rep_mod.temporal.attack_10_to_90_ms
    );
    // Without override, trimmed_peak_time_ms defaults to peak_time_ms.
    assert_eq!(
        rep_mod.temporal.trimmed_peak_time_ms,
        rep_mod.temporal.peak_time_ms
    );

    // Decaying noise burst (T60 = 800 ms, 1.5 s clip).
    let mut rng = NodeRng::for_node(999, "decay_noise", 0);
    let tau_noise = 0.800 / ln(1000.0);
    let noise_burst: Vec<f32> = (0..72_000)
        .map(|i| {
            let t = (i as f64) / sr_f;
            let env = exp(-t / tau_noise);
            (0.8 * env * rng.next_bipolar_f64()) as f32
        })
        .collect();
    let rep_noise = analyze_buffer(&[&noise_burst], sr, &AnalyzeOptions::default()).unwrap();
    let t60_noise = rep_noise
        .temporal
        .effective_decay_t60_ms
        .expect("decaying noise burst must estimate T60");
    assert!(
        fabs(t60_noise - 800.0) < 100.0,
        "expected decaying noise T60 ~800 ms, got {t60_noise} ms"
    );

    // Slower decay (T60 = 1800 ms in 1.0 s clip -> ~33 dB drop, exercising T20 fallback).
    let tau_slow = 1.800 / ln(1000.0);
    let slow_burst: Vec<f32> = (0..48_000)
        .map(|i| {
            let t = (i as f64) / sr_f;
            (0.8 * exp(-t / tau_slow) * sin(TAU * 500.0 * t)) as f32
        })
        .collect();
    let rep_slow = analyze_buffer(&[&slow_burst], sr, &AnalyzeOptions::default()).unwrap();
    let t60_slow = rep_slow
        .temporal
        .effective_decay_t60_ms
        .expect("33 dB decay should succeed via T20 fallback");
    assert!(
        (1300.0..=2100.0).contains(&t60_slow),
        "expected T20 estimate near 1800 ms (modulo finite truncation), got {t60_slow} ms"
    );
}

// ---------------------------------------------------------------------------
// 3. Positively Skewed Shock Pulse & Phase-Segmented Spectral Evolution
// ---------------------------------------------------------------------------

#[test]
fn positively_skewed_shock_pulse_and_spectral_evolution() {
    let sr = SampleRate::HZ_48000;
    let sr_f = sr.as_f64();
    let n = 24_000; // 0.5 s

    // Friedlander-like shock front: steep 100 us positive compression jump followed by slow
    // rarefaction decay, repeated as shocklets + low-frequency rumble tail.
    let shock_onset_s = 0.005;
    let rise_s = 0.00010;
    let t_plus_s = 0.003;
    let alpha = 1.8;

    let pulse: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr_f;
            let dt = t - shock_onset_s;
            let v = if dt < 0.0 {
                0.0
            } else if dt < rise_s {
                0.9 * (dt / rise_s)
            } else {
                let u = (dt - rise_s) / t_plus_s;
                0.9 * (1.0 - u) * exp(-alpha * u)
            };
            v as f32
        })
        .collect();

    let rep = analyze_buffer(&[&pulse], sr, &AnalyzeOptions::default()).unwrap();
    assert_valid_section7_json(&rep);
    assert!(
        rep.temporal.pressure_derivative_skewness > 0.5,
        "positive shock front must yield pressure_derivative_skewness > 0.5, got {}",
        rep.temporal.pressure_derivative_skewness
    );

    // Inverted shock pulse must yield strongly negative skewness.
    let inverted: Vec<f32> = pulse.iter().map(|&x| -x).collect();
    let rep_inv = analyze_buffer(&[&inverted], sr, &AnalyzeOptions::default()).unwrap();
    assert!(
        rep_inv.temporal.pressure_derivative_skewness < -0.5,
        "inverted shock must yield negative skewness, got {}",
        rep_inv.temporal.pressure_derivative_skewness
    );

    // Phase-segmented spectral shift: bright high-freq onset (0..50ms), mid body (50..250ms),
    // deep bass tail (250ms+).
    let evolving: Vec<f32> = (0..48_000)
        .map(|i| {
            let t = (i as f64) / sr_f;
            let v = if t < 0.050 {
                0.5 * sin(TAU * 5000.0 * t)
            } else if t < 0.250 {
                0.5 * sin(TAU * 800.0 * t)
            } else {
                0.5 * sin(TAU * 120.0 * t)
            };
            v as f32
        })
        .collect();
    let rep_ev = analyze_buffer(&[&evolving], sr, &AnalyzeOptions::default()).unwrap();
    let segs = &rep_ev.spectral.segments;
    assert!(
        segs.onset_0_50ms.centroid_hz > 4000.0,
        "onset centroid expected ~5000 Hz, got {}",
        segs.onset_0_50ms.centroid_hz
    );
    assert!(
        (600.0..=1000.0).contains(&segs.body_50_250ms.centroid_hz),
        "body centroid expected ~800 Hz, got {}",
        segs.body_50_250ms.centroid_hz
    );
    assert!(
        segs.tail_250ms_plus.centroid_hz < 200.0,
        "tail centroid expected ~120 Hz, got {}",
        segs.tail_250ms_plus.centroid_hz
    );
}

// ---------------------------------------------------------------------------
// 4. Loop Seam Click Detection (Clean Periodic Wrap vs Step Click)
// ---------------------------------------------------------------------------

#[test]
fn loop_seam_click_clean_vs_discontinuity() {
    let sr = SampleRate::HZ_48000;
    let n = 4800; // 100 ms -> exact integer cycles for 100 Hz, 200 Hz, 600 Hz!

    // Clean periodic loop (sine + harmonics, exact integer number of cycles).
    let clean_sine: Vec<f32> = (0..n)
        .map(|i| {
            let phase = TAU * (i as f64) / (n as f64);
            (0.5 * sin(20.0 * phase) + 0.25 * sin(60.0 * phase)) as f32
        })
        .collect();

    let opts_loop = AnalyzeOptions {
        measure_loop_seam: true,
        ..Default::default()
    };
    let rep_clean = analyze_buffer(&[&clean_sine], sr, &opts_loop).unwrap();
    let clean_db = rep_clean
        .sanity
        .loop_seam_click_db
        .expect("loop_seam_click_db must be Some when measure_loop_seam=true and len>=96");
    assert!(
        clean_db <= 3.0,
        "seamless periodic loop must have loop_seam_click_db <= 3.0, got {clean_db}"
    );

    // Worst-case phase clean cosine loops (peaks right on the wrap boundary).
    let clean_cos_200hz: Vec<f32> = (0..n)
        .map(|i| (0.5 * cos(TAU * 20.0 * (i as f64) / (n as f64))) as f32)
        .collect();
    let cos_200_db = measure_loop_seam_click_db(&[&clean_cos_200hz], n).unwrap();
    assert!(
        cos_200_db <= 3.0,
        "seamless 200 Hz cosine loop must have loop_seam_click_db <= 3.0, got {cos_200_db}"
    );

    let n_1s = 48_000;
    let clean_cos_100hz: Vec<f32> = (0..n_1s)
        .map(|i| (0.5 * cos(TAU * 100.0 * (i as f64) / (n_1s as f64))) as f32)
        .collect();
    let cos_100_db = measure_loop_seam_click_db(&[&clean_cos_100hz], n_1s).unwrap();
    // A pure 100 Hz cosine peaking directly on sample 0 has a theoretical peak-to-median
    // sinusoid crest ratio of ~3.001 dB over 32 samples (20*log10(sqrt(2)) = 3.0103 dB limit).
    assert!(
        cos_100_db <= 3.05,
        "seamless 100 Hz 1s cosine loop should stay at sinusoid crest limit (~3.0 dB), got {cos_100_db}"
    );

    // Exact boundary lengths for MIN_LOOP_SEAM_FRAMES (96): 95 -> None, 96 -> Some.
    let buf_95 = gen_sine(1000.0, 0.5, sr, 95);
    assert!(measure_loop_seam_click_db(&[&buf_95], 95).is_none());
    let buf_96 = gen_sine(1000.0, 0.5, sr, 96); // exact 2 cycles of 1 kHz at 48 kHz!
    let db_96 = measure_loop_seam_click_db(&[&buf_96], 96).expect("len=96 must return Some");
    assert!(
        db_96 <= 3.0,
        "exact 2-cycle 96-sample loop must have click <= 3.0 dB, got {db_96}"
    );

    // Discontinuity step click: truncate sine at non-integer cycle (quarter-cycle jump).
    let bad_len = 4812; // 100.25 cycles of 1 kHz at 48 kHz -> step jump of 0.5 at wrap!
    let clicky_loop = gen_sine(1000.0, 0.5, sr, bad_len);
    let rep_click = analyze_buffer(&[&clicky_loop], sr, &opts_loop).unwrap();
    let click_db = rep_click.sanity.loop_seam_click_db.unwrap();
    assert!(
        click_db > 10.0,
        "discontinuous loop wrap must have loop_seam_click_db > 10.0, got {click_db}"
    );

    // Anti-phase stereo click (L jumps +0.5, R jumps -0.5) must NOT cancel out.
    let clicky_inv: Vec<f32> = clicky_loop.iter().map(|&x| -x).collect();
    let stereo_click_db = measure_loop_seam_click_db(&[&clicky_loop, &clicky_inv], bad_len)
        .expect("stereo loop seam metric");
    assert!(
        stereo_click_db > 10.0,
        "anti-phase stereo click must be detected (> 10 dB), got {stereo_click_db}"
    );

    // Too short (< 96 frames) returns None even when measure_loop_seam=true.
    let short_buf = gen_sine(1000.0, 0.5, sr, 64);
    let rep_short = analyze_buffer(&[&short_buf], sr, &opts_loop).unwrap();
    assert!(rep_short.sanity.loop_seam_click_db.is_none());
}

// ---------------------------------------------------------------------------
// 5. Edge Cases: Silent, NaN/Inf, Clipped, DC-Only, 1-Sample, 20ms, Stereo
// ---------------------------------------------------------------------------

#[test]
fn edge_cases_never_panic_and_produce_valid_json() {
    let sr = SampleRate::HZ_48000;
    let opts = AnalyzeOptions {
        measure_loop_seam: true,
        ..Default::default()
    };

    // 5a. Silent buffer (1.0 s of zeros)
    let silent = vec![0.0f32; 48_000];
    let rep_silent = analyze_buffer(&[&silent], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_silent);
    assert!(rep_silent.sanity.is_silent);
    assert!(!rep_silent.sanity.has_nan_or_inf);
    assert_eq!(rep_silent.sanity.clipped_samples, 0);
    assert_eq!(rep_silent.sanity.dc_offset, 0.0);
    assert_eq!(rep_silent.sanity.loop_seam_click_db, Some(0.0));
    assert!(rep_silent.loudness.momentary_max_lufs.is_none());
    assert!(rep_silent.loudness.short_term_max_lufs.is_none());
    assert!(rep_silent.loudness.integrated_lufs.is_none());
    assert_eq!(rep_silent.loudness.crest_factor_db, 0.0);
    assert!(rep_silent.temporal.effective_decay_t60_ms.is_none());
    assert!(rep_silent.spectral.fundamental_hz.is_none());
    assert_eq!(rep_silent.spectral.harmonicity, 0.0);

    // 5b. NaN and +/-Inf containing buffer (must NOT panic, must emit valid finite JSON!)
    let mut nan_buf = gen_sine(1000.0, 0.5, sr, 24_000);
    nan_buf[100] = f32::NAN;
    nan_buf[200] = f32::INFINITY;
    nan_buf[300] = f32::NEG_INFINITY;
    let rep_nan = analyze_buffer(&[&nan_buf], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_nan);
    assert!(rep_nan.sanity.has_nan_or_inf);
    assert!(!rep_nan.sanity.is_silent);

    // Buffer of ALL NaNs
    let all_nan = vec![f32::NAN; 256];
    let rep_all_nan = analyze_buffer(&[&all_nan], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_all_nan);
    assert!(rep_all_nan.sanity.has_nan_or_inf);

    // 5c. Clipped buffer vs -1.0 dBTP normalized audio
    let mut clipped = gen_sine(1000.0, 0.5, sr, 4_800);
    clipped[10] = 1.0;
    clipped[20] = -1.0;
    clipped[30] = 1.25;
    clipped[40] = -1.5;
    let rep_clipped = analyze_buffer(&[&clipped], sr, &AnalyzeOptions::default()).unwrap();
    assert_valid_section7_json(&rep_clipped);
    assert_eq!(rep_clipped.sanity.clipped_samples, 4);

    // -1.0 dBTP sine wave (amp = 10^(-1/20) ~= 0.89125) must have 0 clipped samples!
    let norm_m1 = gen_sine(1000.0, 0.89125, sr, 48_000);
    let rep_norm = analyze_buffer(&[&norm_m1], sr, &AnalyzeOptions::default()).unwrap();
    assert_eq!(rep_norm.sanity.clipped_samples, 0);
    assert!(fabs(rep_norm.loudness.true_peak_dbtp - (-1.0)) < 0.05);

    // 5d. DC-only buffer
    let dc_buf = vec![0.4f32; 24_000];
    let rep_dc = analyze_buffer(&[&dc_buf], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_dc);
    assert!(!rep_dc.sanity.is_silent);
    assert!(fabs(rep_dc.sanity.dc_offset - 0.4) < 1.0e-5);
    assert!(fabs(rep_dc.loudness.crest_factor_db) < 1.0e-5);
    assert_eq!(rep_dc.temporal.pressure_derivative_skewness, 0.0);
    assert!(rep_dc.temporal.effective_decay_t60_ms.is_none());
    assert!(rep_dc.spectral.fundamental_hz.is_none());
    assert_eq!(rep_dc.spectral.harmonicity, 0.0);

    // 5e. 1-sample buffers (non-zero and zero)
    let one_nonzero = [0.5f32];
    let rep_1 = analyze_buffer(&[&one_nonzero], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_1);
    assert!(!rep_1.sanity.is_silent);
    assert!(rep_1.sanity.loop_seam_click_db.is_none());
    assert!(rep_1.loudness.momentary_max_lufs.is_none());

    let one_zero = [0.0f32];
    let rep_1z = analyze_buffer(&[&one_zero], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_1z);
    assert!(rep_1z.sanity.is_silent);

    // 5f. 20ms ultra-short buffer (960 frames at 48 kHz)
    let short_20ms = gen_sine(1000.0, 0.5, sr, 960);
    let rep_20ms = analyze_buffer(&[&short_20ms], sr, &opts).unwrap();
    assert_valid_section7_json(&rep_20ms);
    assert!(fabs(rep_20ms.duration_s - 0.020) < 1.0e-9);
    assert!(rep_20ms.loudness.momentary_max_lufs.is_none());
    assert!(rep_20ms.loudness.short_term_max_lufs.is_none());
    assert!(rep_20ms.loudness.integrated_lufs.is_none());
    assert_eq!(rep_20ms.temporal.envelope_rms_db_100ms_bins.len(), 1);
    assert!(fabs(rep_20ms.spectral.segments.onset_0_50ms.centroid_hz - 1000.0) < 25.0);
    // Body and tail are empty for 20ms clip -> default zeros, no panic.
    assert_eq!(rep_20ms.spectral.segments.body_50_250ms.centroid_hz, 0.0);
    assert_eq!(rep_20ms.spectral.segments.tail_250ms_plus.centroid_hz, 0.0);
}

#[test]
fn stereo_itd_preservation_and_validation_errors_and_determinism() {
    let sr = SampleRate::HZ_48000;
    let n = 24_000;

    // Stereo signal with 180-degree phase shift on 1 kHz (24-sample ITD delay at 48 kHz).
    // Averaging per-channel power spectra and NSDF must NOT cancel out the 1 kHz tone!
    let left = gen_sine(1000.0, 0.5, sr, n);
    let right: Vec<f32> = left.iter().map(|&x| -x).collect();
    let rep_stereo = analyze_buffer(&[&left, &right], sr, &AnalyzeOptions::default()).unwrap();
    assert_valid_section7_json(&rep_stereo);
    assert!(
        fabs(rep_stereo.spectral.segments.body_50_250ms.centroid_hz - 1000.0) < 15.0,
        "anti-phase stereo must not comb-cancel spectrum, got {}",
        rep_stereo.spectral.segments.body_50_250ms.centroid_hz
    );
    let f0 = rep_stereo
        .spectral
        .fundamental_hz
        .expect("anti-phase stereo must preserve pitch detection");
    assert!(fabs(f0 - 1000.0) < 2.0);
    assert!(rep_stereo.spectral.harmonicity > 0.95);

    // Determinism: two calls with identical inputs yield identical JSON verbatim.
    let rep_a = analyze_buffer(&[&left, &right], sr, &AnalyzeOptions::default()).unwrap();
    let rep_b = analyze_buffer(&[&left, &right], sr, &AnalyzeOptions::default()).unwrap();
    let json_a = StrictJsonSerializer::to_json_string(&rep_a).unwrap();
    let json_b = StrictJsonSerializer::to_json_string(&rep_b).unwrap();
    assert_eq!(json_a, json_b, "telemetry output must be bit-deterministic");

    // Validation errors.
    let empty_channels: &[&[f32]] = &[];
    assert!(matches!(
        analyze_buffer(empty_channels, sr, &AnalyzeOptions::default()),
        Err(AnalysisError::EmptyBuffer)
    ));
    assert!(matches!(
        analyze_buffer(&[&[]], sr, &AnalyzeOptions::default()),
        Err(AnalysisError::EmptyBuffer)
    ));
    assert!(matches!(
        analyze_buffer(&[&[0.0; 10], &[0.0; 12]], sr, &AnalyzeOptions::default()),
        Err(AnalysisError::MismatchedChannelLengths {
            channel: 1,
            expected: 10,
            actual: 12
        })
    ));
    assert!(matches!(
        analyze_buffer(&[&[0.0; 10]], SampleRate(0), &AnalyzeOptions::default()),
        Err(AnalysisError::InvalidSampleRate(0))
    ));
    assert!(matches!(
        measure_loudness(&[&[0.0; 10]], SampleRate(0)),
        Err(AnalysisError::InvalidSampleRate(0))
    ));
    assert!(matches!(
        measure_loudness(&[&[]], sr),
        Err(AnalysisError::EmptyBuffer)
    ));
}

#[test]
fn sample_rates_tiny_buffers_and_non_finite_options() {
    // Verify 44.1 kHz and 96 kHz sample rates with 1 kHz sine wave.
    for sr in [SampleRate::HZ_44100, SampleRate::HZ_96000] {
        let frames = sr.as_u32() as usize; // 1.0 s
        let buf = gen_sine(1000.0, 0.5, sr, frames);
        let rep = analyze_buffer(&[&buf], sr, &AnalyzeOptions::default()).unwrap();
        assert_valid_section7_json(&rep);
        assert!(fabs(rep.duration_s - 1.0) < 1.0e-9);
        assert!(fabs(rep.spectral.segments.body_50_250ms.centroid_hz - 1000.0) < 15.0);
        let f0 = rep.spectral.fundamental_hz.unwrap();
        assert!(
            fabs(f0 - 1000.0) < 2.0,
            "sr={} expected f0 ~1000 Hz, got {f0}",
            sr.as_u32()
        );
        assert!(rep.loudness.momentary_max_lufs.is_some());
        assert!(rep.loudness.short_term_max_lufs.is_none());
    }

    // Verify exact duration thresholds at 48 kHz:
    // 400 ms = 19200 frames, 3.0 s = 144000 frames.
    let sr = SampleRate::HZ_48000;
    let buf_19199 = gen_sine(1000.0, 0.5, sr, 19_199);
    assert!(
        measure_loudness(&[&buf_19199], sr)
            .unwrap()
            .momentary_max_lufs
            .is_none()
    );
    let buf_19200 = gen_sine(1000.0, 0.5, sr, 19_200);
    assert!(
        measure_loudness(&[&buf_19200], sr)
            .unwrap()
            .momentary_max_lufs
            .is_some()
    );

    let buf_143999 = gen_sine(1000.0, 0.5, sr, 143_999);
    assert!(
        measure_loudness(&[&buf_143999], sr)
            .unwrap()
            .short_term_max_lufs
            .is_none()
    );
    let buf_144000 = gen_sine(1000.0, 0.5, sr, 144_000);
    assert!(
        measure_loudness(&[&buf_144000], sr)
            .unwrap()
            .short_term_max_lufs
            .is_some()
    );

    // Tiny buffer lengths (1, 2, 3, 4, 15, 16, 17, 32) never panic and emit strict finite JSON.
    for len in [1usize, 2, 3, 4, 15, 16, 17, 32] {
        let buf = gen_sine(1000.0, 0.5, sr, len);
        let opts = AnalyzeOptions {
            render_time_ms: f64::NAN,
            trimmed_peak_time_ms: Some(f64::INFINITY),
            physical_arrival_delay_s: Some(f64::NEG_INFINITY),
            measure_loop_seam: true,
            ..Default::default()
        };
        let rep = analyze_buffer(&[&buf], sr, &opts).unwrap();
        assert_valid_section7_json(&rep);
        assert_eq!(rep.render_time_ms, 0.0);
        assert!(rep.sanity.physical_arrival_delay_s.is_none());
        assert_eq!(rep.temporal.trimmed_peak_time_ms, rep.temporal.peak_time_ms);
    }

    // Delayed onset test: 200 ms leading silence followed by 50 ms high-freq burst + 200 ms low-freq body.
    let mut delayed = vec![0.0f32; 48_000];
    let sr_f = sr.as_f64();
    let offset = 9_600; // 200 ms
    for (i, sample) in delayed[offset..].iter_mut().enumerate() {
        let t = (i as f64) / sr_f;
        *sample = if t < 0.050 {
            (0.6 * sin(TAU * 4500.0 * t)) as f32
        } else if t < 0.250 {
            (0.6 * sin(TAU * 350.0 * t)) as f32
        } else {
            (0.3 * sin(TAU * 110.0 * t)) as f32
        };
    }
    let rep_del = analyze_buffer(&[&delayed], sr, &AnalyzeOptions::default()).unwrap();
    assert_valid_section7_json(&rep_del);
    assert!(
        rep_del.spectral.segments.onset_0_50ms.centroid_hz > 3500.0,
        "onset should anchor at 200ms burst, got {}",
        rep_del.spectral.segments.onset_0_50ms.centroid_hz
    );
    assert!(
        (250.0..=500.0).contains(&rep_del.spectral.segments.body_50_250ms.centroid_hz),
        "body should capture 350 Hz segment, got {}",
        rep_del.spectral.segments.body_50_250ms.centroid_hz
    );
    assert!(
        rep_del.spectral.segments.tail_250ms_plus.centroid_hz < 200.0,
        "tail should capture 110 Hz segment, got {}",
        rep_del.spectral.segments.tail_250ms_plus.centroid_hz
    );
}
