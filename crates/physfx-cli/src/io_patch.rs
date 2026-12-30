//! Patch loading (`.json`, `.toml`, or stdin `-` with auto-detection) and CLI argument parsing
//! helpers (`--set key=val`, `--stems`, `--sweep macro=v1,v2,...`).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use physfx_engine::{EngineError, SweepAxis};
use physfx_graph::Patch;
use physfx_io::IoError;

/// CLI-level error separating argument validation (Exit Code 2) from engine/graph/I/O errors.
#[derive(Debug)]
pub enum CliError {
    InvalidArgs(String),
    Engine(EngineError),
}

impl From<EngineError> for CliError {
    fn from(err: EngineError) -> Self {
        Self::Engine(err)
    }
}

/// Parsed patch alongside its exact raw source bytes for deterministic `patch_sha256` hashing.
#[derive(Debug)]
pub struct LoadedPatch {
    pub patch: Patch,
    pub raw_bytes: Vec<u8>,
}

/// Loads and parses a patch from a `.json` file, `.toml` file, or stdin (`-`, auto-detecting
/// JSON vs TOML).
pub fn load_patch(path: &Path) -> Result<LoadedPatch, CliError> {
    let is_stdin = path == Path::new("-");
    let raw_bytes = if is_stdin {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| CliError::Engine(EngineError::Io(IoError::Io(e))))?;
        buf
    } else {
        std::fs::read(path).map_err(|e| CliError::Engine(EngineError::Io(IoError::Io(e))))?
    };

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| {
        CliError::Engine(EngineError::Io(IoError::InvalidInput(format!(
            "patch source is not valid UTF-8: {e}"
        ))))
    })?;

    let patch = if is_stdin {
        parse_auto_detect(text)?
    } else {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("toml") => physfx_graph::parse_patch_toml(text)
                .map_err(|e| CliError::Engine(EngineError::Graph(e)))?,
            Some("json") => physfx_graph::parse_patch_json(text)
                .map_err(|e| CliError::Engine(EngineError::Graph(e)))?,
            _ => parse_auto_detect(text)?,
        }
    };

    Ok(LoadedPatch { patch, raw_bytes })
}

fn parse_auto_detect(text: &str) -> Result<Patch, CliError> {
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.starts_with('{') {
        physfx_graph::parse_patch_json(text).map_err(|e| CliError::Engine(EngineError::Graph(e)))
    } else {
        physfx_graph::parse_patch_toml(text).map_err(|e| CliError::Engine(EngineError::Graph(e)))
    }
}

/// Parses repeated `--set key=val` overrides, rejecting malformed syntax or non-finite values
/// with Exit Code 2.
pub fn parse_macro_overrides(entries: &[String]) -> Result<BTreeMap<String, f64>, CliError> {
    let mut overrides = BTreeMap::new();
    for entry in entries {
        let Some((raw_key, raw_val)) = entry.split_once('=') else {
            return Err(CliError::InvalidArgs(format!(
                "invalid --set argument `{entry}`: expected `key=value`"
            )));
        };
        let key = raw_key.trim();
        if key.is_empty() || key.chars().any(char::is_whitespace) {
            return Err(CliError::InvalidArgs(format!(
                "invalid --set macro name `{raw_key}` in `{entry}`: expected non-empty identifier without whitespace"
            )));
        }
        let val_str = raw_val.trim();
        if val_str.is_empty() {
            return Err(CliError::InvalidArgs(format!(
                "invalid --set value for `{key}`: missing numeric value"
            )));
        }
        let val: f64 = val_str.parse().map_err(|_| {
            CliError::InvalidArgs(format!(
                "invalid --set value `{val_str}` for `{key}`: expected a finite floating-point number"
            ))
        })?;
        if !val.is_finite() {
            return Err(CliError::InvalidArgs(format!(
                "invalid --set value `{val_str}` for `{key}`: non-finite values (NaN/Inf) are not allowed"
            )));
        }
        overrides.insert(key.to_string(), val);
    }
    Ok(overrides)
}

/// Validates and trims requested `--stems` names, rejecting empty stem identifiers with Exit Code 2.
pub fn parse_stems(raw_stems: &[String]) -> Result<Vec<String>, CliError> {
    let mut stems = Vec::with_capacity(raw_stems.len());
    for raw in raw_stems {
        let name = raw.trim();
        if name.is_empty() {
            return Err(CliError::InvalidArgs(
                "invalid --stems argument: empty stem name".to_string(),
            ));
        }
        stems.push(name.to_string());
    }
    Ok(stems)
}

/// Parses repeated `--sweep <macro=v1,v2,...>` axes into [`SweepAxis`] specs, rejecting malformed
/// syntax, empty value lists, or non-finite values with Exit Code 2.
pub fn parse_sweep_axes(entries: &[String]) -> Result<Vec<SweepAxis>, CliError> {
    let mut axes = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some((raw_param, raw_values)) = entry.split_once('=') else {
            return Err(CliError::InvalidArgs(format!(
                "invalid --sweep argument `{entry}`: expected `<macro>=v1,v2,...`"
            )));
        };
        let param = raw_param.trim();
        if param.is_empty() || param.chars().any(char::is_whitespace) {
            return Err(CliError::InvalidArgs(format!(
                "invalid --sweep macro name `{raw_param}` in `{entry}`: expected non-empty identifier without whitespace"
            )));
        }
        let values_str = raw_values.trim();
        if values_str.is_empty() {
            return Err(CliError::InvalidArgs(format!(
                "invalid --sweep values for `{param}`: expected at least one finite numeric value"
            )));
        }
        let mut values = Vec::new();
        for token in raw_values.split(',') {
            let trimmed = token.trim();
            if trimmed.is_empty() {
                return Err(CliError::InvalidArgs(format!(
                    "invalid --sweep argument `{entry}`: empty numeric value in `{param}` list"
                )));
            }
            let val: f64 = trimmed.parse().map_err(|_| {
                CliError::InvalidArgs(format!(
                    "invalid --sweep value `{trimmed}` for `{param}`: expected a finite floating-point number"
                ))
            })?;
            if !val.is_finite() {
                return Err(CliError::InvalidArgs(format!(
                    "invalid --sweep value `{trimmed}` for `{param}`: non-finite values (NaN/Inf) are not allowed"
                )));
            }
            values.push(val);
        }
        axes.push(SweepAxis {
            param: param.to_string(),
            values,
        });
    }
    Ok(axes)
}
