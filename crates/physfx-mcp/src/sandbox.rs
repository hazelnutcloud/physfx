//! Strict filesystem path sandboxing for `physfx mcp`.
//!
//! - **Write policy:** Every output file or directory (WAV renders, stems, batch output
//!   directories, manifests, plots, initialized presets, tuned patches) MUST resolve strictly
//!   inside `sandbox_dir`. Relative paths are anchored at `sandbox_dir`. Lexical `..` traversal
//!   and symlink escapes are rejected with [`EngineError::ResourceLimit`] (Exit Code `6`).
//! - **Read policy:** Input file reads (patches, audio files, reference audio) MUST resolve
//!   inside `sandbox_dir` or one of the explicitly configured `allow_read_dirs` (after symlink
//!   resolution), rejecting any escape outside allowed roots with [`EngineError::ResourceLimit`]
//!   (Exit Code `6`) without acting as a path-existence oracle.

use std::path::{Component, Path, PathBuf};

use physfx_engine::EngineError;
use physfx_io::IoError;

/// Canonicalized filesystem sandbox policy shared across all MCP tools.
#[derive(Clone, Debug)]
pub struct SandboxPolicy {
    sandbox_root: PathBuf,
    allow_read_roots: Vec<PathBuf>,
}

impl SandboxPolicy {
    /// Initializes and validates the sandbox directory (creating it if absent) and all optional
    /// read-only allowlist directories.
    pub fn new(sandbox_dir: &Path, allow_read_dirs: &[PathBuf]) -> Result<Self, EngineError> {
        if sandbox_dir.as_os_str().is_empty() {
            return Err(EngineError::ResourceLimit(
                "sandbox_dir must not be empty".to_string(),
            ));
        }

        if !sandbox_dir.exists() {
            std::fs::create_dir_all(sandbox_dir).map_err(|e| {
                EngineError::ResourceLimit(format!(
                    "failed to create sandbox_dir `{}`: {e}",
                    sandbox_dir.display()
                ))
            })?;
        } else if !sandbox_dir.is_dir() {
            return Err(EngineError::ResourceLimit(format!(
                "sandbox_dir `{}` is not a directory",
                sandbox_dir.display()
            )));
        }

        let sandbox_root = std::fs::canonicalize(sandbox_dir).map_err(|e| {
            EngineError::ResourceLimit(format!(
                "failed to canonicalize sandbox_dir `{}`: {e}",
                sandbox_dir.display()
            ))
        })?;

        let mut allow_read_roots = Vec::with_capacity(allow_read_dirs.len());
        for dir in allow_read_dirs {
            if dir.as_os_str().is_empty() {
                return Err(EngineError::ResourceLimit(
                    "allow_read_dir entry must not be empty".to_string(),
                ));
            }
            if !dir.is_dir() {
                return Err(EngineError::ResourceLimit(format!(
                    "allow_read_dir `{}` does not exist or is not a directory",
                    dir.display()
                )));
            }
            let canon = std::fs::canonicalize(dir).map_err(|e| {
                EngineError::ResourceLimit(format!(
                    "failed to canonicalize allow_read_dir `{}`: {e}",
                    dir.display()
                ))
            })?;
            if !allow_read_roots.contains(&canon) {
                allow_read_roots.push(canon);
            }
        }

        Ok(Self {
            sandbox_root,
            allow_read_roots,
        })
    }

    /// Canonicalized write sandbox root directory.
    pub fn sandbox_root(&self) -> &Path {
        &self.sandbox_root
    }

    /// Canonicalized additional read-only root directories.
    pub fn allow_read_roots(&self) -> &[PathBuf] {
        &self.allow_read_roots
    }

    /// Validates and resolves an output **file** path strictly inside `sandbox_root`,
    /// rejecting empty paths, `..` traversal, symlink escapes, and writing directly onto
    /// `sandbox_root` itself. Does NOT create parent directories yet (call
    /// [`Self::ensure_write_parent_dir`] right before writing).
    pub fn resolve_write_file(&self, raw: &str, field_name: &str) -> Result<PathBuf, EngineError> {
        let resolved = self.resolve_write_path_inner(raw, field_name, false)?;
        if resolved == self.sandbox_root {
            return Err(EngineError::ResourceLimit(format!(
                "{field_name} `{raw}` resolves to sandbox root directory; expected a file path inside sandbox"
            )));
        }
        Ok(resolved)
    }

    /// Validates and resolves an output **directory** path strictly inside `sandbox_root`
    /// (allowing `sandbox_root` itself, e.g. `"."`, for batch exports).
    pub fn resolve_write_dir(&self, raw: &str, field_name: &str) -> Result<PathBuf, EngineError> {
        self.resolve_write_path_inner(raw, field_name, true)
    }

    /// Validates a derived sibling/child write path (such as a stem WAV path derived from an
    /// already-validated `output_path`) to guarantee no symlink or traversal escape.
    pub fn validate_derived_write_file(
        &self,
        path: &Path,
        field_name: &str,
    ) -> Result<PathBuf, EngineError> {
        let normalized = if path.is_absolute() {
            lexical_normalize_absolute(path)
                .filter(|p| p.starts_with(&self.sandbox_root))
        } else {
            lexical_normalize_under(&self.sandbox_root, path)
        }
        .ok_or_else(|| {
            EngineError::ResourceLimit(format!(
                "{field_name} `{}` escapes sandbox_dir `{}`",
                path.display(),
                self.sandbox_root.display()
            ))
        })?;
        self.verify_write_candidate(&normalized, field_name, false)?;
        Ok(normalized)
    }

    /// Safely creates any missing interior parent directories inside `sandbox_root` for a
    /// previously validated write file path, verifying every existing ancestor remains confined.
    pub fn ensure_write_parent_dir(
        &self,
        validated_file: &Path,
        field_name: &str,
    ) -> Result<(), EngineError> {
        let Some(parent) = validated_file.parent() else {
            return Err(EngineError::ResourceLimit(format!(
                "{field_name} `{}` has no valid parent directory inside sandbox",
                validated_file.display()
            )));
        };
        if !parent.starts_with(&self.sandbox_root) {
            return Err(EngineError::ResourceLimit(format!(
                "{field_name} parent `{}` escapes sandbox_dir `{}`",
                parent.display(),
                self.sandbox_root.display()
            )));
        }
        self.verify_write_candidate(parent, field_name, true)?;
        std::fs::create_dir_all(parent).map_err(IoError::Io)?;
        let canon_parent = std::fs::canonicalize(parent).map_err(IoError::Io)?;
        if !canon_parent.starts_with(&self.sandbox_root) {
            return Err(EngineError::ResourceLimit(format!(
                "{field_name} parent `{}` escapes sandbox_dir `{}` via symlink",
                parent.display(),
                self.sandbox_root.display()
            )));
        }
        Ok(())
    }

    /// Validates and resolves an input **file** path for reading inside `sandbox_root` or one
    /// of `allow_read_roots`.
    ///
    /// Rejects paths outside all allowed roots (including symlink escapes) with
    /// [`EngineError::ResourceLimit`] (Exit Code `6`). Returns [`EngineError::Io`] (Exit Code `1`)
    /// only when the path is legitimately inside an allowed root and does not exist.
    pub fn resolve_read_file(&self, raw: &str, field_name: &str) -> Result<PathBuf, EngineError> {
        validate_raw_path_syntax(raw, field_name)?;
        let input = Path::new(raw);

        if input.is_absolute() {
            let normalized = lexical_normalize_absolute(input).ok_or_else(|| {
                EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` is not a valid normalized path"
                ))
            })?;
            return self.verify_read_candidate(&normalized, raw, field_name);
        }

        // Relative path: try sandbox_root first, then each allow_read_root in order.
        let mut saw_in_bounds_missing: Option<PathBuf> = None;
        for root in std::iter::once(&self.sandbox_root).chain(self.allow_read_roots.iter()) {
            let Some(candidate) = lexical_normalize_under(root, input) else {
                // Path traversed above this root via `..`: reject immediately as escape!
                return Err(EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` escapes allowed sandbox/read directories via path traversal"
                )));
            };

            // Check if the candidate exists (including as a symlink).
            if std::fs::symlink_metadata(&candidate).is_ok() {
                let canon = std::fs::canonicalize(&candidate).map_err(|_| {
                    EngineError::ResourceLimit(format!(
                        "{field_name} `{raw}` points to an unreadable or broken symlink"
                    ))
                })?;
                if !self.is_within_read_roots(&canon) {
                    return Err(EngineError::ResourceLimit(format!(
                        "{field_name} `{raw}` escapes allowed read directories via symlink"
                    )));
                }
                if !canon.is_file() {
                    return Err(EngineError::Io(IoError::InvalidInput(format!(
                        "{field_name} `{raw}` is not a regular file"
                    ))));
                }
                return Ok(canon);
            }

            // Ensure no existing ancestor symlink escapes before recording as in-bounds missing.
            if self.deepest_existing_ancestor_within(&candidate, |p| self.is_within_read_roots(p))
                && saw_in_bounds_missing.is_none()
            {
                saw_in_bounds_missing = Some(candidate);
            }
        }

        if let Some(missing) = saw_in_bounds_missing {
            return Err(EngineError::Io(IoError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "{field_name} `{}` not found inside allowed directories",
                    missing.display()
                ),
            ))));
        }

        Err(EngineError::ResourceLimit(format!(
            "{field_name} `{raw}` is outside sandbox_dir and allow_read_dirs"
        )))
    }

    fn resolve_write_path_inner(
        &self,
        raw: &str,
        field_name: &str,
        allow_dir: bool,
    ) -> Result<PathBuf, EngineError> {
        validate_raw_path_syntax(raw, field_name)?;
        let input = Path::new(raw);

        let candidate = if input.is_absolute() {
            let normalized = lexical_normalize_absolute(input).ok_or_else(|| {
                EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` is not a valid normalized path"
                ))
            })?;
            if !normalized.starts_with(&self.sandbox_root) {
                return Err(EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` escapes sandbox_dir `{}`",
                    self.sandbox_root.display()
                )));
            }
            normalized
        } else {
            lexical_normalize_under(&self.sandbox_root, input).ok_or_else(|| {
                EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` escapes sandbox_dir `{}` via path traversal",
                    self.sandbox_root.display()
                ))
            })?
        };

        self.verify_write_candidate(&candidate, field_name, allow_dir)?;
        Ok(candidate)
    }

    fn verify_write_candidate(
        &self,
        candidate: &Path,
        field_name: &str,
        allow_dir: bool,
    ) -> Result<(), EngineError> {
        if !candidate.starts_with(&self.sandbox_root) {
            return Err(EngineError::ResourceLimit(format!(
                "{field_name} `{}` escapes sandbox_dir `{}`",
                candidate.display(),
                self.sandbox_root.display()
            )));
        }

        // Walk every component below `sandbox_root` that already exists on disk and reject any
        // symlink (including dangling symlinks) or canonical path escaping `sandbox_root`.
        let rel = candidate
            .strip_prefix(&self.sandbox_root)
            .map_err(|_| EngineError::ResourceLimit("path outside sandbox_dir".to_string()))?;

        let mut cur = self.sandbox_root.clone();
        for comp in rel.components() {
            cur.push(comp.as_os_str());
            match std::fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(EngineError::ResourceLimit(format!(
                            "{field_name} `{}` traverses or targets a symlink inside sandbox_dir (disallowed for writes)",
                            candidate.display()
                        )));
                    }
                    let canon = std::fs::canonicalize(&cur).map_err(|e| {
                        EngineError::ResourceLimit(format!(
                            "failed to verify sandbox path `{}`: {e}",
                            cur.display()
                        ))
                    })?;
                    if !canon.starts_with(&self.sandbox_root) {
                        return Err(EngineError::ResourceLimit(format!(
                            "{field_name} `{}` escapes sandbox_dir `{}`",
                            candidate.display(),
                            self.sandbox_root.display()
                        )));
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    // Remaining components do not yet exist and have already been lexically
                    // verified to contain no `..` traversal.
                    break;
                }
                Err(err) => {
                    return Err(EngineError::Io(IoError::Io(err)));
                }
            }
        }

        if let Ok(meta) = std::fs::symlink_metadata(candidate) {
            if !allow_dir && meta.is_dir() {
                return Err(EngineError::ResourceLimit(format!(
                    "{field_name} `{}` points to an existing directory; expected a file path",
                    candidate.display()
                )));
            }
            if allow_dir && !meta.is_dir() {
                return Err(EngineError::ResourceLimit(format!(
                    "{field_name} `{}` points to an existing non-directory; expected a directory path",
                    candidate.display()
                )));
            }
        }

        Ok(())
    }

    fn verify_read_candidate(
        &self,
        normalized: &Path,
        raw: &str,
        field_name: &str,
    ) -> Result<PathBuf, EngineError> {
        // First check whether the lexically normalized path is inside an allowed root.
        let lexically_allowed = self.is_within_read_roots(normalized);

        if std::fs::symlink_metadata(normalized).is_ok() {
            let canon = std::fs::canonicalize(normalized).map_err(|_| {
                EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` points to an unreadable or broken symlink"
                ))
            })?;
            if !self.is_within_read_roots(&canon) {
                return Err(EngineError::ResourceLimit(format!(
                    "{field_name} `{raw}` is outside sandbox_dir and allow_read_dirs"
                )));
            }
            if !canon.is_file() {
                return Err(EngineError::Io(IoError::InvalidInput(format!(
                    "{field_name} `{raw}` is not a regular file"
                ))));
            }
            return Ok(canon);
        }

        // File does not exist: never leak existence for paths outside allowed roots.
        if !lexically_allowed
            || !self
                .deepest_existing_ancestor_within(normalized, |p| self.is_within_read_roots(p))
        {
            return Err(EngineError::ResourceLimit(format!(
                "{field_name} `{raw}` is outside sandbox_dir and allow_read_dirs"
            )));
        }

        Err(EngineError::Io(IoError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{field_name} `{raw}` not found"),
        ))))
    }

    fn is_within_read_roots(&self, canonical_path: &Path) -> bool {
        canonical_path.starts_with(&self.sandbox_root)
            || self
                .allow_read_roots
                .iter()
                .any(|root| canonical_path.starts_with(root))
    }

    fn deepest_existing_ancestor_within<F>(&self, candidate: &Path, check: F) -> bool
    where
        F: Fn(&Path) -> bool,
    {
        let mut cur = candidate;
        loop {
            if std::fs::symlink_metadata(cur).is_ok() {
                return std::fs::canonicalize(cur).is_ok_and(|canon| check(&canon));
            }
            match cur.parent() {
                Some(parent) => cur = parent,
                None => return false,
            }
        }
    }
}

fn validate_raw_path_syntax(raw: &str, field_name: &str) -> Result<(), EngineError> {
    if raw.trim().is_empty() {
        return Err(EngineError::ResourceLimit(format!(
            "{field_name} must not be empty"
        )));
    }
    if raw.contains('\0') {
        return Err(EngineError::ResourceLimit(format!(
            "{field_name} contains forbidden NUL byte"
        )));
    }
    Ok(())
}

/// Lexically normalizes a relative path under `root`, returning `None` if `..` ever pops
/// above `root` or if `rel` is unexpectedly absolute/prefixed.
fn lexical_normalize_under(root: &Path, rel: &Path) -> Option<PathBuf> {
    let mut parts: Vec<&std::ffi::OsStr> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => parts.push(seg),
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    let mut out = root.to_path_buf();
    for seg in parts {
        out.push(seg);
    }
    Some(out)
}

/// Lexically normalizes an absolute path, collapsing `.` and `..` without touching the OS.
fn lexical_normalize_absolute(abs: &Path) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    let mut depth = 0usize;
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::Normal(seg) => {
                out.push(seg);
                depth += 1;
            }
            Component::ParentDir => {
                if depth == 0 {
                    return None;
                }
                out.pop();
                depth -= 1;
            }
        }
    }
    Some(out)
}
