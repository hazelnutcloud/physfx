//! Zero-allocation thread-local status and error diagnostics shared across C-ABI calls.

use std::cell::RefCell;
use std::ffi::c_char;

use physfx_graph::{GraphError, RuntimeError};

/// Standardized C-ABI status codes mirroring `physfx` Exit Codes (`0`..=`6`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysfxStatus {
    /// Operation succeeded.
    Ok = 0,
    /// Unexpected runtime error, UTF-8 decoding failure, or panic caught at FFI boundary.
    ErrorInternal = 1,
    /// Invalid argument (null pointer, invalid handle/slot/index, invalid buffer size).
    ErrorInvalidArg = 2,
    /// Patch schema, unknown field, bounds, or macro expression error.
    ErrorSchema = 3,
    /// Graph topology error (cycle, missing port, port mismatch, multi-writer control).
    ErrorTopology = 4,
    /// Numerical instability (`NaN`/`Inf`) detected during audio processing.
    ErrorNumerical = 5,
    /// Resource or capacity limit exceeded (e.g., live event queue full).
    ErrorLimit = 6,
}

impl PhysfxStatus {
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Fixed-capacity NUL-terminated error message buffer stored in TLS so clearing or recording
/// errors never allocates on the global heap.
const LAST_ERROR_BUF_CAP: usize = 512;

struct LastErrorState {
    code: i32,
    buf: [u8; LAST_ERROR_BUF_CAP],
}

impl LastErrorState {
    const fn empty() -> Self {
        Self {
            code: PhysfxStatus::Ok.as_i32(),
            buf: [0u8; LAST_ERROR_BUF_CAP],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.code = PhysfxStatus::Ok.as_i32();
        self.buf[0] = 0;
    }

    fn set(&mut self, status: PhysfxStatus, msg: &str) {
        self.code = status.as_i32();
        let max_copy = LAST_ERROR_BUF_CAP - 1;
        let bytes = msg.as_bytes();
        let mut len = bytes.len().min(max_copy);
        // Strip embedded NUL bytes cleanly and stay on a UTF-8 char boundary.
        while len > 0 && !msg.is_char_boundary(len) {
            len -= 1;
        }
        let mut write = 0usize;
        for &b in &bytes[..len] {
            self.buf[write] = if b == 0 { b' ' } else { b };
            write += 1;
        }
        self.buf[write] = 0;
    }
}

thread_local! {
    static LAST_ERROR: RefCell<LastErrorState> = const { RefCell::new(LastErrorState::empty()) };
}

/// Clears thread-local last error with zero heap allocations.
#[inline]
pub fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        if let Ok(mut state) = cell.try_borrow_mut() {
            state.clear();
        }
    });
}

/// Records thread-local status code and NUL-terminated message without heap allocation.
pub fn set_last_error(status: PhysfxStatus, msg: &str) -> i32 {
    LAST_ERROR.with(|cell| {
        if let Ok(mut state) = cell.try_borrow_mut() {
            state.set(status, msg);
        }
    });
    status.as_i32()
}

/// Returns the last status code on the calling thread (`0` when no error is set).
#[inline]
pub fn last_error_code() -> i32 {
    LAST_ERROR.with(|cell| {
        cell.try_borrow()
            .map_or(PhysfxStatus::Ok.as_i32(), |s| s.code)
    })
}

/// Returns a stable NUL-terminated C string pointer into the calling thread's error buffer.
///
/// The returned pointer remains valid until the next `physfx_*` call on the same thread.
pub fn last_error_message_ptr() -> *const c_char {
    LAST_ERROR.with(|cell| {
        cell.try_borrow()
            .map_or(c"".as_ptr(), |s| s.buf.as_ptr().cast::<c_char>())
    })
}

/// Maps a [`GraphError`] to its standardized [`PhysfxStatus`].
pub fn status_from_graph_error(err: &GraphError) -> PhysfxStatus {
    match err {
        GraphError::SchemaValidation { .. } | GraphError::Expression { .. } => {
            PhysfxStatus::ErrorSchema
        }
        GraphError::Topology(_) => PhysfxStatus::ErrorTopology,
    }
}

/// Maps a [`RuntimeError`] to its standardized [`PhysfxStatus`].
pub fn status_from_runtime_error(err: &RuntimeError) -> PhysfxStatus {
    match err {
        RuntimeError::NumericalInstability { .. } => PhysfxStatus::ErrorNumerical,
        RuntimeError::BlockTooLarge { .. }
        | RuntimeError::InvalidMacroUpdate { .. }
        | RuntimeError::InvalidParamUpdate { .. }
        | RuntimeError::InvalidNodeIndex { .. }
        | RuntimeError::InvalidEventPayload { .. } => PhysfxStatus::ErrorInvalidArg,
        RuntimeError::EventQueueFull { .. } => PhysfxStatus::ErrorLimit,
        RuntimeError::Dsp { .. } => PhysfxStatus::ErrorInternal,
        RuntimeError::ExpressionEval { .. } => PhysfxStatus::ErrorSchema,
    }
}
