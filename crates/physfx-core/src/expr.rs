//! Zero-allocation compiled stack bytecode VM for deterministic macro expressions.
//!
//! Macro expressions (e.g. `"0.85 + 0.6 * macros.barrel_length_m"`) are parsed and
//! compiled in `physfx-graph` into an [`ExprProgram`], then evaluated on the audio/control
//! hot path using a fixed stack buffer and pure-Rust `libm` math.

use alloc::vec::Vec;
use thiserror::Error;

use crate::math::{clamp, cos, db_to_lin, exp, fabs, lerp, lin_to_db, ln, pow, sin, sqrt};

/// Maximum evaluation stack depth (guarantees bounded stack memory and zero heap allocation).
pub const EXPR_MAX_STACK_DEPTH: usize = 64;

/// Single bytecode instruction for [`ExprProgram`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExprOp {
    PushConst(f64),
    LoadVar(u16),
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Min,
    Max,
    Clamp,
    Lerp,
    Abs,
    Sqrt,
    Pow,
    Exp,
    Ln,
    Sin,
    Cos,
    DbToLin,
    LinToDb,
}

/// Errors produced during zero-alloc bytecode evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ExprEvalError {
    #[error("expression stack underflow")]
    StackUnderflow,
    #[error("expression stack overflow (exceeds max depth {EXPR_MAX_STACK_DEPTH})")]
    StackOverflow,
    #[error("variable slot {0} out of bounds")]
    VariableOutOfBounds(u16),
    #[error("expression produced non-finite value (NaN/Inf)")]
    NonFiniteResult,
    #[error("expression did not leave exactly one value on stack")]
    InvalidFinalStack,
}

/// Compiled expression program ready for zero-allocation evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ExprProgram {
    ops: Vec<ExprOp>,
}

impl ExprProgram {
    /// Creates a new compiled expression program after verifying stack balance and depth.
    pub fn new(ops: Vec<ExprOp>) -> Result<Self, ExprEvalError> {
        let mut depth: isize = 0;
        for &op in &ops {
            let (pops, pushes): (isize, isize) = match op {
                ExprOp::PushConst(_) | ExprOp::LoadVar(_) => (0, 1),
                ExprOp::Neg
                | ExprOp::Abs
                | ExprOp::Sqrt
                | ExprOp::Exp
                | ExprOp::Ln
                | ExprOp::Sin
                | ExprOp::Cos
                | ExprOp::DbToLin
                | ExprOp::LinToDb => (1, 1),
                ExprOp::Add
                | ExprOp::Sub
                | ExprOp::Mul
                | ExprOp::Div
                | ExprOp::Min
                | ExprOp::Max
                | ExprOp::Pow => (2, 1),
                ExprOp::Clamp | ExprOp::Lerp => (3, 1),
            };
            if depth < pops {
                return Err(ExprEvalError::StackUnderflow);
            }
            depth = depth - pops + pushes;
            if depth as usize > EXPR_MAX_STACK_DEPTH {
                return Err(ExprEvalError::StackOverflow);
            }
        }
        if depth != 1 {
            return Err(ExprEvalError::InvalidFinalStack);
        }
        Ok(Self { ops })
    }

    /// Convenience constructor for a constant literal expression.
    pub fn constant(value: f64) -> Self {
        Self {
            ops: alloc::vec![ExprOp::PushConst(value)],
        }
    }

    #[inline]
    pub fn ops(&self) -> &[ExprOp] {
        &self.ops
    }

    /// Evaluates the expression against indexed variable slots (`macros.*`) with zero allocations.
    pub fn eval(&self, vars: &[f64]) -> Result<f64, ExprEvalError> {
        let mut stack = [0.0f64; EXPR_MAX_STACK_DEPTH];
        let mut sp: usize = 0;

        for &op in &self.ops {
            match op {
                ExprOp::PushConst(v) => {
                    if sp >= EXPR_MAX_STACK_DEPTH {
                        return Err(ExprEvalError::StackOverflow);
                    }
                    stack[sp] = v;
                    sp += 1;
                }
                ExprOp::LoadVar(idx) => {
                    let v = *vars
                        .get(idx as usize)
                        .ok_or(ExprEvalError::VariableOutOfBounds(idx))?;
                    if sp >= EXPR_MAX_STACK_DEPTH {
                        return Err(ExprEvalError::StackOverflow);
                    }
                    stack[sp] = v;
                    sp += 1;
                }
                ExprOp::Add => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    stack[sp - 1] += stack[sp];
                }
                ExprOp::Sub => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    stack[sp - 1] -= stack[sp];
                }
                ExprOp::Mul => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    stack[sp - 1] *= stack[sp];
                }
                ExprOp::Div => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    stack[sp - 1] /= stack[sp];
                }
                ExprOp::Neg => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = -stack[sp - 1];
                }
                ExprOp::Min => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    let b = stack[sp];
                    if b < stack[sp - 1] {
                        stack[sp - 1] = b;
                    }
                }
                ExprOp::Max => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    let b = stack[sp];
                    if b > stack[sp - 1] {
                        stack[sp - 1] = b;
                    }
                }
                ExprOp::Clamp => {
                    if sp < 3 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 2;
                    stack[sp - 1] = clamp(stack[sp - 1], stack[sp], stack[sp + 1]);
                }
                ExprOp::Lerp => {
                    if sp < 3 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 2;
                    stack[sp - 1] = lerp(stack[sp - 1], stack[sp], stack[sp + 1]);
                }
                ExprOp::Abs => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = fabs(stack[sp - 1]);
                }
                ExprOp::Sqrt => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = sqrt(stack[sp - 1]);
                }
                ExprOp::Pow => {
                    if sp < 2 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    sp -= 1;
                    stack[sp - 1] = pow(stack[sp - 1], stack[sp]);
                }
                ExprOp::Exp => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = exp(stack[sp - 1]);
                }
                ExprOp::Ln => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = ln(stack[sp - 1]);
                }
                ExprOp::Sin => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = sin(stack[sp - 1]);
                }
                ExprOp::Cos => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = cos(stack[sp - 1]);
                }
                ExprOp::DbToLin => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = db_to_lin(stack[sp - 1]);
                }
                ExprOp::LinToDb => {
                    if sp < 1 {
                        return Err(ExprEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = lin_to_db(stack[sp - 1]);
                }
            }
        }

        if sp != 1 {
            return Err(ExprEvalError::InvalidFinalStack);
        }
        let out = stack[0];
        if !out.is_finite() {
            return Err(ExprEvalError::NonFiniteResult);
        }
        Ok(out)
    }
}
