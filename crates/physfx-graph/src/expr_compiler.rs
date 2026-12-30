//! Deterministic macro expression parser and compiler targeting
//! [`physfx_core::expr::ExprProgram`].
//!
//! Grammar:
//! ```text
//! expr    := term (('+' | '-') term)*
//! term    := unary (('*' | '/') unary)*
//! unary   := ('-' | '+') unary | primary
//! primary := NUMBER
//!          | 'macros' '.' IDENT
//!          | IDENT '(' (expr (',' expr)*)? ')'
//!          | '(' expr ')'
//! ```

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::expr::{ExprOp, ExprProgram};

use crate::GraphError;
use crate::registry::suggest_nearest;

/// Maximum recursive expression nesting depth to guard the parser call stack.
const MAX_PARSE_DEPTH: usize = 64;

/// Built-in deterministic functions matching [`ExprOp`].
const BUILTIN_FUNCTIONS: &[(&str, usize, ExprOp)] = &[
    ("min", 2, ExprOp::Min),
    ("max", 2, ExprOp::Max),
    ("clamp", 3, ExprOp::Clamp),
    ("lerp", 3, ExprOp::Lerp),
    ("abs", 1, ExprOp::Abs),
    ("sqrt", 1, ExprOp::Sqrt),
    ("pow", 2, ExprOp::Pow),
    ("exp", 1, ExprOp::Exp),
    ("ln", 1, ExprOp::Ln),
    ("sin", 1, ExprOp::Sin),
    ("cos", 1, ExprOp::Cos),
    ("db_to_lin", 1, ExprOp::DbToLin),
    ("lin_to_db", 1, ExprOp::LinToDb),
];

/// A compiled expression paired with the sorted, deduplicated list of macro slot indices it reads.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledExpr {
    pub program: ExprProgram,
    pub used_macros: Vec<u16>,
}

/// Extracts the sorted, deduplicated macro slot indices referenced by an [`ExprProgram`].
pub fn expr_macro_slots(program: &ExprProgram) -> Vec<u16> {
    let mut slots = BTreeSet::new();
    for &op in program.ops() {
        if let ExprOp::LoadVar(idx) = op {
            slots.insert(idx);
        }
    }
    slots.into_iter().collect()
}

/// Parses and compiles a macro expression string into an [`ExprProgram`].
pub fn compile_expr(
    source: &str,
    macro_slots: &BTreeMap<String, u16>,
    json_pointer: &str,
) -> Result<ExprProgram, GraphError> {
    compile_expr_with_deps(source, macro_slots, json_pointer).map(|c| c.program)
}

/// Parses and compiles a macro expression string into a [`CompiledExpr`] carrying macro dependencies.
pub fn compile_expr_with_deps(
    source: &str,
    macro_slots: &BTreeMap<String, u16>,
    json_pointer: &str,
) -> Result<CompiledExpr, GraphError> {
    let tokens = tokenize(source, json_pointer)?;
    if tokens.is_empty() {
        return Err(GraphError::Expression {
            json_pointer: json_pointer.to_string(),
            message: "empty expression".to_string(),
        });
    }

    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        depth: 0,
        macro_slots,
        json_pointer,
        ops: Vec::new(),
        used_macros: BTreeSet::new(),
    };

    parser.parse_expr()?;
    if let Some(tok) = parser.peek() {
        return Err(parser.err(format!(
            "unexpected token {} at byte {}",
            tok.kind.describe(),
            tok.span_start
        )));
    }

    let program = ExprProgram::new(parser.ops).map_err(|e| GraphError::Expression {
        json_pointer: json_pointer.to_string(),
        message: e.to_string(),
    })?;

    Ok(CompiledExpr {
        program,
        used_macros: parser.used_macros.into_iter().collect(),
    })
}

#[derive(Clone, Debug, PartialEq)]
struct Token {
    kind: TokenKind,
    span_start: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    Comma,
    Dot,
}

impl TokenKind {
    fn describe(&self) -> String {
        match self {
            Self::Number(v) => format!("number `{v}`"),
            Self::Ident(s) => format!("identifier `{s}`"),
            Self::Plus => "`+`".to_string(),
            Self::Minus => "`-`".to_string(),
            Self::Star => "`*`".to_string(),
            Self::Slash => "`/`".to_string(),
            Self::LParen => "`(`".to_string(),
            Self::RParen => "`)`".to_string(),
            Self::Comma => "`,`".to_string(),
            Self::Dot => "`.`".to_string(),
        }
    }
}

fn tokenize(source: &str, json_pointer: &str) -> Result<Vec<Token>, GraphError> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        let start = i;
        match b {
            b'+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    span_start: start,
                });
                i += 1;
            }
            b'-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    span_start: start,
                });
                i += 1;
            }
            b'*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    span_start: start,
                });
                i += 1;
            }
            b'/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    span_start: start,
                });
                i += 1;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    span_start: start,
                });
                i += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    span_start: start,
                });
                i += 1;
            }
            b',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    span_start: start,
                });
                i += 1;
            }
            b'.' if !(i + 1 < len && bytes[i + 1].is_ascii_digit()) => {
                tokens.push(Token {
                    kind: TokenKind::Dot,
                    span_start: start,
                });
                i += 1;
            }
            b'0'..=b'9' | b'.' => {
                // Parse integer / decimal / scientific notation literal.
                let mut seen_dot = false;
                if bytes[i] == b'.' {
                    seen_dot = true;
                    i += 1;
                }
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if !seen_dot && i < len && bytes[i] == b'.' {
                    i += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_digits_start = i;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_digits_start {
                        return Err(GraphError::Expression {
                            json_pointer: json_pointer.to_string(),
                            message: format!(
                                "invalid numeric literal exponent near byte {start}: `{}`",
                                &source[start..i]
                            ),
                        });
                    }
                }
                let slice = &source[start..i];
                let val = slice.parse::<f64>().map_err(|_| GraphError::Expression {
                    json_pointer: json_pointer.to_string(),
                    message: format!("invalid numeric literal `{slice}` at byte {start}"),
                })?;
                if !val.is_finite() {
                    return Err(GraphError::Expression {
                        json_pointer: json_pointer.to_string(),
                        message: format!("numeric literal `{slice}` is not finite at byte {start}"),
                    });
                }
                tokens.push(Token {
                    kind: TokenKind::Number(val),
                    span_start: start,
                });
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                i += 1;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(source[start..i].to_string()),
                    span_start: start,
                });
            }
            _ => {
                let ch = source[i..].chars().next().unwrap_or('?');
                return Err(GraphError::Expression {
                    json_pointer: json_pointer.to_string(),
                    message: format!("unexpected character `{ch}` at byte {start}"),
                });
            }
        }
    }

    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
    macro_slots: &'a BTreeMap<String, u16>,
    json_pointer: &'a str,
    ops: Vec<ExprOp>,
    used_macros: BTreeSet<u16>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn peek_offset(&self, offset: usize) -> Option<&'a Token> {
        self.tokens.get(self.pos + offset)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn err(&self, message: String) -> GraphError {
        GraphError::Expression {
            json_pointer: self.json_pointer.to_string(),
            message,
        }
    }

    fn enter_depth(&mut self) -> Result<(), GraphError> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(self.err(format!(
                "expression nesting exceeds maximum depth ({MAX_PARSE_DEPTH})"
            )));
        }
        Ok(())
    }

    fn exit_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_expr(&mut self) -> Result<(), GraphError> {
        self.enter_depth()?;
        self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.next();
                    self.parse_term()?;
                    self.ops.push(ExprOp::Add);
                }
                TokenKind::Minus => {
                    self.next();
                    self.parse_term()?;
                    self.ops.push(ExprOp::Sub);
                }
                _ => break,
            }
        }
        self.exit_depth();
        Ok(())
    }

    fn parse_term(&mut self) -> Result<(), GraphError> {
        self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Star => {
                    self.next();
                    self.parse_unary()?;
                    self.ops.push(ExprOp::Mul);
                }
                TokenKind::Slash => {
                    self.next();
                    self.parse_unary()?;
                    self.ops.push(ExprOp::Div);
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn parse_unary(&mut self) -> Result<(), GraphError> {
        if let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Minus => {
                    self.next();
                    self.enter_depth()?;
                    self.parse_unary()?;
                    self.exit_depth();
                    self.ops.push(ExprOp::Neg);
                    return Ok(());
                }
                TokenKind::Plus => {
                    self.next();
                    self.enter_depth()?;
                    self.parse_unary()?;
                    self.exit_depth();
                    return Ok(());
                }
                _ => {}
            }
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<(), GraphError> {
        let Some(tok) = self.peek() else {
            return Err(self.err("unexpected end of expression".to_string()));
        };

        match &tok.kind {
            TokenKind::Number(v) => {
                let v = *v;
                self.next();
                self.ops.push(ExprOp::PushConst(v));
                Ok(())
            }
            TokenKind::LParen => {
                self.next();
                self.parse_expr()?;
                match self.next() {
                    Some(Token {
                        kind: TokenKind::RParen,
                        ..
                    }) => Ok(()),
                    Some(other) => Err(self.err(format!(
                        "expected `)` at byte {}, found {}",
                        other.span_start,
                        other.kind.describe()
                    ))),
                    None => Err(self.err("unclosed `(` in expression".to_string())),
                }
            }
            TokenKind::Ident(ident) => {
                let ident = ident.clone();
                let start = tok.span_start;
                match self.peek_offset(1).map(|t| &t.kind) {
                    Some(TokenKind::Dot) => {
                        self.next(); // ident
                        self.next(); // '.'
                        if ident != "macros" {
                            return Err(self.err(format!(
                                "unknown namespace `{ident}` at byte {start}; only `macros.<name>` is supported"
                            )));
                        }
                        let macro_name = match self.next() {
                            Some(Token {
                                kind: TokenKind::Ident(name),
                                ..
                            }) => name.clone(),
                            Some(other) => {
                                return Err(self.err(format!(
                                    "expected macro name after `macros.` at byte {}, found {}",
                                    other.span_start,
                                    other.kind.describe()
                                )));
                            }
                            None => {
                                return Err(
                                    self.err("expected macro name after `macros.`".to_string())
                                );
                            }
                        };
                        let Some(&slot) = self.macro_slots.get(&macro_name) else {
                            let hint = suggest_nearest(
                                &macro_name,
                                self.macro_slots.keys().map(String::as_str),
                            )
                            .map(|s| format!("; did you mean `macros.{s}`?"))
                            .unwrap_or_default();
                            return Err(
                                self.err(format!("unknown macro `macros.{macro_name}`{hint}"))
                            );
                        };
                        self.used_macros.insert(slot);
                        self.ops.push(ExprOp::LoadVar(slot));
                        Ok(())
                    }
                    Some(TokenKind::LParen) => {
                        self.next(); // func name
                        self.next(); // '('
                        self.parse_function_call(&ident, start)
                    }
                    _ => {
                        if self.macro_slots.contains_key(&ident) {
                            Err(self.err(format!(
                                "bare identifier `{ident}` at byte {start}; did you mean `macros.{ident}`?"
                            )))
                        } else {
                            Err(self.err(format!(
                                "unexpected identifier `{ident}` at byte {start}; expected number, `macros.<name>`, or function call"
                            )))
                        }
                    }
                }
            }
            _ => Err(self.err(format!(
                "expected value at byte {}, found {}",
                tok.span_start,
                tok.kind.describe()
            ))),
        }
    }

    fn parse_function_call(&mut self, name: &str, start: usize) -> Result<(), GraphError> {
        let Some(&(_, expected_arity, op)) = BUILTIN_FUNCTIONS.iter().find(|(n, _, _)| *n == name)
        else {
            let hint = suggest_nearest(name, BUILTIN_FUNCTIONS.iter().map(|(n, _, _)| *n))
                .map(|s| format!("; did you mean `{s}`?"))
                .unwrap_or_default();
            return Err(self.err(format!("unknown function `{name}` at byte {start}{hint}")));
        };

        let mut arg_count = 0usize;
        if let Some(Token {
            kind: TokenKind::RParen,
            ..
        }) = self.peek()
        {
            self.next();
        } else {
            loop {
                self.parse_expr()?;
                arg_count += 1;
                match self.peek().map(|t| &t.kind) {
                    Some(TokenKind::Comma) => {
                        self.next();
                    }
                    Some(TokenKind::RParen) => {
                        self.next();
                        break;
                    }
                    Some(_) => {
                        let other = self.peek().unwrap();
                        return Err(self.err(format!(
                            "expected `,` or `)` in call to `{name}` at byte {}, found {}",
                            other.span_start,
                            other.kind.describe()
                        )));
                    }
                    None => {
                        return Err(self.err(format!("unclosed argument list in call to `{name}`")));
                    }
                }
            }
        }

        if arg_count != expected_arity {
            return Err(self.err(format!(
                "function `{name}` expects {expected_arity} argument(s), got {arg_count}"
            )));
        }

        self.ops.push(op);
        Ok(())
    }
}
