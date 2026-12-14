//! Pure-Rust TLA+ and `.cfg` front-end (lexer, layout-sensitive parser, and AST).

pub mod ast;
pub mod cfg;
pub mod lexer;
pub mod parser;
#[cfg(test)]
mod tests;

use std::fmt;

use eistla_ir::ModuleId;

pub use ast::Module;
pub use cfg::{CfgParseError, extract_embedded_cfg, extract_embedded_cfg_for, parse_cfg};
pub use lexer::{LexError, ProofStepKind, ProofStepToken, Token, TokenKind, lex_tla};
pub use parser::{ParseError, parse_tokens};

/// Combined lex or parse error for a TLA+ source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyntaxError {
    Lex(LexError),
    Parse(ParseError),
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lex(e) => e.fmt(f),
            Self::Parse(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SyntaxError {}

impl From<LexError> for SyntaxError {
    fn from(value: LexError) -> Self {
        Self::Lex(value)
    }
}

impl From<ParseError> for SyntaxError {
    fn from(value: ParseError) -> Self {
        Self::Parse(value)
    }
}

/// Lexes and parses a complete TLA+ module assigned [`ModuleId`] `module_id`.
///
/// # Errors
///
/// Returns [`SyntaxError`] if lexing or parsing fails.
pub fn parse_module(src: &str, module_id: ModuleId) -> Result<Module, SyntaxError> {
    let tokens = lex_tla(src, module_id)?;
    Ok(parse_tokens(&tokens)?)
}
