//! TLA+ lexer with 1-indexed line/column tracking, nested block comments,
//! module headers/dividers, strings, numbers, and all TLA+ operators.

use std::fmt;

use eistla_ir::{ModuleId, Span};

/// Lexical error with source location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Lex error at line {}, col {}: {}",
            self.span.start_line, self.span.start_col, self.message
        )
    }
}

impl std::error::Error for LexError {}

/// Kind of TLAPS proof step prefix (`<1>`, `<*>`, `<+>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProofStepKind {
    Level(u32),
    Star,
    Plus,
}

/// Parsed TLAPS proof step label token (e.g. `<1>a.`, `<2>1`, `<*>.`, `<+>.`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofStepToken {
    pub kind: ProofStepKind,
    pub name: Option<String>,
    pub has_dot: bool,
}

/// TLA+ lexical token kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    // Structural / delimiters
    DashDivider,
    ModuleEnd,
    Module,
    Extends,
    Constant,
    Variable,
    Recursive,
    Assume,
    Axiom,
    Theorem,
    Lemma,
    Corollary,
    Proposition,
    ProofStep(ProofStepToken),
    Local,
    Instance,
    With,

    // Expression keywords
    Let,
    InKw,
    Lambda,
    If,
    Then,
    Else,
    Case,
    Other,
    Choose,
    Subset,
    UnionKw,
    Domain,
    Enabled,
    Unchanged,
    Except,
    True,
    False,
    WfSub,
    SfSub,

    // Literals and identifiers
    Ident(String),
    Int(i64),
    Real(String),
    Str(String),
    Underscore,

    // Operators and punctuation
    EqEq,
    Implies,
    Iff,
    LeadsTo,
    WhilePlus,
    Land,
    Lor,
    Not,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Subseteq,
    Union,
    Intersect,
    SetDiff,
    Cross,
    Concat,
    IntDiv,
    DotDot,
    MapsTo,
    Arrow,
    LeftArrow,
    ColonGt,
    AtAt,
    Prime,
    Bang,
    At,
    Box,
    Diamond,
    Forall,
    Exists,
    TempForall,
    TempExists,
    Cdot,
    Plus,
    Minus,
    Star,
    Percent,
    Caret,
    UserInfixOp(&'static str),
    UserPostfixOp(&'static str),

    // Delimiters
    LAngle,
    RAngle,
    RAngleUnder,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    RBracketUnder,
    LParen,
    RParen,
    Comma,
    Colon,
    Dot,
    Eof,
}

/// Single lexed token with 1-indexed span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
    module: ModuleId,
}

impl<'a> Lexer<'a> {
    const fn new(src: &'a str, module: ModuleId) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            module,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn starts_with(&self, s: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(s)
    }

    fn advance_ascii(&mut self, count: usize) {
        for _ in 0..count {
            if let Some(b) = self.bytes.get(self.pos).copied() {
                self.pos += 1;
                if b == b'\n' {
                    self.line += 1;
                    self.col = 1;
                } else if b == b'\t' {
                    self.col = ((self.col - 1) / 4 + 1) * 4 + 1;
                } else if b != b'\r' {
                    self.col += 1;
                }
            }
        }
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else if ch == '\t' {
            self.col = ((self.col - 1) / 4 + 1) * 4 + 1;
        } else if ch != '\r' {
            self.col += 1;
        }
        Some(ch)
    }

    const fn span_from(&self, start_line: u32, start_col: u32) -> Span {
        let end_col = if self.col > 1 { self.col - 1 } else { 1 };
        Span::new(self.module, start_line, start_col, self.line, end_col)
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), LexError> {
        loop {
            while let Some(b) = self.peek_byte() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    self.advance_ascii(1);
                } else {
                    break;
                }
            }
            if self.starts_with(b"\\*") {
                self.advance_ascii(2);
                while let Some(ch) = self.advance_char() {
                    if ch == '\n' {
                        break;
                    }
                }
            } else if self.starts_with(b"(*") {
                self.skip_block_comment()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_block_comment(&mut self) -> Result<(), LexError> {
        let start_line = self.line;
        let start_col = self.col;
        self.advance_ascii(2);
        let mut depth: usize = 1;
        while depth > 0 {
            if self.is_eof() {
                return Err(LexError {
                    message: "Unterminated block comment".to_owned(),
                    span: Span::new(self.module, start_line, start_col, self.line, self.col),
                });
            }
            if self.starts_with(b"(*") {
                depth += 1;
                self.advance_ascii(2);
            } else if self.starts_with(b"*)") {
                depth -= 1;
                self.advance_ascii(2);
            } else {
                let _ = self.advance_char();
            }
        }
        Ok(())
    }

    fn lex_string(&mut self) -> Result<Token, LexError> {
        let start_line = self.line;
        let start_col = self.col;
        self.advance_ascii(1); // opening '"'
        let mut val = String::new();
        loop {
            let Some(ch) = self.advance_char() else {
                return Err(LexError {
                    message: "Unterminated string literal".to_owned(),
                    span: Span::new(self.module, start_line, start_col, self.line, self.col),
                });
            };
            match ch {
                '"' => {
                    return Ok(Token {
                        kind: TokenKind::Str(val),
                        span: self.span_from(start_line, start_col),
                    });
                }
                '\n' => {
                    return Err(LexError {
                        message: "Newline inside string literal".to_owned(),
                        span: Span::new(self.module, start_line, start_col, self.line, self.col),
                    });
                }
                '\\' => {
                    let Some(esc) = self.advance_char() else {
                        return Err(LexError {
                            message: "Unterminated escape in string literal".to_owned(),
                            span: Span::new(
                                self.module,
                                start_line,
                                start_col,
                                self.line,
                                self.col,
                            ),
                        });
                    };
                    match esc {
                        '"' => val.push('"'),
                        '\\' => val.push('\\'),
                        'n' => val.push('\n'),
                        't' => val.push('\t'),
                        'r' => val.push('\r'),
                        'f' => val.push('\x0C'),
                        other => {
                            return Err(LexError {
                                message: format!("Unknown string escape '\\{other}'"),
                                span: self.span_from(start_line, start_col),
                            });
                        }
                    }
                }
                other => val.push(other),
            }
        }
    }

    fn lex_int(&mut self) -> Result<Token, LexError> {
        let start_line = self.line;
        let start_col = self.col;
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() {
                self.advance_ascii(1);
            } else {
                break;
            }
        }
        if self.peek_byte() == Some(b'.')
            && self.bytes.get(self.pos + 1).is_some_and(u8::is_ascii_digit)
        {
            self.advance_ascii(1); // '.'
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_digit() {
                    self.advance_ascii(1);
                } else {
                    break;
                }
            }
            let text = self.src[start..self.pos].to_owned();
            return Ok(Token {
                kind: TokenKind::Real(text),
                span: self.span_from(start_line, start_col),
            });
        }
        if let Some(b) = self.peek_byte()
            && (b.is_ascii_alphabetic() || b == b'_')
        {
            while let Some(c) = self.peek_byte() {
                if c.is_ascii_alphanumeric() || c == b'_' {
                    self.advance_ascii(1);
                } else {
                    break;
                }
            }
            let text = &self.src[start..self.pos];
            if text.bytes().any(|c| c.is_ascii_alphabetic()) {
                return Ok(Token {
                    kind: TokenKind::Ident(text.to_owned()),
                    span: self.span_from(start_line, start_col),
                });
            }
            return Err(LexError {
                message: "Unexpected underscore immediately after integer literal".to_owned(),
                span: self.span_from(start_line, start_col),
            });
        }
        let text = &self.src[start..self.pos];
        let val = text.parse::<i64>().map_err(|_| LexError {
            message: format!("Integer literal out of i64 range: {text}"),
            span: self.span_from(start_line, start_col),
        })?;
        Ok(Token {
            kind: TokenKind::Int(val),
            span: self.span_from(start_line, start_col),
        })
    }

    fn lex_ident_or_kw(&mut self) -> Result<Token, LexError> {
        let start_line = self.line;
        let start_col = self.col;
        if self.starts_with(b"WF_") {
            self.advance_ascii(3);
            return Ok(Token {
                kind: TokenKind::WfSub,
                span: self.span_from(start_line, start_col),
            });
        }
        if self.starts_with(b"SF_") {
            self.advance_ascii(3);
            return Ok(Token {
                kind: TokenKind::SfSub,
                span: self.span_from(start_line, start_col),
            });
        }
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance_ascii(1);
            } else {
                break;
            }
        }
        let word = &self.src[start..self.pos];
        if word.starts_with('_') && word != "_" && !word.bytes().any(|b| b.is_ascii_alphabetic()) {
            return Err(LexError {
                message: format!(
                    "Invalid identifier '{word}': identifiers must contain at least one letter"
                ),
                span: self.span_from(start_line, start_col),
            });
        }
        let kind = match word {
            "_" => TokenKind::Underscore,
            "MODULE" => TokenKind::Module,
            "EXTENDS" => TokenKind::Extends,
            "CONSTANT" | "CONSTANTS" => TokenKind::Constant,
            "VARIABLE" | "VARIABLES" => TokenKind::Variable,
            "RECURSIVE" => TokenKind::Recursive,
            "ASSUME" | "ASSUMPTION" => TokenKind::Assume,
            "AXIOM" => TokenKind::Axiom,
            "THEOREM" => TokenKind::Theorem,
            "LEMMA" => TokenKind::Lemma,
            "COROLLARY" => TokenKind::Corollary,
            "PROPOSITION" => TokenKind::Proposition,
            "LOCAL" => TokenKind::Local,
            "INSTANCE" => TokenKind::Instance,
            "WITH" => TokenKind::With,
            "LET" => TokenKind::Let,
            "IN" => TokenKind::InKw,
            "LAMBDA" => TokenKind::Lambda,
            "IF" => TokenKind::If,
            "THEN" => TokenKind::Then,
            "ELSE" => TokenKind::Else,
            "CASE" => TokenKind::Case,
            "OTHER" => TokenKind::Other,
            "CHOOSE" => TokenKind::Choose,
            "SUBSET" => TokenKind::Subset,
            "UNION" => TokenKind::UnionKw,
            "DOMAIN" => TokenKind::Domain,
            "ENABLED" => TokenKind::Enabled,
            "UNCHANGED" => TokenKind::Unchanged,
            "EXCEPT" => TokenKind::Except,
            "TRUE" => TokenKind::True,
            "FALSE" => TokenKind::False,
            _ => TokenKind::Ident(word.to_owned()),
        };
        Ok(Token {
            kind,
            span: self.span_from(start_line, start_col),
        })
    }

    fn lex_backslash(&mut self) -> Result<Token, LexError> {
        let start_line = self.line;
        let start_col = self.col;
        self.advance_ascii(1); // '\'
        if self.peek_byte() == Some(b'/') {
            self.advance_ascii(1);
            return Ok(Token {
                kind: TokenKind::Lor,
                span: self.span_from(start_line, start_col),
            });
        }
        let word_start = self.pos;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_alphanumeric() {
                self.advance_ascii(1);
            } else {
                break;
            }
        }
        if self.pos == word_start {
            return Ok(Token {
                kind: TokenKind::SetDiff,
                span: self.span_from(start_line, start_col),
            });
        }
        let word = &self.src[word_start..self.pos];
        let kind = match word {
            "A" | "forall" => TokenKind::Forall,
            "E" | "exists" => TokenKind::Exists,
            "AA" => TokenKind::TempForall,
            "EE" => TokenKind::TempExists,
            "cdot" => TokenKind::Cdot,
            "X" | "times" => TokenKind::Cross,
            "in" => TokenKind::In,
            "notin" => TokenKind::NotIn,
            "subseteq" => TokenKind::Subseteq,
            "cup" | "union" => TokenKind::Union,
            "cap" | "intersect" => TokenKind::Intersect,
            "o" | "circ" => TokenKind::Concat,
            "div" => TokenKind::IntDiv,
            "lnot" | "neg" => TokenKind::Not,
            "land" => TokenKind::Land,
            "lor" => TokenKind::Lor,
            "equiv" => TokenKind::Iff,
            "leq" => TokenKind::Le,
            "geq" => TokenKind::Ge,
            "neq" => TokenKind::Neq,
            "oplus" => TokenKind::UserInfixOp("\\oplus"),
            "ominus" => TokenKind::UserInfixOp("\\ominus"),
            "otimes" => TokenKind::UserInfixOp("\\otimes"),
            "oslash" => TokenKind::UserInfixOp("\\oslash"),
            "odot" => TokenKind::UserInfixOp("\\odot"),
            "subset" => TokenKind::UserInfixOp("\\subset"),
            "supset" => TokenKind::UserInfixOp("\\supset"),
            "supseteq" => TokenKind::UserInfixOp("\\supseteq"),
            "bigcirc" => TokenKind::UserInfixOp("\\bigcirc"),
            "prec" => TokenKind::UserInfixOp("\\prec"),
            "preceq" => TokenKind::UserInfixOp("\\preceq"),
            "succ" => TokenKind::UserInfixOp("\\succ"),
            "succeq" => TokenKind::UserInfixOp("\\succeq"),
            "ll" => TokenKind::UserInfixOp("\\ll"),
            "gg" => TokenKind::UserInfixOp("\\gg"),
            "sqcap" => TokenKind::UserInfixOp("\\sqcap"),
            "sqcup" => TokenKind::UserInfixOp("\\sqcup"),
            "sqsubset" => TokenKind::UserInfixOp("\\sqsubset"),
            "sqsubseteq" => TokenKind::UserInfixOp("\\sqsubseteq"),
            "sqsupset" => TokenKind::UserInfixOp("\\sqsupset"),
            "sqsupseteq" => TokenKind::UserInfixOp("\\sqsupseteq"),
            "sim" => TokenKind::UserInfixOp("\\sim"),
            "simeq" => TokenKind::UserInfixOp("\\simeq"),
            "asymp" => TokenKind::UserInfixOp("\\asymp"),
            "approx" => TokenKind::UserInfixOp("\\approx"),
            "cong" => TokenKind::UserInfixOp("\\cong"),
            "doteq" => TokenKind::UserInfixOp("\\doteq"),
            "propto" => TokenKind::UserInfixOp("\\propto"),
            "star" => TokenKind::UserInfixOp("\\star"),
            "bullet" => TokenKind::UserInfixOp("\\bullet"),
            "wr" => TokenKind::UserInfixOp("\\wr"),
            "uplus" => TokenKind::UserInfixOp("\\uplus"),
            _ => {
                if let Some(val) = parse_radix_literal(word) {
                    TokenKind::Int(val)
                } else if word.starts_with(['b', 'B', 'h', 'H', 'O'])
                    || (word.starts_with('o') && word.len() > 1)
                {
                    return Err(LexError {
                        message: format!("Invalid non-decimal integer literal '\\{word}'"),
                        span: self.span_from(start_line, start_col),
                    });
                } else {
                    return Err(LexError {
                        message: format!("Unknown backslash operator '\\{word}'"),
                        span: self.span_from(start_line, start_col),
                    });
                }
            }
        };
        Ok(Token {
            kind,
            span: self.span_from(start_line, start_col),
        })
    }

    fn next_token(&mut self) -> Result<Token, LexError> {
        self.skip_whitespace_and_comments()?;
        let start_line = self.line;
        let start_col = self.col;
        let Some(b) = self.peek_byte() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: Span::new(self.module, start_line, start_col, start_line, start_col),
            });
        };

        if b == b'"' {
            return self.lex_string();
        }
        if b.is_ascii_digit() {
            return self.lex_int();
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            return self.lex_ident_or_kw();
        }
        if b == b'\\' {
            return self.lex_backslash();
        }
        self.lex_symbol(start_line, start_col, b)
    }

    #[allow(clippy::too_many_lines)]
    fn lex_symbol(
        &mut self,
        start_line: u32,
        start_col: u32,
        first: u8,
    ) -> Result<Token, LexError> {
        if self.starts_with(b"----") {
            while self.peek_byte() == Some(b'-') {
                self.advance_ascii(1);
            }
            return Ok(Token {
                kind: TokenKind::DashDivider,
                span: self.span_from(start_line, start_col),
            });
        }
        if self.starts_with(b"---") {
            self.advance_ascii(3);
            return Err(LexError {
                message: "Unexpected '---' (module header requires at least four '-')".to_owned(),
                span: self.span_from(start_line, start_col),
            });
        }
        if self.starts_with(b"====") {
            while self.peek_byte() == Some(b'=') {
                self.advance_ascii(1);
            }
            return Ok(Token {
                kind: TokenKind::ModuleEnd,
                span: self.span_from(start_line, start_col),
            });
        }
        if self.starts_with(b"===") {
            self.advance_ascii(3);
            return Err(LexError {
                message: "Unexpected '===' (module end requires at least four '=')".to_owned(),
                span: self.span_from(start_line, start_col),
            });
        }

        if first == b'<'
            && let Some(step) = self.try_lex_proof_step(start_line, start_col)?
        {
            return Ok(step);
        }

        if first == b'(' {
            for (pat, sym) in [
                (b"(+)" as &[u8], "\\oplus"),
                (b"(-)", "\\ominus"),
                (b"(.)", "\\odot"),
                (b"(/)", "\\oslash"),
                (b"(\\X)", "\\otimes"),
            ] {
                if self.starts_with(pat) {
                    self.advance_ascii(pat.len());
                    return Ok(Token {
                        kind: TokenKind::UserInfixOp(sym),
                        span: self.span_from(start_line, start_col),
                    });
                }
            }
        }

        for (pat, kind) in MULTI_CHAR_TOKENS {
            if self.starts_with(pat) {
                self.advance_ascii(pat.len());
                return Ok(Token {
                    kind: kind.clone(),
                    span: self.span_from(start_line, start_col),
                });
            }
        }

        self.advance_ascii(1);
        let kind = match first {
            b'=' => TokenKind::Eq,
            b'#' => TokenKind::Neq,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            b'~' => TokenKind::Not,
            b'\'' => TokenKind::Prime,
            b'!' => TokenKind::Bang,
            b'@' => TokenKind::At,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::UserInfixOp("/"),
            b'%' => TokenKind::Percent,
            b'^' => TokenKind::Caret,
            b'|' => TokenKind::UserInfixOp("|"),
            b'&' => TokenKind::UserInfixOp("&"),
            b'$' => TokenKind::UserInfixOp("$"),
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b'.' => TokenKind::Dot,
            other => {
                let ch = char::from(other);
                return Err(LexError {
                    message: format!("Unexpected character '{ch}'"),
                    span: self.span_from(start_line, start_col),
                });
            }
        };
        Ok(Token {
            kind,
            span: self.span_from(start_line, start_col),
        })
    }

    fn try_lex_proof_step(
        &mut self,
        start_line: u32,
        start_col: u32,
    ) -> Result<Option<Token>, LexError> {
        let p = self.pos + 1;
        let Some(&next) = self.bytes.get(p) else {
            return Ok(None);
        };
        if next == b'*' || next == b'+' {
            if self.bytes.get(p + 1).copied() != Some(b'>') {
                return Ok(None);
            }
            let kind = if next == b'*' {
                ProofStepKind::Star
            } else {
                ProofStepKind::Plus
            };
            let mut end = p + 2;
            if self
                .bytes
                .get(end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                while self
                    .bytes
                    .get(end)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
                {
                    end += 1;
                }
                self.advance_ascii(end - self.pos);
                return Err(LexError {
                    message: "<*> and <+> cannot be used for a named step".to_owned(),
                    span: self.span_from(start_line, start_col),
                });
            }
            let has_dot = self.bytes.get(end).copied() == Some(b'.')
                && self.bytes.get(end + 1).copied() != Some(b'.');
            if has_dot {
                end += 1;
            }
            self.advance_ascii(end - self.pos);
            return Ok(Some(Token {
                kind: TokenKind::ProofStep(ProofStepToken {
                    kind,
                    name: None,
                    has_dot,
                }),
                span: self.span_from(start_line, start_col),
            }));
        }
        if !next.is_ascii_digit() {
            return Ok(None);
        }
        let mut q = p;
        while self.bytes.get(q).is_some_and(u8::is_ascii_digit) {
            q += 1;
        }
        if self.bytes.get(q).copied() != Some(b'>') {
            return Ok(None);
        }
        let level = self.src[p..q].parse::<u32>().map_err(|_| LexError {
            message: format!("Proof step level out of range: {}", &self.src[p..q]),
            span: self.span_from(start_line, start_col),
        })?;
        let mut end = q + 1;
        let name_start = end;
        while self
            .bytes
            .get(end)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
        {
            end += 1;
        }
        let name = if end > name_start {
            Some(self.src[name_start..end].to_owned())
        } else {
            None
        };
        let has_dot = self.bytes.get(end).copied() == Some(b'.')
            && self.bytes.get(end + 1).copied() != Some(b'.');
        if has_dot {
            end += 1;
        }
        self.advance_ascii(end - self.pos);
        Ok(Some(Token {
            kind: TokenKind::ProofStep(ProofStepToken {
                kind: ProofStepKind::Level(level),
                name,
                has_dot,
            }),
            span: self.span_from(start_line, start_col),
        }))
    }
}

fn find_module_header_start(src: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i + 4 <= len {
        if bytes[i..].starts_with(b"----") && (i == 0 || bytes[i - 1] != b'-') {
            let mut j = i + 4;
            while j < len && bytes[j] == b'-' {
                j += 1;
            }
            while j < len && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            if bytes[j..].starts_with(b"MODULE") {
                let after = j + 6;
                if after == len || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_') {
                    return Some(i);
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    None
}

fn parse_radix_literal(word: &str) -> Option<i64> {
    let mut chars = word.chars();
    let prefix = chars.next()?;
    let rest: String = chars.collect();
    if rest.is_empty() {
        return None;
    }
    match prefix {
        'b' | 'B' => i64::from_str_radix(&rest, 2).ok(),
        'o' | 'O' => i64::from_str_radix(&rest, 8).ok(),
        'h' | 'H' => i64::from_str_radix(&rest, 16).ok(),
        _ => None,
    }
}

const MULTI_CHAR_TOKENS: &[(&[u8], TokenKind)] = &[
    (b"-+->", TokenKind::WhilePlus),
    (b"<=>", TokenKind::Iff),
    (b"|->", TokenKind::MapsTo),
    (b">>_", TokenKind::RAngleUnder),
    (b"::=", TokenKind::UserInfixOp("::=")),
    (b"...", TokenKind::UserInfixOp("...")),
    (b"==", TokenKind::EqEq),
    (b"=>", TokenKind::Implies),
    (b"=<", TokenKind::Le),
    (b"<=", TokenKind::Le),
    (b"<-", TokenKind::LeftArrow),
    (b"<<", TokenKind::LAngle),
    (b"<>", TokenKind::Diamond),
    (b"<:", TokenKind::UserInfixOp("<:")),
    (b">=", TokenKind::Ge),
    (b">>", TokenKind::RAngle),
    (b"/\\", TokenKind::Land),
    (b"/=", TokenKind::Neq),
    (b"..", TokenKind::DotDot),
    (b"->", TokenKind::Arrow),
    (b":=", TokenKind::UserInfixOp(":=")),
    (b":>", TokenKind::ColonGt),
    (b"@@", TokenKind::AtAt),
    (b"~>", TokenKind::LeadsTo),
    (b"[]", TokenKind::Box),
    (b"]_", TokenKind::RBracketUnder),
    (b"^+", TokenKind::UserPostfixOp("^+")),
    (b"^*", TokenKind::UserPostfixOp("^*")),
    (b"^#", TokenKind::UserPostfixOp("^#")),
    (b"++", TokenKind::UserInfixOp("++")),
    (b"--", TokenKind::UserInfixOp("--")),
    (b"**", TokenKind::UserInfixOp("**")),
    (b"//", TokenKind::UserInfixOp("//")),
    (b"^^", TokenKind::UserInfixOp("^^")),
    (b"%%", TokenKind::UserInfixOp("%%")),
    (b"&&", TokenKind::UserInfixOp("&&")),
    (b"||", TokenKind::UserInfixOp("||")),
    (b"|-", TokenKind::UserInfixOp("|-")),
    (b"|=", TokenKind::UserInfixOp("|=")),
    (b"-|", TokenKind::UserInfixOp("-|")),
    (b"=|", TokenKind::UserInfixOp("=|")),
    (b"!!", TokenKind::UserInfixOp("!!")),
    (b"??", TokenKind::UserInfixOp("??")),
    (b"##", TokenKind::UserInfixOp("##")),
    (b"$$", TokenKind::UserInfixOp("$$")),
];

/// Lexes a complete TLA+ source string into tokens ending with [`TokenKind::Eof`].
///
/// # Errors
///
/// Returns [`LexError`] on unterminated comments/strings or invalid tokens.
pub fn lex_tla(src: &str, module: ModuleId) -> Result<Vec<Token>, LexError> {
    let mut lexer = Lexer::new(src, module);
    if let Some(start) = find_module_header_start(src) {
        while lexer.pos < start {
            if lexer.advance_char().is_none() {
                break;
            }
        }
    }
    let mut tokens = Vec::new();
    let mut module_depth = 0usize;
    let mut prev_was_dash_divider = false;
    loop {
        let tok = lexer.next_token()?;
        if prev_was_dash_divider && matches!(tok.kind, TokenKind::Module) {
            module_depth += 1;
        }
        prev_was_dash_divider = matches!(tok.kind, TokenKind::DashDivider);
        let mut done = matches!(tok.kind, TokenKind::Eof);
        if matches!(tok.kind, TokenKind::ModuleEnd) {
            module_depth = module_depth.saturating_sub(1);
            if module_depth == 0 {
                done = true;
            }
        }
        tokens.push(tok);
        if done {
            if !matches!(tokens.last().map(|t| &t.kind), Some(TokenKind::Eof)) {
                let eof_span = tokens.last().map_or_else(Span::default, |t| {
                    Span::new(
                        module,
                        t.span.end_line,
                        t.span.end_col,
                        t.span.end_line,
                        t.span.end_col,
                    )
                });
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span: eof_span,
                });
            }
            break;
        }
    }
    Ok(tokens)
}
