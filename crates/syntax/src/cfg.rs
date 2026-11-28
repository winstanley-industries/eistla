//! TLC `.cfg` configuration lexer and parser.

use std::fmt;

use eistla_ir::{CfgFile, CfgValue, ConstBinding};

/// Error returned while parsing a TLC `.cfg` configuration file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfgParseError {
    pub line: u32,
    pub col: u32,
    pub message: String,
}

impl fmt::Display for CfgParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Config parse error at line {}, col {}: {}",
            self.line, self.col, self.message
        )
    }
}

impl std::error::Error for CfgParseError {}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CfgTokKind {
    Ident(String),
    Int(i64),
    Str(String),
    Eq,
    LeftArrow,
    MapsTo,
    LBrace,
    RBrace,
    LAngle,
    RAngle,
    LBracket,
    RBracket,
    Comma,
    Eof,
}

#[derive(Clone, Debug)]
struct CfgTok {
    kind: CfgTokKind,
    line: u32,
    col: u32,
}

struct CfgLexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> CfgLexer<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    fn advance_ascii(&mut self, count: usize) {
        for _ in 0..count {
            if let Some(b) = self.bytes.get(self.pos).copied() {
                self.pos += 1;
                if b == b'\n' {
                    self.line += 1;
                    self.col = 1;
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
        } else if ch != '\r' {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), CfgParseError> {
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
                let start_line = self.line;
                let start_col = self.col;
                self.advance_ascii(2);
                let mut depth: usize = 1;
                while depth > 0 {
                    if self.pos >= self.bytes.len() {
                        return Err(CfgParseError {
                            line: start_line,
                            col: start_col,
                            message: "Unterminated block comment in .cfg".to_owned(),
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
            } else {
                break;
            }
        }
        Ok(())
    }

    fn lex_string(&mut self, line: u32, col: u32) -> Result<CfgTok, CfgParseError> {
        self.advance_ascii(1);
        let mut out = String::new();
        loop {
            let Some(ch) = self.advance_char() else {
                return Err(CfgParseError {
                    line,
                    col,
                    message: "Unterminated string literal in .cfg".to_owned(),
                });
            };
            match ch {
                '"' => {
                    return Ok(CfgTok {
                        kind: CfgTokKind::Str(out),
                        line,
                        col,
                    });
                }
                '\n' => {
                    return Err(CfgParseError {
                        line,
                        col,
                        message: "Newline inside string literal in .cfg".to_owned(),
                    });
                }
                '\\' => {
                    let Some(esc) = self.advance_char() else {
                        return Err(CfgParseError {
                            line,
                            col,
                            message: "Unterminated escape in .cfg string literal".to_owned(),
                        });
                    };
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        other => {
                            return Err(CfgParseError {
                                line,
                                col,
                                message: format!("Unknown string escape '\\{other}' in .cfg"),
                            });
                        }
                    }
                }
                c => out.push(c),
            }
        }
    }

    fn lex_int(&mut self, line: u32, col: u32) -> Result<CfgTok, CfgParseError> {
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() {
                self.advance_ascii(1);
            } else {
                break;
            }
        }
        if let Some(b) = self.peek_byte()
            && (b.is_ascii_alphabetic() || b == b'_')
        {
            return Err(CfgParseError {
                line,
                col,
                message: "Unexpected alphabetic character after integer literal in .cfg".to_owned(),
            });
        }
        let text = &self.src[start..self.pos];
        let val = text.parse::<i64>().map_err(|_| CfgParseError {
            line,
            col,
            message: format!("Integer literal out of range in .cfg: {text}"),
        })?;
        Ok(CfgTok {
            kind: CfgTokKind::Int(val),
            line,
            col,
        })
    }

    fn next_token(&mut self) -> Result<CfgTok, CfgParseError> {
        self.skip_ws_and_comments()?;
        let line = self.line;
        let col = self.col;
        let Some(b) = self.peek_byte() else {
            return Ok(CfgTok {
                kind: CfgTokKind::Eof,
                line,
                col,
            });
        };

        if b == b'"' {
            return self.lex_string(line, col);
        }
        if b.is_ascii_digit() {
            return self.lex_int(line, col);
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = self.pos;
            while let Some(ch) = self.peek_byte() {
                if ch.is_ascii_alphanumeric() || ch == b'_' {
                    self.advance_ascii(1);
                } else {
                    break;
                }
            }
            return Ok(CfgTok {
                kind: CfgTokKind::Ident(self.src[start..self.pos].to_owned()),
                line,
                col,
            });
        }

        let multi: &[(&[u8], CfgTokKind)] = &[
            (b"|->", CfgTokKind::MapsTo),
            (b"<-", CfgTokKind::LeftArrow),
            (b"<<", CfgTokKind::LAngle),
            (b">>", CfgTokKind::RAngle),
        ];
        for (pat, kind) in multi {
            if self.starts_with(pat) {
                self.advance_ascii(pat.len());
                return Ok(CfgTok {
                    kind: kind.clone(),
                    line,
                    col,
                });
            }
        }

        self.advance_ascii(1);
        let kind = match b {
            b'=' => CfgTokKind::Eq,
            b'{' => CfgTokKind::LBrace,
            b'}' => CfgTokKind::RBrace,
            b'[' => CfgTokKind::LBracket,
            b']' => CfgTokKind::RBracket,
            b',' => CfgTokKind::Comma,
            other => {
                let ch = char::from(other);
                return Err(CfgParseError {
                    line,
                    col,
                    message: format!("Unexpected character '{ch}' in .cfg"),
                });
            }
        };
        Ok(CfgTok { kind, line, col })
    }
}

fn tokenize_cfg(src: &str) -> Result<Vec<CfgTok>, CfgParseError> {
    let mut lexer = CfgLexer::new(src);
    let mut out = Vec::new();
    loop {
        let tok = lexer.next_token()?;
        let is_eof = matches!(tok.kind, CfgTokKind::Eof);
        out.push(tok);
        if is_eof {
            break;
        }
    }
    Ok(out)
}

fn is_section_keyword(s: &str) -> bool {
    matches!(
        s,
        "CONSTANT"
            | "CONSTANTS"
            | "INIT"
            | "NEXT"
            | "SPECIFICATION"
            | "INVARIANT"
            | "INVARIANTS"
            | "PROPERTY"
            | "PROPERTIES"
            | "SYMMETRY"
            | "CONSTRAINT"
            | "CONSTRAINTS"
            | "ACTION_CONSTRAINT"
            | "ACTION_CONSTRAINTS"
            | "VIEW"
            | "CHECK_DEADLOCK"
            | "ALIAS"
            | "POSTCONDITION"
    )
}

struct CfgParser<'a> {
    tokens: &'a [CfgTok],
    pos: usize,
}

impl<'a> CfgParser<'a> {
    const fn new(tokens: &'a [CfgTok]) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &'a CfgTok {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("cfg tokens end with Eof"))
    }

    fn bump(&mut self) -> &'a CfgTok {
        let tok = self.peek();
        if !matches!(tok.kind, CfgTokKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, msg: impl Into<String>) -> CfgParseError {
        let tok = self.peek();
        CfgParseError {
            line: tok.line,
            col: tok.col,
            message: msg.into(),
        }
    }

    fn peek_section_keyword(&self) -> Option<&'a str> {
        if let CfgTokKind::Ident(s) = &self.peek().kind
            && is_section_keyword(s)
        {
            return Some(s.as_str());
        }
        None
    }

    fn expect_name(&mut self, context: &str) -> Result<String, CfgParseError> {
        let tok = self.peek();
        if let CfgTokKind::Ident(name) = &tok.kind
            && !is_section_keyword(name)
        {
            let name = name.clone();
            self.bump();
            return Ok(name);
        }
        Err(self.err(format!("Expected identifier for {context}")))
    }

    fn parse_all(&mut self) -> Result<CfgFile, CfgParseError> {
        let mut cfg = CfgFile::default();
        while !matches!(self.peek().kind, CfgTokKind::Eof) {
            let Some(kw) = self.peek_section_keyword() else {
                return Err(self.err(format!(
                    "Expected .cfg directive keyword, found {:?}",
                    self.peek().kind
                )));
            };
            self.bump();
            match kw {
                "CONSTANT" | "CONSTANTS" => self.parse_constants(&mut cfg.constants)?,
                "INIT" => set_singleton(&mut cfg.init, self.expect_name("INIT")?, kw, self.peek())?,
                "NEXT" => set_singleton(&mut cfg.next, self.expect_name("NEXT")?, kw, self.peek())?,
                "SPECIFICATION" => set_singleton(
                    &mut cfg.specification,
                    self.expect_name("SPECIFICATION")?,
                    kw,
                    self.peek(),
                )?,
                "INVARIANT" | "INVARIANTS" => self.collect_names(&mut cfg.invariants)?,
                "PROPERTY" | "PROPERTIES" => self.collect_names(&mut cfg.properties)?,
                "SYMMETRY" => set_singleton(
                    &mut cfg.symmetry,
                    self.expect_name("SYMMETRY")?,
                    kw,
                    self.peek(),
                )?,
                "CONSTRAINT" | "CONSTRAINTS" => self.collect_names(&mut cfg.constraints)?,
                "ACTION_CONSTRAINT" | "ACTION_CONSTRAINTS" => {
                    self.collect_names(&mut cfg.action_constraints)?;
                }
                "VIEW" => set_singleton(&mut cfg.view, self.expect_name("VIEW")?, kw, self.peek())?,
                "CHECK_DEADLOCK" => {
                    let b = self.parse_bool_directive()?;
                    set_singleton(&mut cfg.check_deadlock, b, kw, self.peek())?;
                }
                "ALIAS" => {
                    set_singleton(&mut cfg.alias, self.expect_name("ALIAS")?, kw, self.peek())?;
                }
                "POSTCONDITION" => set_singleton(
                    &mut cfg.postcondition,
                    self.expect_name("POSTCONDITION")?,
                    kw,
                    self.peek(),
                )?,
                other => return Err(self.err(format!("Unsupported .cfg directive '{other}'"))),
            }
        }
        Ok(cfg)
    }

    fn parse_bool_directive(&mut self) -> Result<bool, CfgParseError> {
        let tok = self.peek();
        match &tok.kind {
            CfgTokKind::Ident(s) if s == "TRUE" => {
                self.bump();
                Ok(true)
            }
            CfgTokKind::Ident(s) if s == "FALSE" => {
                self.bump();
                Ok(false)
            }
            _ => Err(self.err("Expected TRUE or FALSE after CHECK_DEADLOCK")),
        }
    }

    fn collect_names(&mut self, dest: &mut Vec<String>) -> Result<(), CfgParseError> {
        while !matches!(self.peek().kind, CfgTokKind::Eof) && self.peek_section_keyword().is_none()
        {
            dest.push(self.expect_name("directive item")?);
        }
        Ok(())
    }

    fn parse_constants(&mut self, dest: &mut Vec<ConstBinding>) -> Result<(), CfgParseError> {
        while !matches!(self.peek().kind, CfgTokKind::Eof) && self.peek_section_keyword().is_none()
        {
            let line = self.peek().line;
            let lhs = self.expect_name("CONSTANT name")?;
            match self.peek().kind {
                CfgTokKind::Eq => {
                    self.bump();
                    let value = self.parse_value()?;
                    dest.push(ConstBinding::Assign { lhs, value, line });
                }
                CfgTokKind::LeftArrow => {
                    self.bump();
                    let rhs = self.expect_name("CONSTANT substitution target")?;
                    dest.push(ConstBinding::Substitute { lhs, rhs, line });
                }
                _ => {
                    return Err(self.err(format!(
                        "Expected '=' or '<-' after CONSTANT '{lhs}', found {:?}",
                        self.peek().kind
                    )));
                }
            }
        }
        Ok(())
    }

    fn parse_value(&mut self) -> Result<CfgValue, CfgParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            CfgTokKind::Int(n) => {
                self.bump();
                Ok(CfgValue::Int(n))
            }
            CfgTokKind::Str(s) => {
                self.bump();
                Ok(CfgValue::Str(s))
            }
            CfgTokKind::Ident(name) => {
                if is_section_keyword(&name) {
                    return Err(self.err(format!("Missing value before '{name}'")));
                }
                self.bump();
                if name == "TRUE" {
                    Ok(CfgValue::Bool(true))
                } else if name == "FALSE" {
                    Ok(CfgValue::Bool(false))
                } else {
                    Ok(CfgValue::ModelValue(name))
                }
            }
            CfgTokKind::LBrace => {
                self.bump();
                let items = self.parse_comma_values(&CfgTokKind::RBrace)?;
                self.expect_tok(&CfgTokKind::RBrace)?;
                Ok(CfgValue::Set(items))
            }
            CfgTokKind::LAngle => {
                self.bump();
                let items = self.parse_comma_values(&CfgTokKind::RAngle)?;
                self.expect_tok(&CfgTokKind::RAngle)?;
                Ok(CfgValue::Tuple(items))
            }
            CfgTokKind::LBracket => {
                self.bump();
                let mut fields = Vec::new();
                if !matches!(self.peek().kind, CfgTokKind::RBracket) {
                    loop {
                        let key = self.expect_name("record field")?;
                        self.expect_tok(&CfgTokKind::MapsTo)?;
                        let val = self.parse_value()?;
                        fields.push((key, val));
                        if matches!(self.peek().kind, CfgTokKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect_tok(&CfgTokKind::RBracket)?;
                Ok(CfgValue::Record(fields))
            }
            _ => Err(self.err(format!("Unexpected token {:?} in .cfg value", tok.kind))),
        }
    }

    fn parse_comma_values(&mut self, closing: &CfgTokKind) -> Result<Vec<CfgValue>, CfgParseError> {
        let mut items = Vec::new();
        if &self.peek().kind == closing {
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            if matches!(self.peek().kind, CfgTokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(items)
    }

    fn expect_tok(&mut self, expected: &CfgTokKind) -> Result<(), CfgParseError> {
        if &self.peek().kind == expected {
            self.bump();
            Ok(())
        } else {
            Err(self.err(format!(
                "Expected {expected:?} in .cfg, found {:?}",
                self.peek().kind
            )))
        }
    }
}

fn set_singleton<T>(
    slot: &mut Option<T>,
    val: T,
    kw: &str,
    tok: &CfgTok,
) -> Result<(), CfgParseError> {
    if slot.is_some() {
        return Err(CfgParseError {
            line: tok.line,
            col: tok.col,
            message: format!("Duplicate {kw} directive in .cfg"),
        });
    }
    *slot = Some(val);
    Ok(())
}

/// Parses a TLC `.cfg` configuration file into [`CfgFile`].
///
/// # Errors
///
/// Returns [`CfgParseError`] on malformed comments, strings, directives, or values.
pub fn parse_cfg(src: &str) -> Result<CfgFile, CfgParseError> {
    let tokens = tokenize_cfg(src)?;
    let mut parser = CfgParser::new(&tokens);
    parser.parse_all()
}
