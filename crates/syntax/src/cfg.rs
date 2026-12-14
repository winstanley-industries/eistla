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
    UInt(u64),
    Str(String),
    Op(String),
    Eq,
    LeftArrow,
    MapsTo,
    Bang,
    LBrace,
    RBrace,
    LAngle,
    RAngle,
    LBracket,
    RBracket,
    LParen,
    RParen,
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
            while let Some(c) = self.peek_byte() {
                if c.is_ascii_alphanumeric() || c == b'_' {
                    self.advance_ascii(1);
                } else {
                    break;
                }
            }
            let text = &self.src[start..self.pos];
            if text.bytes().any(|c| c.is_ascii_alphabetic()) {
                return Ok(CfgTok {
                    kind: CfgTokKind::Ident(text.to_owned()),
                    line,
                    col,
                });
            }
            return Err(CfgParseError {
                line,
                col,
                message: "Unexpected underscore immediately after integer literal in .cfg"
                    .to_owned(),
            });
        }
        let text = &self.src[start..self.pos];
        let val = text.parse::<u64>().map_err(|_| CfgParseError {
            line,
            col,
            message: format!("Integer literal out of range in .cfg: {text}"),
        })?;
        if val > i64::MIN.unsigned_abs() {
            return Err(CfgParseError {
                line,
                col,
                message: format!("Integer literal out of range in .cfg: {text}"),
            });
        }
        Ok(CfgTok {
            kind: CfgTokKind::UInt(val),
            line,
            col,
        })
    }

    fn lex_backslash(&mut self, line: u32, col: u32) -> Result<CfgTok, CfgParseError> {
        self.advance_ascii(1); // '\'
        if self.peek_byte() == Some(b'/') {
            self.advance_ascii(1);
            return Ok(CfgTok {
                kind: CfgTokKind::Op("\\/".to_owned()),
                line,
                col,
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
            return Ok(CfgTok {
                kind: CfgTokKind::Op("\\".to_owned()),
                line,
                col,
            });
        }
        let word = &self.src[word_start..self.pos];
        if !matches!(
            word,
            "div"
                | "o"
                | "circ"
                | "leq"
                | "geq"
                | "neq"
                | "in"
                | "notin"
                | "subseteq"
                | "cup"
                | "union"
                | "cap"
                | "intersect"
                | "X"
                | "times"
                | "land"
                | "lor"
                | "lnot"
                | "neg"
                | "equiv"
                | "oplus"
                | "ominus"
                | "otimes"
                | "oslash"
                | "odot"
                | "subset"
                | "supset"
                | "supseteq"
                | "bigcirc"
                | "prec"
                | "preceq"
                | "succ"
                | "succeq"
                | "ll"
                | "gg"
                | "sqcap"
                | "sqcup"
                | "sqsubset"
                | "sqsubseteq"
                | "sqsupset"
                | "sqsupseteq"
                | "sim"
                | "simeq"
                | "asymp"
                | "approx"
                | "cong"
                | "doteq"
                | "propto"
                | "star"
                | "bullet"
                | "wr"
                | "uplus"
        ) {
            return Err(CfgParseError {
                line,
                col,
                message: format!("Unknown backslash operator '\\{word}' in .cfg"),
            });
        }
        Ok(CfgTok {
            kind: CfgTokKind::Op(format!("\\{word}")),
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
        if b == b'\\' {
            return self.lex_backslash(line, col);
        }
        self.lex_symbol(line, col, b)
    }

    fn lex_symbol(&mut self, line: u32, col: u32, b: u8) -> Result<CfgTok, CfgParseError> {
        const MULTI_OP: &[(&[u8], &str)] = &[
            (b"(\\X)", "(\\X)"),
            (b"(+)", "(+)"),
            (b"(-)", "(-)"),
            (b"(.)", "(.)"),
            (b"(/)", "(/)"),
            (b"<=>", "<=>"),
            (b"::=", "::="),
            (b"...", "..."),
            (b"=>", "=>"),
            (b"=<", "=<"),
            (b"<=", "<="),
            (b"<:", "<:"),
            (b"<>", "<>"),
            (b">=", ">="),
            (b"/\\", "/\\"),
            (b"/=", "/="),
            (b"..", ".."),
            (b":=", ":="),
            (b":>", ":>"),
            (b"@@", "@@"),
            (b"~>", "~>"),
            (b"-.", "-."),
            (b"^+", "^+"),
            (b"^*", "^*"),
            (b"^#", "^#"),
            (b"++", "++"),
            (b"--", "--"),
            (b"**", "**"),
            (b"//", "//"),
            (b"^^", "^^"),
            (b"%%", "%%"),
            (b"&&", "&&"),
            (b"||", "||"),
            (b"|-", "|-"),
            (b"|=", "|="),
            (b"-|", "-|"),
            (b"=|", "=|"),
            (b"!!", "!!"),
            (b"??", "??"),
            (b"##", "##"),
            (b"$$", "$$"),
        ];
        for (pat, kind) in [
            (&b"|->"[..], CfgTokKind::MapsTo),
            (&b"<-"[..], CfgTokKind::LeftArrow),
            (&b"<<"[..], CfgTokKind::LAngle),
            (&b">>"[..], CfgTokKind::RAngle),
        ] {
            if self.starts_with(pat) {
                self.advance_ascii(pat.len());
                return Ok(CfgTok { kind, line, col });
            }
        }
        for &(pat, op) in MULTI_OP {
            if self.starts_with(pat) {
                self.advance_ascii(pat.len());
                return Ok(CfgTok {
                    kind: CfgTokKind::Op(op.to_owned()),
                    line,
                    col,
                });
            }
        }

        self.advance_ascii(1);
        let kind = match b {
            b'=' => CfgTokKind::Eq,
            b'!' => CfgTokKind::Bang,
            b'{' => CfgTokKind::LBrace,
            b'}' => CfgTokKind::RBrace,
            b'[' => CfgTokKind::LBracket,
            b']' => CfgTokKind::RBracket,
            b'(' => CfgTokKind::LParen,
            b')' => CfgTokKind::RParen,
            b',' => CfgTokKind::Comma,
            b'+' => CfgTokKind::Op("+".to_owned()),
            b'-' => CfgTokKind::Op("-".to_owned()),
            b'*' => CfgTokKind::Op("*".to_owned()),
            b'/' => CfgTokKind::Op("/".to_owned()),
            b'%' => CfgTokKind::Op("%".to_owned()),
            b'^' => CfgTokKind::Op("^".to_owned()),
            b'<' => CfgTokKind::Op("<".to_owned()),
            b'>' => CfgTokKind::Op(">".to_owned()),
            b'#' => CfgTokKind::Op("#".to_owned()),
            b'~' => CfgTokKind::Op("~".to_owned()),
            b'|' => CfgTokKind::Op("|".to_owned()),
            b'&' => CfgTokKind::Op("&".to_owned()),
            b'$' => CfgTokKind::Op("$".to_owned()),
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
            | "TYPE"
            | "TYPE_CONSTRAINT"
            | "TERMINAL"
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

    fn peek_n(&self, offset: usize) -> &'a CfgTok {
        self.tokens
            .get(self.pos + offset)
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
                "TYPE" => set_singleton(
                    &mut cfg.type_name,
                    self.expect_name("TYPE")?,
                    kw,
                    self.peek(),
                )?,
                "TYPE_CONSTRAINT" => set_singleton(
                    &mut cfg.type_constraint,
                    self.expect_name("TYPE_CONSTRAINT")?,
                    kw,
                    self.peek(),
                )?,
                "TERMINAL" => set_singleton(
                    &mut cfg.terminal,
                    self.expect_name("TERMINAL")?,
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

    fn parse_const_lhs(&mut self) -> Result<String, CfgParseError> {
        match &self.peek().kind {
            CfgTokKind::Ident(name) if !is_section_keyword(name) => {
                let mut full = name.clone();
                self.bump();
                while matches!(self.peek().kind, CfgTokKind::Bang) {
                    self.bump();
                    match &self.peek().kind {
                        CfgTokKind::Ident(seg) if !is_section_keyword(seg) => {
                            full.push('!');
                            full.push_str(seg);
                            self.bump();
                        }
                        CfgTokKind::Op(op) => {
                            full.push('!');
                            full.push_str(op);
                            self.bump();
                            break;
                        }
                        _ => {
                            return Err(self.err(format!(
                                "Expected identifier or operator after '!' in '{full}!'"
                            )));
                        }
                    }
                }
                Ok(full)
            }
            CfgTokKind::Op(op) => {
                let op = op.clone();
                self.bump();
                Ok(op)
            }
            CfgTokKind::Eq if matches!(self.peek_n(1).kind, CfgTokKind::LeftArrow) => {
                self.bump();
                Ok("=".to_owned())
            }
            _ => Err(self.err("Expected identifier or operator for CONSTANT name")),
        }
    }

    fn parse_const_rhs(&mut self) -> Result<(String, Option<String>), CfgParseError> {
        let target_module = if matches!(self.peek().kind, CfgTokKind::LBracket) {
            self.bump();
            let mod_name = self.expect_name("module name in '[Mod] Repl'")?;
            self.expect_tok(&CfgTokKind::RBracket)?;
            Some(mod_name)
        } else {
            None
        };
        let rhs = match &self.peek().kind {
            CfgTokKind::Ident(name) if !is_section_keyword(name) => {
                let s = name.clone();
                self.bump();
                s
            }
            CfgTokKind::Op(op) => {
                let s = op.clone();
                self.bump();
                s
            }
            _ => {
                return Err(
                    self.err("Expected identifier or operator for CONSTANT substitution target")
                );
            }
        };
        if matches!(self.peek().kind, CfgTokKind::Bang) {
            return Err(self
                .err("Module-qualified name ('M!Op') is not allowed on right-hand side of '<-'"));
        }
        Ok((rhs, target_module))
    }

    fn parse_constants(&mut self, dest: &mut Vec<ConstBinding>) -> Result<(), CfgParseError> {
        while !matches!(self.peek().kind, CfgTokKind::Eof) && self.peek_section_keyword().is_none()
        {
            let line = self.peek().line;
            let lhs = self.parse_const_lhs()?;
            if matches!(self.peek().kind, CfgTokKind::LParen) {
                self.bump();
                let args = self.parse_comma_values(&CfgTokKind::RParen)?;
                self.expect_tok(&CfgTokKind::RParen)?;
                if args.is_empty() {
                    return Err(self.err(format!(
                        "Expected at least one argument in parameterized CONSTANT '{lhs}()'"
                    )));
                }
                match self.peek().kind {
                    CfgTokKind::Eq => {
                        self.bump();
                        let value = self.parse_value()?;
                        dest.push(ConstBinding::ParamAssign {
                            lhs,
                            args,
                            value,
                            line,
                        });
                    }
                    CfgTokKind::LeftArrow => {
                        return Err(self.err(format!(
                            "Parameterized CONSTANT '{lhs}(...)' must use '=', not '<-'"
                        )));
                    }
                    _ => {
                        return Err(self.err(format!(
                            "Expected '=' after CONSTANT '{lhs}(...)', found {:?}",
                            self.peek().kind
                        )));
                    }
                }
                continue;
            }
            match self.peek().kind {
                CfgTokKind::Eq => {
                    self.bump();
                    if matches!(self.peek().kind, CfgTokKind::LBracket)
                        && matches!(&self.peek_n(1).kind, CfgTokKind::Ident(m) if !is_section_keyword(m))
                        && matches!(self.peek_n(2).kind, CfgTokKind::RBracket)
                    {
                        self.bump();
                        let module = self.expect_name("module name in '= [Mod] Val'")?;
                        self.expect_tok(&CfgTokKind::RBracket)?;
                        let value = self.parse_value()?;
                        dest.push(ConstBinding::ModAssign {
                            lhs,
                            module,
                            value,
                            line,
                        });
                    } else {
                        let value = self.parse_value()?;
                        dest.push(ConstBinding::Assign { lhs, value, line });
                    }
                }
                CfgTokKind::LeftArrow => {
                    self.bump();
                    let (rhs, target_module) = self.parse_const_rhs()?;
                    if let Some(module) = target_module {
                        dest.push(ConstBinding::ModSubstitute {
                            lhs,
                            module,
                            rhs,
                            line,
                        });
                    } else {
                        dest.push(ConstBinding::Substitute { lhs, rhs, line });
                    }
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
            CfgTokKind::UInt(n) => {
                self.bump();
                let signed = i64::try_from(n).map_err(|_| CfgParseError {
                    line: tok.line,
                    col: tok.col,
                    message: format!("Integer literal out of range in .cfg: {n}"),
                })?;
                Ok(CfgValue::Int(signed))
            }
            CfgTokKind::Op(ref op) if op == "-" => {
                self.bump();
                let next = self.peek().clone();
                let CfgTokKind::UInt(n) = next.kind else {
                    return Err(self.err(format!(
                        "Expected integer literal after '-' in .cfg value, found {:?}",
                        next.kind
                    )));
                };
                self.bump();
                let signed = if n == i64::MIN.unsigned_abs() {
                    i64::MIN
                } else {
                    let pos = i64::try_from(n).map_err(|_| CfgParseError {
                        line: next.line,
                        col: next.col,
                        message: format!("Integer literal out of range in .cfg: -{n}"),
                    })?;
                    -pos
                };
                Ok(CfgValue::Int(signed))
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

/// Strips TLA+ `(* ... *)` block comments (preserving `comment_depth` across lines)
/// and `\*` line comments from a single line, returning `(active_text, first_active_byte)`.
fn strip_tla_line_comments(line: &str, comment_depth: &mut usize) -> (String, usize) {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut in_string = false;
    let mut first_active: Option<usize> = None;
    while i < len {
        if *comment_depth > 0 {
            if i + 1 < len && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                *comment_depth += 1;
                i += 2;
            } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b')' {
                *comment_depth -= 1;
                out.push(' ');
                i += 2;
            } else {
                let ch = line[i..].chars().next().expect("valid utf8");
                i += ch.len_utf8();
            }
            continue;
        }
        if in_string {
            let ch = line[i..].chars().next().expect("valid utf8");
            out.push(ch);
            if ch == '\\' && i + 1 < len {
                let next_ch = line[i + 1..].chars().next().expect("valid utf8");
                out.push(next_ch);
                i += 1 + next_ch.len_utf8();
            } else {
                if ch == '"' {
                    in_string = false;
                }
                i += ch.len_utf8();
            }
            continue;
        }
        if bytes[i] == b'"' {
            if first_active.is_none() {
                first_active = Some(i);
            }
            in_string = true;
            out.push('"');
            i += 1;
        } else if i + 1 < len && bytes[i] == b'(' && bytes[i + 1] == b'*' {
            *comment_depth += 1;
            i += 2;
        } else if i + 1 < len && bytes[i] == b'\\' && bytes[i + 1] == b'*' {
            break;
        } else {
            let ch = line[i..].chars().next().expect("valid utf8");
            if !ch.is_whitespace() && first_active.is_none() {
                first_active = Some(i);
            }
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    (out, first_active.unwrap_or(len))
}

fn parse_framed_header<'a>(trimmed: &'a str, keyword: &str) -> Option<&'a str> {
    let start_dashes = trimmed.bytes().take_while(|&b| b == b'-').count();
    if start_dashes < 4 {
        return None;
    }
    let end_dashes = trimmed.bytes().rev().take_while(|&b| b == b'-').count();
    if end_dashes < 4 || start_dashes + end_dashes > trimmed.len() {
        return None;
    }
    let inner = trimmed[start_dashes..trimmed.len() - end_dashes].trim();
    let after_kw = inner.strip_prefix(keyword)?;
    if !after_kw.is_empty() && !after_kw.starts_with(char::is_whitespace) {
        return None;
    }
    let name = after_kw.trim();
    if !name.is_empty() && name.chars().any(char::is_whitespace) {
        return None;
    }
    Some(name)
}

fn is_equals_footer(trimmed: &str) -> bool {
    trimmed.len() >= 4 && trimmed.bytes().all(|b| b == b'=')
}

/// Extracts an embedded `---- CONFIG <Name> ---- ... ====` block from a `.tla` source file,
/// preserving leading newlines so `.cfg` parse errors report original `.tla` line numbers.
///
/// Returns `Ok(None)` if no embedded `CONFIG` block is present.
///
/// # Errors
///
/// Returns [`CfgParseError`] if a `---- CONFIG ... ----` header is missing its closing `====`.
pub fn extract_embedded_cfg(src: &str) -> Result<Option<String>, CfgParseError> {
    extract_embedded_cfg_for(src, None)
}

/// Extracts an embedded `---- CONFIG <Name> ---- ... ====` block from a `.tla` source file,
/// preferring a block whose `<Name>` matches `preferred_name` if multiple blocks exist.
///
/// # Errors
///
/// Returns [`CfgParseError`] if a `---- CONFIG ... ----` header is missing its closing `====`.
pub fn extract_embedded_cfg_for(
    src: &str,
    preferred_name: Option<&str>,
) -> Result<Option<String>, CfgParseError> {
    let mut comment_depth = 0usize;
    let mut module_depth = 0usize;
    let mut active_config: Option<(usize, String, Vec<&str>)> = None;
    let mut blocks: Vec<(String, String)> = Vec::new();

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let was_in_comment = comment_depth > 0;
        let (active, first_active) = strip_tla_line_comments(line, &mut comment_depth);
        let trimmed = active.trim();

        if let Some((start_line, ref name, ref mut body_lines)) = active_config {
            if is_equals_footer(trimmed) {
                if was_in_comment && first_active > 0 {
                    body_lines.push(&line[..first_active]);
                }
                let mut extracted = "\n".repeat(start_line);
                extracted.push_str(&body_lines.join("\n"));
                if !extracted.ends_with('\n') {
                    extracted.push('\n');
                }
                blocks.push((name.clone(), extracted));
                active_config = None;
            } else {
                body_lines.push(line);
            }
            continue;
        }

        if trimmed.is_empty() {
            continue;
        }

        if parse_framed_header(trimmed, "MODULE").is_some() {
            module_depth += 1;
        } else if module_depth > 0 && is_equals_footer(trimmed) {
            module_depth -= 1;
        } else if module_depth == 0
            && let Some(cfg_name) = parse_framed_header(trimmed, "CONFIG")
        {
            active_config = Some((line_no, cfg_name.to_owned(), Vec::new()));
        }
    }

    if let Some((start_line, _, _)) = active_config {
        return Err(CfgParseError {
            line: u32::try_from(start_line).unwrap_or(u32::MAX),
            col: 1,
            message: "Unterminated CONFIG block (expected '====')".to_owned(),
        });
    }

    if blocks.is_empty() {
        return Ok(None);
    }
    if let Some(pref) = preferred_name
        && let Some((_, body)) = blocks.iter().find(|(n, _)| n == pref)
    {
        return Ok(Some(body.clone()));
    }
    Ok(blocks.into_iter().next().map(|(_, b)| b))
}
