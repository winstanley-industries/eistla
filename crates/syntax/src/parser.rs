//! Layout-sensitive recursive-descent + Pratt parser for TLA+ modules.

use std::fmt;

use eistla_ir::Span;

use crate::ast::{
    AssumeAst, BinOpAst, BinderAst, BinderPatAst, ConstDeclAst, ExceptStepAst, ExceptUpdateAst,
    Expr, InstanceDeclAst, LetDefAst, Module, ModuleItem, OpDefAst, OpParamAst, RecursiveDeclAst,
    UnaryOpAst, VarDeclAst,
};
use crate::lexer::{Token, TokenKind};

/// Syntax error produced while parsing a TLA+ module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Parse error at line {}, col {}: {}",
            self.span.start_line, self.span.start_col, self.message
        )
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JuncContext {
    is_or: bool,
    col: u32,
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    junc_stack: Vec<JuncContext>,
}

const BP_IMPLIES: (u8, u8) = (1, 2);
const BP_IFF_LEADS: (u8, u8) = (3, 4);
const BP_JUNC: (u8, u8) = (5, 6);
const PREFIX_NOT_BP: u8 = 7;
const BP_REL: (u8, u8) = (9, 10);
const BP_COMBINE: (u8, u8) = (11, 12);
const BP_MAPTO: (u8, u8) = (13, 14);
const BP_SET_BIN: (u8, u8) = (15, 16);
const BP_RANGE: (u8, u8) = (17, 18);
const BP_CROSS: (u8, u8) = (19, 20);
const BP_CONCAT: (u8, u8) = (21, 22);
const BP_ADD: (u8, u8) = (23, 24);
const PREFIX_NEG_BP: u8 = 25;
const BP_MUL: (u8, u8) = (26, 27);
const PREFIX_SET_BP: u8 = 28;
const BP_POW: (u8, u8) = (29, 30);
const PREFIX_TEMPORAL_BP: u8 = 31;
const POSTFIX_BP: u8 = 32;
const QUAL_BP: u8 = 34;

impl<'a> Parser<'a> {
    const fn new(tokens: &'a [Token]) -> Self {
        Self {
            tokens,
            pos: 0,
            junc_stack: Vec::new(),
        }
    }

    fn peek(&self) -> &'a Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("tokens must end with Eof"))
    }

    fn peek_n(&self, offset: usize) -> &'a Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("tokens must end with Eof"))
    }

    fn bump(&mut self) -> &'a Token {
        let tok = self.peek();
        if !matches!(tok.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        tok
    }

    fn err_here(&self, msg: impl Into<String>) -> ParseError {
        ParseError {
            message: msg.into(),
            span: self.peek().span,
        }
    }

    fn check_col_fence(&self) -> Result<(), ParseError> {
        if let Some(active) = self.junc_stack.last() {
            let tok = self.peek();
            if tok.span.start_col <= active.col {
                return Err(ParseError {
                    message: format!(
                        "Expected token indented past bullet column {}, found {:?}",
                        active.col, tok.kind
                    ),
                    span: tok.span,
                });
            }
        }
        Ok(())
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<&'a Token, ParseError> {
        self.check_col_fence()?;
        let tok = self.peek();
        if &tok.kind == expected {
            Ok(self.bump())
        } else {
            Err(ParseError {
                message: format!("Expected {expected:?}, found {:?}", tok.kind),
                span: tok.span,
            })
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), ParseError> {
        self.check_col_fence()?;
        let tok = self.peek();
        if let TokenKind::Ident(name) = &tok.kind {
            let span = tok.span;
            let name = name.clone();
            self.bump();
            Ok((name, span))
        } else {
            Err(ParseError {
                message: format!("Expected identifier, found {:?}", tok.kind),
                span: tok.span,
            })
        }
    }

    fn parse_module(&mut self) -> Result<Module, ParseError> {
        self.expect(&TokenKind::DashDivider)?;
        self.expect(&TokenKind::Module)?;
        let (name, header_span) = self.expect_ident()?;
        self.expect(&TokenKind::DashDivider)?;

        let mut extends = Vec::new();
        let mut seen_extends = false;
        while matches!(
            self.peek().kind,
            TokenKind::DashDivider | TokenKind::Extends
        ) {
            if matches!(self.peek().kind, TokenKind::DashDivider) {
                self.bump();
                continue;
            }
            if seen_extends {
                return Err(self.err_here(
                    "Duplicate `EXTENDS` clause; only one `EXTENDS` is allowed per module",
                ));
            }
            seen_extends = true;
            self.bump(); // EXTENDS
            loop {
                let (mod_name, _) = self.expect_ident()?;
                extends.push(mod_name);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
        }

        let mut items = Vec::new();
        let mut seen_non_extends = false;
        while !matches!(self.peek().kind, TokenKind::ModuleEnd | TokenKind::Eof) {
            if matches!(self.peek().kind, TokenKind::DashDivider) {
                self.bump();
                continue;
            }
            if matches!(self.peek().kind, TokenKind::Extends) {
                if seen_non_extends {
                    return Err(self.err_here("`EXTENDS` must precede module declarations"));
                }
                if seen_extends {
                    return Err(self.err_here(
                        "Duplicate `EXTENDS` clause; only one `EXTENDS` is allowed per module",
                    ));
                }
                seen_extends = true;
                self.bump();
                loop {
                    let (mod_name, _) = self.expect_ident()?;
                    extends.push(mod_name);
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                continue;
            }
            items.push(self.parse_module_item()?);
            seen_non_extends = true;
        }

        let end_tok = if matches!(self.peek().kind, TokenKind::ModuleEnd) {
            self.bump()
        } else {
            return Err(self.err_here("Expected '====' module end"));
        };
        let span = merge_spans(header_span, end_tok.span);
        Ok(Module {
            name,
            span,
            extends,
            items,
        })
    }

    fn parse_module_item(&mut self) -> Result<ModuleItem, ParseError> {
        let is_local = if matches!(self.peek().kind, TokenKind::Local) {
            self.bump();
            true
        } else {
            false
        };

        if !is_local {
            match self.peek().kind {
                TokenKind::Constant => return self.parse_constants(),
                TokenKind::Variable => return self.parse_variables(),
                TokenKind::Recursive => {
                    let (decls, span) = self.parse_recursive_decls()?;
                    return Ok(ModuleItem::Recursive(decls, span));
                }
                TokenKind::Assume => return self.parse_assume(),
                _ => {}
            }
        }

        if matches!(self.peek().kind, TokenKind::Instance) {
            let inst = self.parse_instance_rhs(is_local, None, Vec::new(), self.peek().span)?;
            return Ok(ModuleItem::Instance(inst));
        }

        let (name, params, start_span, is_infix) = self.parse_op_def_head()?;
        self.expect(&TokenKind::EqEq)?;

        if !is_infix && matches!(self.peek().kind, TokenKind::Instance) {
            let inst = self.parse_instance_rhs(is_local, Some(name), params, start_span)?;
            return Ok(ModuleItem::Instance(inst));
        }

        let body = self.parse_expr()?;
        let span = merge_spans(start_span, body.span());
        Ok(ModuleItem::OpDef(OpDefAst {
            is_local,
            name,
            params,
            body,
            span,
        }))
    }

    fn parse_op_def_head(&mut self) -> Result<(String, Vec<OpParamAst>, Span, bool), ParseError> {
        let (first_ident, start_span) = self.expect_ident()?;
        if let Some(op_name) = definable_infix_op_sym_name(&self.peek().kind) {
            self.bump();
            let (rhs_name, rhs_span) = self.expect_ident()?;
            let params = vec![
                OpParamAst {
                    name: first_ident,
                    arity: 0,
                    span: start_span,
                },
                OpParamAst {
                    name: rhs_name,
                    arity: 0,
                    span: rhs_span,
                },
            ];
            return Ok((op_name.to_owned(), params, start_span, true));
        }
        let params = if matches!(self.peek().kind, TokenKind::LParen) {
            self.parse_op_params()?
        } else {
            Vec::new()
        };
        Ok((first_ident, params, start_span, false))
    }

    fn parse_decl_name_and_arity(
        &mut self,
        decl_kind: &str,
    ) -> Result<(String, usize, Span), ParseError> {
        if matches!(self.peek().kind, TokenKind::Underscore) {
            let sp0 = self.bump().span;
            let Some(op_name) = definable_infix_op_sym_name(&self.peek().kind) else {
                return Err(self.err_here(format!(
                    "Expected definable infix operator symbol after `_` in {decl_kind} declaration"
                )));
            };
            self.bump();
            let end_us = self.expect(&TokenKind::Underscore)?;
            return Ok((op_name.to_owned(), 2usize, merge_spans(sp0, end_us.span)));
        }
        let (name, sp) = self.expect_ident()?;
        let (arity, item_end) = if matches!(self.peek().kind, TokenKind::LParen) {
            self.parse_underscore_arity()?
        } else {
            (0, sp)
        };
        Ok((name, arity, merge_spans(sp, item_end)))
    }

    fn parse_constants(&mut self) -> Result<ModuleItem, ParseError> {
        let start = self.bump().span;
        let mut decls = Vec::new();
        let mut end;
        loop {
            let (name, arity, sp) = self.parse_decl_name_and_arity("CONSTANT")?;
            end = sp;
            decls.push(ConstDeclAst {
                name,
                arity,
                span: sp,
            });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(ModuleItem::Constants(decls, merge_spans(start, end)))
    }

    fn parse_variables(&mut self) -> Result<ModuleItem, ParseError> {
        let start = self.bump().span;
        let mut decls = Vec::new();
        let mut end;
        loop {
            let (name, sp) = self.expect_ident()?;
            end = sp;
            decls.push(VarDeclAst { name, span: sp });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(ModuleItem::Variables(decls, merge_spans(start, end)))
    }

    fn parse_recursive_decls(&mut self) -> Result<(Vec<RecursiveDeclAst>, Span), ParseError> {
        let start = self.bump().span;
        let mut decls = Vec::new();
        let mut end;
        loop {
            let (name, arity, sp) = self.parse_decl_name_and_arity("RECURSIVE")?;
            end = sp;
            decls.push(RecursiveDeclAst {
                name,
                arity,
                span: sp,
            });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok((decls, merge_spans(start, end)))
    }

    fn parse_assume(&mut self) -> Result<ModuleItem, ParseError> {
        let start = self.bump().span;
        let name = if matches!(self.peek().kind, TokenKind::Ident(_))
            && matches!(self.peek_n(1).kind, TokenKind::EqEq)
        {
            let (n, _) = self.expect_ident()?;
            self.bump(); // ==
            Some(n)
        } else {
            None
        };
        let expr = self.parse_expr()?;
        let span = merge_spans(start, expr.span());
        Ok(ModuleItem::Assume(AssumeAst { name, expr, span }))
    }

    fn parse_instance_rhs(
        &mut self,
        is_local: bool,
        alias: Option<String>,
        params: Vec<OpParamAst>,
        start_span: Span,
    ) -> Result<InstanceDeclAst, ParseError> {
        self.expect(&TokenKind::Instance)?;
        let (target_module, mut end_span) = self.expect_ident()?;
        let mut substitutions = Vec::new();
        if matches!(self.peek().kind, TokenKind::With) {
            self.bump();
            loop {
                let (lhs, lhs_span) = if matches!(self.peek().kind, TokenKind::Ident(_)) {
                    self.expect_ident()?
                } else if let Some(op_name) = definable_infix_op_sym_name(&self.peek().kind) {
                    let sp = self.bump().span;
                    (op_name.to_owned(), sp)
                } else {
                    self.expect_ident()?
                };
                self.expect(&TokenKind::LeftArrow)?;
                let rhs = self.parse_with_rhs()?;
                let sub_span = merge_spans(lhs_span, rhs.span());
                end_span = sub_span;
                substitutions.push((lhs, rhs, sub_span));
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        Ok(InstanceDeclAst {
            is_local,
            alias,
            params,
            target_module,
            substitutions,
            span: merge_spans(start_span, end_span),
        })
    }

    fn parse_underscore_arity(&mut self) -> Result<(usize, Span), ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut count = 0usize;
        if !matches!(self.peek().kind, TokenKind::RParen) {
            loop {
                self.expect(&TokenKind::Underscore)?;
                count += 1;
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        let close = self.expect(&TokenKind::RParen)?;
        Ok((count, close.span))
    }

    fn parse_op_params(&mut self) -> Result<Vec<OpParamAst>, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        loop {
            let (name, sp) = self.expect_ident()?;
            let (arity, end_sp) = if matches!(self.peek().kind, TokenKind::LParen) {
                self.parse_underscore_arity()?
            } else {
                (0, sp)
            };
            params.push(OpParamAst {
                name,
                arity,
                span: merge_spans(sp, end_sp),
            });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.check_col_fence()?;
        self.parse_expr_bp(0)
    }

    fn parse_junction_list(&mut self) -> Result<Expr, ParseError> {
        let first_tok = self.bump();
        let is_or = matches!(first_tok.kind, TokenKind::Lor);
        let col = first_tok.span.start_col;
        let start_span = first_tok.span;

        self.junc_stack.push(JuncContext { is_or, col });
        let mut items = Vec::new();
        let mut last_span = start_span;

        let res = (|| -> Result<(), ParseError> {
            loop {
                let expr = self.parse_expr()?;
                last_span = expr.span();
                items.push(expr);
                let next = self.peek();
                let matches_kind = if is_or {
                    matches!(next.kind, TokenKind::Lor)
                } else {
                    matches!(next.kind, TokenKind::Land)
                };
                if matches_kind {
                    debug_assert!(next.span.start_col <= col);
                }
                if matches_kind && next.span.start_col == col {
                    self.bump();
                } else {
                    break;
                }
            }
            Ok(())
        })();
        self.junc_stack.pop();
        res?;

        Ok(Expr::Junction {
            is_or,
            items,
            span: merge_spans(start_span, last_span),
        })
    }

    fn check_infix_conflicts(
        &self,
        lhs: &Expr,
        op: InfixOp,
        l_bp: u8,
        last_infix: &mut Option<(u8, InfixOp)>,
        last_junc: &mut Option<bool>,
    ) -> Result<(), ParseError> {
        if matches!(
            lhs,
            Expr::Unary {
                op: UnaryOpAst::Always
                    | UnaryOpAst::Eventually
                    | UnaryOpAst::Enabled
                    | UnaryOpAst::Unchanged,
                ..
            }
        ) && l_bp >= BP_REL.0
        {
            return Err(self.err_here(
                "Precedence conflict between temporal/action prefix operator and infix operator; add parentheses",
            ));
        }
        if matches!(
            lhs,
            Expr::Unary {
                op: UnaryOpAst::Subset | UnaryOpAst::Union | UnaryOpAst::Domain,
                ..
            }
        ) && (BP_CROSS.0..=BP_MUL.0).contains(&l_bp)
        {
            return Err(self.err_here(
                "Precedence conflict between prefix set operator and infix operator; add parentheses",
            ));
        }
        let purely_nonassoc = l_bp == BP_IMPLIES.0
            || l_bp == BP_IFF_LEADS.0
            || l_bp == BP_REL.0
            || l_bp == BP_MAPTO.0
            || l_bp == BP_RANGE.0
            || l_bp == BP_POW.0;
        if let Some((prev_bp, prev_op)) = *last_infix
            && prev_bp == l_bp
        {
            let conflict = if purely_nonassoc {
                true
            } else if l_bp == BP_SET_BIN.0 {
                !matches!(
                    (prev_op, op),
                    (InfixOp::Bin(BinOpAst::Union), InfixOp::Bin(BinOpAst::Union))
                        | (
                            InfixOp::Bin(BinOpAst::Intersect),
                            InfixOp::Bin(BinOpAst::Intersect),
                        )
                )
            } else if l_bp == BP_ADD.0 {
                let is_plus_group = |o: InfixOp| {
                    matches!(
                        o,
                        InfixOp::Bin(BinOpAst::Add | BinOpAst::UserInfix("++" | "\\oplus"))
                    )
                };
                let is_minus_group = |o: InfixOp| {
                    matches!(
                        o,
                        InfixOp::Bin(BinOpAst::Sub | BinOpAst::UserInfix("--" | "\\ominus"))
                    )
                };
                let compatible_pair = (prev_op == op && !matches!(op, InfixOp::Bin(BinOpAst::Mod)))
                    || (is_plus_group(prev_op) && is_minus_group(op))
                    || (is_minus_group(prev_op) && is_plus_group(op));
                !compatible_pair
            } else if l_bp == BP_MUL.0 {
                !matches!(
                    (prev_op, op),
                    (InfixOp::Bin(BinOpAst::Mul), InfixOp::Bin(BinOpAst::Mul))
                ) && !matches!(
                    (prev_op, op),
                    (
                        InfixOp::Bin(BinOpAst::UserInfix(a)),
                        InfixOp::Bin(BinOpAst::UserInfix(b)),
                    ) if a == b && !matches!(a, "/" | "//" | "\\oslash" | "%%" | "!!")
                )
            } else {
                false
            };
            if conflict {
                return Err(
                    self.err_here("Non-associative or conflicting operator requires parentheses")
                );
            }
        }
        *last_infix = Some((l_bp, op));
        if let InfixOp::Bin(bop @ (BinOpAst::And | BinOpAst::Or)) = op {
            let is_or = matches!(bop, BinOpAst::Or);
            if *last_junc == Some(!is_or) {
                return Err(self.err_here("Cannot mix `/\\` and `\\/` without parentheses"));
            }
            *last_junc = Some(is_or);
        }
        Ok(())
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_prefix_or_atom(min_bp)?;
        let mut last_junc: Option<bool> = None;
        let mut last_infix: Option<(u8, InfixOp)> = None;

        loop {
            if let Some(active) = self.junc_stack.last()
                && self.peek().span.start_col <= active.col
            {
                break;
            }

            // Qualified module reference (`M!Op`, `M(1)!Op`).
            if matches!(self.peek().kind, TokenKind::Bang) {
                if QUAL_BP < min_bp {
                    break;
                }
                self.bump();
                let (name, name_span) = self.expect_ident()?;
                let span = merge_spans(lhs.span(), name_span);
                lhs = Expr::Qualified {
                    module: Box::new(lhs),
                    name,
                    span,
                };
                continue;
            }

            // Postfix: prime `'`, field access `.f`, function app `[args]`, operator call `(args)`.
            if let Some(new_lhs) = self.try_parse_postfix(&lhs, min_bp)? {
                lhs = new_lhs;
                continue;
            }

            // Infix binary operators.
            let Some((op, l_bp, r_bp)) = infix_bp(&self.peek().kind) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.check_infix_conflicts(&lhs, op, l_bp, &mut last_infix, &mut last_junc)?;
            self.bump();
            let rhs = self.parse_expr_bp(r_bp)?;
            let span = merge_spans(lhs.span(), rhs.span());
            lhs = match (op, lhs) {
                (InfixOp::Cross, Expr::Cross(mut items, _)) => {
                    items.push(rhs);
                    Expr::Cross(items, span)
                }
                (InfixOp::Cross, first) => Expr::Cross(vec![first, rhs], span),
                (InfixOp::Bin(bop), first) => Expr::BinOp {
                    op: bop,
                    lhs: Box::new(first),
                    rhs: Box::new(rhs),
                    span,
                },
            };
        }

        Ok(lhs)
    }

    fn try_parse_postfix(&mut self, lhs: &Expr, min_bp: u8) -> Result<Option<Expr>, ParseError> {
        if POSTFIX_BP < min_bp {
            return Ok(None);
        }
        match self.peek().kind {
            TokenKind::Prime => {
                if min_bp == PREFIX_TEMPORAL_BP {
                    return Err(self.err_here(
                        "Precedence conflict between temporal/action prefix operator and `'`; add parentheses",
                    ));
                }
                let p = self.bump();
                let span = merge_spans(lhs.span(), p.span);
                Ok(Some(Expr::Prime(Box::new(lhs.clone()), span)))
            }
            TokenKind::Dot => {
                self.bump();
                let (field, f_span) = self.expect_ident()?;
                let span = merge_spans(lhs.span(), f_span);
                Ok(Some(Expr::FieldAccess {
                    record: Box::new(lhs.clone()),
                    field,
                    span,
                }))
            }
            TokenKind::LBracket => {
                self.bump();
                let args = self.parse_comma_exprs(&TokenKind::RBracket)?;
                let close = self.expect(&TokenKind::RBracket)?;
                let span = merge_spans(lhs.span(), close.span);
                Ok(Some(Expr::FuncApp {
                    func: Box::new(lhs.clone()),
                    args,
                    span,
                }))
            }
            TokenKind::LParen => {
                self.bump();
                let args = self.parse_call_args()?;
                let close = self.expect(&TokenKind::RParen)?;
                let span = merge_spans(lhs.span(), close.span);
                Ok(Some(Expr::Call {
                    callee: Box::new(lhs.clone()),
                    args,
                    span,
                }))
            }
            _ => Ok(None),
        }
    }

    fn parse_prefix_or_atom(&mut self, min_bp: u8) -> Result<Expr, ParseError> {
        self.check_col_fence()?;
        let tok = self.peek();
        match &tok.kind {
            TokenKind::True => {
                let sp = self.bump().span;
                Ok(Expr::Bool(true, sp))
            }
            TokenKind::False => {
                let sp = self.bump().span;
                Ok(Expr::Bool(false, sp))
            }
            TokenKind::Int(n) => {
                let val = *n;
                let sp = self.bump().span;
                Ok(Expr::Int(val, sp))
            }
            TokenKind::Str(s) => {
                let val = s.clone();
                let sp = self.bump().span;
                Ok(Expr::Str(val, sp))
            }
            TokenKind::Ident(s) => {
                let name = s.clone();
                let sp = self.bump().span;
                Ok(Expr::Ident(name, sp))
            }
            TokenKind::At => {
                let sp = self.bump().span;
                Ok(Expr::At(sp))
            }
            TokenKind::LParen => self.parse_paren(),
            TokenKind::LAngle => self.parse_tuple_or_angle(),
            TokenKind::LBrace => self.parse_brace(),
            TokenKind::LBracket => self.parse_bracket(),
            TokenKind::If => self.parse_if(),
            TokenKind::Case => self.parse_case(),
            TokenKind::Let => self.parse_let(),
            TokenKind::Forall | TokenKind::Exists => self.parse_quantifier(),
            TokenKind::Choose => self.parse_choose(),
            TokenKind::Lambda => self.parse_lambda(),
            TokenKind::WfSub => self.parse_fairness(false),
            TokenKind::SfSub => self.parse_fairness(true),
            TokenKind::Not => self.parse_unary(UnaryOpAst::Not, PREFIX_NOT_BP),
            TokenKind::Minus => {
                if min_bp == BP_MUL.1 || min_bp == BP_POW.1 {
                    return Err(
                        self.err_here("Precedence conflict with unary `-`; add parentheses")
                    );
                }
                self.parse_unary(UnaryOpAst::Neg, PREFIX_NEG_BP)
            }
            TokenKind::Subset => self.parse_unary(UnaryOpAst::Subset, PREFIX_SET_BP),
            TokenKind::UnionKw => self.parse_unary(UnaryOpAst::Union, PREFIX_SET_BP),
            TokenKind::Domain => self.parse_unary(UnaryOpAst::Domain, PREFIX_SET_BP),
            TokenKind::Enabled => self.parse_unary(UnaryOpAst::Enabled, PREFIX_TEMPORAL_BP),
            TokenKind::Unchanged => self.parse_unary(UnaryOpAst::Unchanged, PREFIX_TEMPORAL_BP),
            TokenKind::Box => self.parse_unary(UnaryOpAst::Always, PREFIX_TEMPORAL_BP),
            TokenKind::Diamond => self.parse_unary(UnaryOpAst::Eventually, PREFIX_TEMPORAL_BP),
            TokenKind::Land | TokenKind::Lor => self.parse_junction_list(),
            _ => {
                if let Some((InfixOp::Bin(bin_op), _, _)) = infix_bp(&tok.kind)
                    && matches!(self.peek_n(1).kind, TokenKind::LParen)
                {
                    return self.parse_prefix_infix_call(bin_op);
                }
                Err(self.err_here(format!("Unexpected token {:?} in expression", tok.kind)))
            }
        }
    }

    fn parse_prefix_infix_call(&mut self, op: BinOpAst) -> Result<Expr, ParseError> {
        let op_tok = self.bump();
        self.expect(&TokenKind::LParen)?;
        let args = self.parse_call_args()?;
        let close = self.expect(&TokenKind::RParen)?;
        if args.len() != 2 {
            return Err(self.err_here(format!(
                "Prefix call to binary operator requires 2 arguments, got {}",
                args.len()
            )));
        }
        let mut iter = args.into_iter();
        let lhs = iter.next().expect("checked len == 2");
        let rhs = iter.next().expect("checked len == 2");
        Ok(Expr::BinOp {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            span: merge_spans(op_tok.span, close.span),
        })
    }

    fn parse_unary(&mut self, op: UnaryOpAst, r_bp: u8) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let inner = self.parse_expr_bp(r_bp)?;
        let span = merge_spans(start, inner.span());
        Ok(Expr::Unary {
            op,
            expr: Box::new(inner),
            span,
        })
    }

    fn parse_paren(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let inner = self.parse_expr()?;
        let close = self.expect(&TokenKind::RParen)?;
        Ok(Expr::Paren(Box::new(inner), merge_spans(start, close.span)))
    }

    fn parse_tuple_or_angle(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        if matches!(self.peek().kind, TokenKind::RAngle) {
            let close = self.bump().span;
            return Ok(Expr::Tuple(Vec::new(), merge_spans(start, close)));
        }
        let first = self.parse_expr()?;
        if matches!(self.peek().kind, TokenKind::RAngleUnder) {
            self.bump();
            let vars = self.parse_subscript_expr(false)?;
            let span = merge_spans(start, vars.span());
            return Ok(Expr::AngleAction {
                action: Box::new(first),
                vars: Box::new(vars),
                span,
            });
        }
        let mut items = vec![first];
        while matches!(self.peek().kind, TokenKind::Comma) {
            self.bump();
            items.push(self.parse_expr()?);
        }
        let close = self.expect(&TokenKind::RAngle)?;
        Ok(Expr::Tuple(items, merge_spans(start, close.span)))
    }

    fn parse_brace(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        if matches!(self.peek().kind, TokenKind::RBrace) {
            let close = self.bump().span;
            return Ok(Expr::SetEnum(Vec::new(), merge_spans(start, close)));
        }

        // Check for SetFilter: `{ pattern \in set : pred }`
        let saved = self.pos;
        if let Ok(pat) = self.try_parse_single_binder_pattern()
            && matches!(self.peek().kind, TokenKind::In)
        {
            self.bump();
            if let Ok(set_expr) = self.parse_expr()
                && matches!(self.peek().kind, TokenKind::Colon)
            {
                let b_span = merge_spans(start, set_expr.span());
                self.bump(); // ':'
                let pred = self.parse_expr()?;
                let close = self.expect(&TokenKind::RBrace)?;
                return Ok(Expr::SetFilter {
                    binder: BinderAst {
                        pattern: pat,
                        set: Some(Box::new(set_expr)),
                        span: b_span,
                    },
                    pred: Box::new(pred),
                    span: merge_spans(start, close.span),
                });
            }
        }
        self.pos = saved;

        let first = self.parse_expr()?;
        if matches!(self.peek().kind, TokenKind::Colon) {
            self.bump();
            let binders = self.parse_binder_list()?;
            let close = self.expect(&TokenKind::RBrace)?;
            return Ok(Expr::SetMap {
                expr: Box::new(first),
                binders,
                span: merge_spans(start, close.span),
            });
        }
        let mut items = vec![first];
        while matches!(self.peek().kind, TokenKind::Comma) {
            self.bump();
            items.push(self.parse_expr()?);
        }
        let close = self.expect(&TokenKind::RBrace)?;
        Ok(Expr::SetEnum(items, merge_spans(start, close.span)))
    }

    fn parse_bracket(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;

        // Record literal `[f |-> e, ...]` or Record set `[f : S, ...]`.
        if let TokenKind::Ident(_) = &self.peek().kind {
            if matches!(self.peek_n(1).kind, TokenKind::MapsTo) {
                return self.parse_record_ctor(start);
            }
            if matches!(self.peek_n(1).kind, TokenKind::Colon) {
                return self.parse_record_set(start);
            }
        }

        // Function constructor `[x \in S, y \in T |-> body]`.
        let saved = self.pos;
        if let Ok(binders) = self.parse_binder_list()
            && matches!(self.peek().kind, TokenKind::MapsTo)
        {
            self.bump();
            let body = self.parse_expr()?;
            let close = self.expect(&TokenKind::RBracket)?;
            return Ok(Expr::FuncCtor {
                binders,
                body: Box::new(body),
                span: merge_spans(start, close.span),
            });
        }
        self.pos = saved;

        // Otherwise `[A]_v`, `[S -> T]`, or `[base EXCEPT ...]`.
        let first = self.parse_expr()?;
        match self.peek().kind {
            TokenKind::RBracketUnder => {
                self.bump();
                let vars = self.parse_subscript_expr(false)?;
                let span = merge_spans(start, vars.span());
                Ok(Expr::BoxAction {
                    action: Box::new(first),
                    vars: Box::new(vars),
                    span,
                })
            }
            TokenKind::Arrow => {
                self.bump();
                let codomain = self.parse_expr()?;
                let close = self.expect(&TokenKind::RBracket)?;
                Ok(Expr::FuncSet {
                    domain: Box::new(first),
                    codomain: Box::new(codomain),
                    span: merge_spans(start, close.span),
                })
            }
            TokenKind::Except => self.parse_except(start, first),
            _ => Err(self.err_here("Expected ']_', '->', or 'EXCEPT' inside '[...]'")),
        }
    }

    fn parse_record_ctor(&mut self, start: Span) -> Result<Expr, ParseError> {
        let mut fields = Vec::new();
        loop {
            let (name, _) = self.expect_ident()?;
            self.expect(&TokenKind::MapsTo)?;
            let val = self.parse_expr()?;
            fields.push((name, val));
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        let close = self.expect(&TokenKind::RBracket)?;
        Ok(Expr::RecordCtor(fields, merge_spans(start, close.span)))
    }

    fn parse_record_set(&mut self, start: Span) -> Result<Expr, ParseError> {
        let mut fields = Vec::new();
        loop {
            let (name, _) = self.expect_ident()?;
            self.expect(&TokenKind::Colon)?;
            let set_expr = self.parse_expr()?;
            fields.push((name, set_expr));
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        let close = self.expect(&TokenKind::RBracket)?;
        Ok(Expr::RecordSet(fields, merge_spans(start, close.span)))
    }

    fn parse_except(&mut self, start: Span, base: Expr) -> Result<Expr, ParseError> {
        self.expect(&TokenKind::Except)?;
        let mut updates = Vec::new();
        loop {
            let bang_span = self.expect(&TokenKind::Bang)?.span;
            let mut path = Vec::new();
            loop {
                match self.peek().kind {
                    TokenKind::Dot => {
                        let d_span = self.bump().span;
                        let (field, f_span) = self.expect_ident()?;
                        path.push(ExceptStepAst::Field(field, merge_spans(d_span, f_span)));
                    }
                    TokenKind::LBracket => {
                        let b_start = self.bump().span;
                        let args = self.parse_comma_exprs(&TokenKind::RBracket)?;
                        let b_end = self.expect(&TokenKind::RBracket)?.span;
                        if args.is_empty() {
                            return Err(ParseError {
                                message: "Empty EXCEPT index '![]'".to_owned(),
                                span: merge_spans(b_start, b_end),
                            });
                        }
                        path.push(ExceptStepAst::Index(args, merge_spans(b_start, b_end)));
                    }
                    _ => break,
                }
            }
            if path.is_empty() {
                return Err(self.err_here("Expected '.field' or '[index]' after '!' in EXCEPT"));
            }
            self.expect(&TokenKind::Eq)?;
            let value = self.parse_expr()?;
            let arm_span = merge_spans(bang_span, value.span());
            updates.push(ExceptUpdateAst {
                path,
                value,
                span: arm_span,
            });
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        let close = self.expect(&TokenKind::RBracket)?;
        Ok(Expr::Except {
            base: Box::new(base),
            updates,
            span: merge_spans(start, close.span),
        })
    }

    fn parse_if(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::Then)?;
        let then_br = self.parse_expr()?;
        self.expect(&TokenKind::Else)?;
        let else_br = self.parse_expr()?;
        let span = merge_spans(start, else_br.span());
        Ok(Expr::If {
            cond: Box::new(cond),
            then_br: Box::new(then_br),
            else_br: Box::new(else_br),
            span,
        })
    }

    fn parse_case(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let mut arms = Vec::new();
        let mut other = None;
        let mut end;

        loop {
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::Arrow)?;
            let val = self.parse_expr()?;
            end = val.span();
            arms.push((cond, val));
            if !matches!(self.peek().kind, TokenKind::Box) {
                break;
            }
            // Only treat `[]` as a CASE arm separator if it is not past an active fence.
            if let Some(active) = self.junc_stack.last()
                && self.peek().span.start_col <= active.col
            {
                break;
            }
            self.bump();
            if matches!(self.peek().kind, TokenKind::Other) {
                self.bump();
                self.expect(&TokenKind::Arrow)?;
                let other_val = self.parse_expr()?;
                end = other_val.span();
                other = Some(Box::new(other_val));
                break;
            }
        }

        Ok(Expr::Case {
            arms,
            other,
            span: merge_spans(start, end),
        })
    }

    fn parse_let(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let mut defs = Vec::new();
        while !matches!(self.peek().kind, TokenKind::InKw) {
            self.check_col_fence()?;
            if matches!(self.peek().kind, TokenKind::Recursive) {
                let (decls, sp) = self.parse_recursive_decls()?;
                defs.push(LetDefAst::Recursive(decls, sp));
                continue;
            }
            let (name, params, def_start, _) = self.parse_op_def_head()?;
            self.expect(&TokenKind::EqEq)?;
            let def_body = self.parse_expr()?;
            let def_span = merge_spans(def_start, def_body.span());
            defs.push(LetDefAst::Op(OpDefAst {
                is_local: true,
                name,
                params,
                body: def_body,
                span: def_span,
            }));
        }
        if defs.is_empty() {
            return Err(self.err_here("LET expression requires at least one definition before IN"));
        }
        self.expect(&TokenKind::InKw)?;
        let body = self.parse_expr()?;
        let span = merge_spans(start, body.span());
        Ok(Expr::Let {
            defs,
            body: Box::new(body),
            span,
        })
    }

    fn parse_quantifier(&mut self) -> Result<Expr, ParseError> {
        let tok = self.bump();
        let is_exists = matches!(tok.kind, TokenKind::Exists);
        let start = tok.span;
        let binders = self.parse_binder_list()?;
        self.expect(&TokenKind::Colon)?;
        let body = self.parse_expr()?;
        let span = merge_spans(start, body.span());
        if is_exists {
            Ok(Expr::Exists {
                binders,
                body: Box::new(body),
                span,
            })
        } else {
            Ok(Expr::Forall {
                binders,
                body: Box::new(body),
                span,
            })
        }
    }

    fn parse_choose(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let pat = self.try_parse_single_binder_pattern()?;
        let pat_span = self.peek().span;
        let set = if matches!(self.peek().kind, TokenKind::In) {
            self.bump();
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        self.expect(&TokenKind::Colon)?;
        let body = self.parse_expr()?;
        let b_span = set
            .as_ref()
            .map_or(pat_span, |s| merge_spans(start, s.span()));
        let span = merge_spans(start, body.span());
        Ok(Expr::Choose {
            binder: BinderAst {
                pattern: pat,
                set,
                span: b_span,
            },
            body: Box::new(body),
            span,
        })
    }

    fn parse_lambda(&mut self) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let mut params = Vec::new();
        loop {
            let (p, _) = self.expect_ident()?;
            params.push(p);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::Colon)?;
        let body = self.parse_expr()?;
        let span = merge_spans(start, body.span());
        Ok(Expr::Lambda {
            params,
            body: Box::new(body),
            span,
        })
    }

    fn parse_fairness(&mut self, is_strong: bool) -> Result<Expr, ParseError> {
        let start = self.bump().span;
        let vars = self.parse_subscript_expr(true)?;
        self.expect(&TokenKind::LParen)?;
        let action = self.parse_expr()?;
        let close = self.expect(&TokenKind::RParen)?;
        let span = merge_spans(start, close.span);
        if is_strong {
            Ok(Expr::StrongFairness {
                vars: Box::new(vars),
                action: Box::new(action),
                span,
            })
        } else {
            Ok(Expr::WeakFairness {
                vars: Box::new(vars),
                action: Box::new(action),
                span,
            })
        }
    }

    fn lparen_followed_by(&self, expected: &TokenKind) -> bool {
        if !matches!(self.peek().kind, TokenKind::LParen) {
            return false;
        }
        let mut depth = 0usize;
        let mut offset = 0usize;
        loop {
            match self.peek_n(offset).kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return &self.peek_n(offset + 1).kind == expected;
                    }
                }
                TokenKind::Eof | TokenKind::ModuleEnd => return false,
                _ => {}
            }
            offset += 1;
        }
    }

    fn parse_subscript_expr(&mut self, allow_trailing_call: bool) -> Result<Expr, ParseError> {
        self.check_col_fence()?;
        let mut expr = match &self.peek().kind {
            TokenKind::Ident(name) => {
                let n = name.clone();
                let sp = self.bump().span;
                Expr::Ident(n, sp)
            }
            TokenKind::LParen => self.parse_paren()?,
            TokenKind::LAngle => self.parse_tuple_or_angle()?,
            _ => {
                return Err(self.err_here(format!(
                    "Expected subscript expression (identifier, tuple, or '(...)'), found {:?}",
                    self.peek().kind
                )));
            }
        };
        if matches!(expr, Expr::Ident(_, _)) {
            loop {
                if self.lparen_followed_by(&TokenKind::Bang) {
                    self.bump();
                    let args = self.parse_call_args()?;
                    let close = self.expect(&TokenKind::RParen)?;
                    let sp = merge_spans(expr.span(), close.span);
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        span: sp,
                    };
                }
                if !matches!(self.peek().kind, TokenKind::Bang) {
                    break;
                }
                self.bump();
                let (name, n_span) = self.expect_ident()?;
                let sp = merge_spans(expr.span(), n_span);
                expr = Expr::Qualified {
                    module: Box::new(expr),
                    name,
                    span: sp,
                };
            }
            if allow_trailing_call && self.lparen_followed_by(&TokenKind::LParen) {
                self.bump();
                let args = self.parse_call_args()?;
                let close = self.expect(&TokenKind::RParen)?;
                let sp = merge_spans(expr.span(), close.span);
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                    span: sp,
                };
            }
        }
        Ok(expr)
    }

    fn try_parse_single_binder_pattern(&mut self) -> Result<BinderPatAst, ParseError> {
        self.check_col_fence()?;
        if matches!(self.peek().kind, TokenKind::LAngle) {
            self.bump();
            let mut names = Vec::new();
            loop {
                let (n, _) = self.expect_ident()?;
                names.push(n);
                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RAngle)?;
            Ok(BinderPatAst::Tuple(names))
        } else {
            let (n, _) = self.expect_ident()?;
            Ok(BinderPatAst::Single(n))
        }
    }

    fn parse_binder_list(&mut self) -> Result<Vec<BinderAst>, ParseError> {
        let mut binders = Vec::new();
        loop {
            let start = self.peek().span;
            if matches!(self.peek().kind, TokenKind::LAngle) {
                let pat = self.try_parse_single_binder_pattern()?;
                self.expect(&TokenKind::In)?;
                let set = self.parse_expr()?;
                let span = merge_spans(start, set.span());
                binders.push(BinderAst {
                    pattern: pat,
                    set: Some(Box::new(set)),
                    span,
                });
            } else {
                let mut group = Vec::new();
                loop {
                    let (id, sp) = self.expect_ident()?;
                    group.push((id, sp));
                    if matches!(self.peek().kind, TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                let set = if matches!(self.peek().kind, TokenKind::In) {
                    self.bump();
                    Some(Box::new(self.parse_expr()?))
                } else {
                    None
                };
                for (id, sp) in group {
                    let b_span = set.as_ref().map_or(sp, |s| merge_spans(sp, s.span()));
                    binders.push(BinderAst {
                        pattern: BinderPatAst::Single(id),
                        set: set.clone(),
                        span: b_span,
                    });
                }
            }
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(binders)
    }

    fn try_parse_operator_as_lambda(
        &mut self,
        check_delim: impl Fn(&TokenKind) -> bool,
    ) -> Option<Expr> {
        let tok0 = self.peek().clone();
        if matches!(tok0.kind, TokenKind::Minus) && matches!(self.peek_n(1).kind, TokenKind::Dot) {
            let tok1 = self.peek_n(1).clone();
            let adjacent = tok0.span.end_line == tok1.span.start_line
                && tok0.span.end_col + 1 == tok1.span.start_col;
            if adjacent && check_delim(&self.peek_n(2).kind) {
                self.bump();
                self.bump();
                let sp = merge_spans(tok0.span, tok1.span);
                return Some(Expr::Lambda {
                    params: vec!["$op_a".to_owned()],
                    body: Box::new(Expr::Unary {
                        op: UnaryOpAst::Neg,
                        expr: Box::new(Expr::Ident("$op_a".to_owned(), sp)),
                        span: sp,
                    }),
                    span: sp,
                });
            }
        }
        if !check_delim(&self.peek_n(1).kind) {
            return None;
        }
        let tok_kind = &self.peek().kind;
        if let Some((InfixOp::Bin(bin_op), _, _)) = infix_bp(tok_kind) {
            let sp = self.bump().span;
            let a = Expr::Ident("$op_a".to_owned(), sp);
            let b = Expr::Ident("$op_b".to_owned(), sp);
            return Some(Expr::Lambda {
                params: vec!["$op_a".to_owned(), "$op_b".to_owned()],
                body: Box::new(Expr::BinOp {
                    op: bin_op,
                    lhs: Box::new(a),
                    rhs: Box::new(b),
                    span: sp,
                }),
                span: sp,
            });
        }
        let unary_op = match tok_kind {
            TokenKind::Not => Some(UnaryOpAst::Not),
            TokenKind::Subset => Some(UnaryOpAst::Subset),
            TokenKind::UnionKw => Some(UnaryOpAst::Union),
            TokenKind::Domain => Some(UnaryOpAst::Domain),
            _ => None,
        };
        if let Some(uop) = unary_op {
            let sp = self.bump().span;
            return Some(Expr::Lambda {
                params: vec!["$op_a".to_owned()],
                body: Box::new(Expr::Unary {
                    op: uop,
                    expr: Box::new(Expr::Ident("$op_a".to_owned(), sp)),
                    span: sp,
                }),
                span: sp,
            });
        }
        None
    }

    fn is_with_rhs_terminator(&self, offset: usize) -> bool {
        match &self.peek_n(offset).kind {
            TokenKind::Comma
            | TokenKind::DashDivider
            | TokenKind::ModuleEnd
            | TokenKind::Eof
            | TokenKind::Local
            | TokenKind::Constant
            | TokenKind::Variable
            | TokenKind::Recursive
            | TokenKind::Assume
            | TokenKind::Instance => true,
            TokenKind::Ident(_) => {
                let next = &self.peek_n(offset + 1).kind;
                if matches!(next, TokenKind::EqEq) {
                    return true;
                }
                if definable_infix_op_sym_name(next).is_some()
                    && matches!(self.peek_n(offset + 2).kind, TokenKind::Ident(_))
                    && matches!(self.peek_n(offset + 3).kind, TokenKind::EqEq)
                {
                    return true;
                }
                if !matches!(next, TokenKind::LParen) {
                    return false;
                }
                let mut depth = 0usize;
                let mut cur = offset + 1;
                loop {
                    match self.peek_n(cur).kind {
                        TokenKind::LParen => depth += 1,
                        TokenKind::RParen => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return matches!(self.peek_n(cur + 1).kind, TokenKind::EqEq);
                            }
                        }
                        TokenKind::Eof | TokenKind::ModuleEnd => return false,
                        _ => {}
                    }
                    cur += 1;
                }
            }
            _ => false,
        }
    }

    fn parse_with_rhs(&mut self) -> Result<Expr, ParseError> {
        let is_unary_minus_dot = matches!(self.peek().kind, TokenKind::Minus)
            && matches!(self.peek_n(1).kind, TokenKind::Dot);
        let allow_op = is_unary_minus_dot || self.is_with_rhs_terminator(1);
        if allow_op && let Some(lam) = self.try_parse_operator_as_lambda(|_| true) {
            return Ok(lam);
        }
        self.parse_expr()
    }

    fn parse_call_arg(&mut self) -> Result<Expr, ParseError> {
        self.check_col_fence()?;
        if let Some(lam) =
            self.try_parse_operator_as_lambda(|k| matches!(k, TokenKind::Comma | TokenKind::RParen))
        {
            return Ok(lam);
        }
        self.parse_expr()
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, ParseError> {
        if matches!(self.peek().kind, TokenKind::RParen) {
            return Err(ParseError {
                message: "Expected argument in operator call".to_owned(),
                span: self.peek().span,
            });
        }
        self.parse_comma_list_with(&TokenKind::RParen, Self::parse_call_arg)
    }

    fn parse_comma_exprs(&mut self, closing: &TokenKind) -> Result<Vec<Expr>, ParseError> {
        self.parse_comma_list_with(closing, Self::parse_expr)
    }

    fn parse_comma_list_with(
        &mut self,
        closing: &TokenKind,
        mut parse_item: impl FnMut(&mut Self) -> Result<Expr, ParseError>,
    ) -> Result<Vec<Expr>, ParseError> {
        let mut items = Vec::new();
        if &self.peek().kind == closing {
            return Ok(items);
        }
        loop {
            items.push(parse_item(self)?);
            if matches!(self.peek().kind, TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(items)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InfixOp {
    Bin(BinOpAst),
    Cross,
}

fn user_infix_bp(sym: &str) -> (u8, u8) {
    match sym {
        "<:" => BP_MAPTO,
        "..." => BP_RANGE,
        "\\oplus" | "\\ominus" | "++" | "--" | "\\uplus" | "\\sqcup" | "|" => BP_ADD,
        "\\otimes" | "\\oslash" | "\\odot" | "**" | "//" | "%%" | "\\star" | "\\bullet"
        | "\\sqcap" | "\\wr" | "&&" | "||" | "\\bigcirc" | "/" | "&" | "$" | "$$" | "??" | "##"
        | "!!" => BP_MUL,
        "^^" => BP_POW,
        _ => BP_REL,
    }
}

fn infix_bp(kind: &TokenKind) -> Option<(InfixOp, u8, u8)> {
    let (op, (l, r)) = match kind {
        TokenKind::Implies => (InfixOp::Bin(BinOpAst::Implies), BP_IMPLIES),
        TokenKind::Iff => (InfixOp::Bin(BinOpAst::Iff), BP_IFF_LEADS),
        TokenKind::LeadsTo => (InfixOp::Bin(BinOpAst::LeadsTo), BP_IFF_LEADS),
        TokenKind::Land => (InfixOp::Bin(BinOpAst::And), BP_JUNC),
        TokenKind::Lor => (InfixOp::Bin(BinOpAst::Or), BP_JUNC),
        TokenKind::Eq => (InfixOp::Bin(BinOpAst::Eq), BP_REL),
        TokenKind::Neq => (InfixOp::Bin(BinOpAst::Neq), BP_REL),
        TokenKind::Lt => (InfixOp::Bin(BinOpAst::Lt), BP_REL),
        TokenKind::Le => (InfixOp::Bin(BinOpAst::Le), BP_REL),
        TokenKind::Gt => (InfixOp::Bin(BinOpAst::Gt), BP_REL),
        TokenKind::Ge => (InfixOp::Bin(BinOpAst::Ge), BP_REL),
        TokenKind::In => (InfixOp::Bin(BinOpAst::In), BP_REL),
        TokenKind::NotIn => (InfixOp::Bin(BinOpAst::NotIn), BP_REL),
        TokenKind::Subseteq => (InfixOp::Bin(BinOpAst::Subseteq), BP_REL),
        TokenKind::AtAt => (InfixOp::Bin(BinOpAst::FuncCombine), BP_COMBINE),
        TokenKind::ColonGt => (InfixOp::Bin(BinOpAst::MapTo), BP_MAPTO),
        TokenKind::Union => (InfixOp::Bin(BinOpAst::Union), BP_SET_BIN),
        TokenKind::Intersect => (InfixOp::Bin(BinOpAst::Intersect), BP_SET_BIN),
        TokenKind::SetDiff => (InfixOp::Bin(BinOpAst::SetDiff), BP_SET_BIN),
        TokenKind::Cross => (InfixOp::Cross, BP_CROSS),
        TokenKind::DotDot => (InfixOp::Bin(BinOpAst::Range), BP_RANGE),
        TokenKind::Concat => (InfixOp::Bin(BinOpAst::Concat), BP_CONCAT),
        TokenKind::Plus => (InfixOp::Bin(BinOpAst::Add), BP_ADD),
        TokenKind::Minus => (InfixOp::Bin(BinOpAst::Sub), BP_ADD),
        TokenKind::Star => (InfixOp::Bin(BinOpAst::Mul), BP_MUL),
        TokenKind::IntDiv => (InfixOp::Bin(BinOpAst::IntDiv), BP_MUL),
        TokenKind::Percent => (InfixOp::Bin(BinOpAst::Mod), BP_ADD),
        TokenKind::Caret => (InfixOp::Bin(BinOpAst::Pow), BP_POW),
        TokenKind::UserInfixOp(sym) => (InfixOp::Bin(BinOpAst::UserInfix(sym)), user_infix_bp(sym)),
        _ => return None,
    };
    Some((op, l, r))
}

fn infix_op_sym_name(kind: &TokenKind) -> Option<&'static str> {
    let (op, _, _) = infix_bp(kind)?;
    Some(match op {
        InfixOp::Bin(bin) => bin.sym_name(),
        InfixOp::Cross => "\\X",
    })
}

fn definable_infix_op_sym_name(kind: &TokenKind) -> Option<&'static str> {
    match kind {
        TokenKind::Plus
        | TokenKind::Minus
        | TokenKind::Star
        | TokenKind::IntDiv
        | TokenKind::Percent
        | TokenKind::Caret
        | TokenKind::Lt
        | TokenKind::Le
        | TokenKind::Gt
        | TokenKind::Ge
        | TokenKind::DotDot
        | TokenKind::Concat
        | TokenKind::ColonGt
        | TokenKind::AtAt
        | TokenKind::UserInfixOp(_) => infix_op_sym_name(kind),
        _ => None,
    }
}

const fn merge_spans(a: Span, b: Span) -> Span {
    Span::new(a.module, a.start_line, a.start_col, b.end_line, b.end_col)
}

/// Parses a slice of lexed tokens into a TLA+ [`Module`].
///
/// # Errors
///
/// Returns [`ParseError`] if the token stream violates TLA+ syntax or junction
/// list indentation rules.
pub fn parse_tokens(tokens: &[Token]) -> Result<Module, ParseError> {
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}
