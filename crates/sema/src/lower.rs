//! Semantic analysis, standard-module resolution, `INSTANCE WITH` substitution,
//! `extern_modules`, fixed-point `OpLevel` inference, and HIR lowering.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eistla_ir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, BuiltinSet, CompiledSpec, ConstDecl,
    ConstId, ExceptStep, ExceptUpdate, ExternId, ExternModuleDecl, HirExpr, InternTable, LocalId,
    LocalOpDef, ModuleId, OpBody, OpDef, OpId, OpLevel, OpParam, Span, UnaryOp, VarDecl, VarId,
    expr_level,
};
use eistla_syntax::ProofStepKind;
use eistla_syntax::ast::{
    AssumableAst, BinOpAst, BinderAst, BinderPatAst, ExceptStepAst, Expr, FuncDefAst,
    InstanceDeclAst, LetDefAst, Module, ModuleItem, NewLevelAst, OpDefAst, OpParamAst, ProofAst,
    ProofDefRefAst, ProofDefineItemAst, ProofFactAst, ProofStepBodyAst, TheoremAst, TheoremStmtAst,
    UnaryOpAst, UseHideAst,
};
use eistla_syntax::parse_module;

use crate::SemaError;
use crate::loader::{LoadedModuleGraph, is_standard_module};
use crate::stdlib_modules::{
    builtin_ho_slots, builtin_op_display_name, is_embedded_standard_module,
    std_module_builtin_override,
};

#[derive(Clone, Debug)]
struct SubstExprInfo {
    rhs: Expr,
    snap: ModuleScopeSnapshot,
    own_start: usize,
    visible: usize,
    arity: usize,
    max_level: OpLevel,
    with_check_idx: Option<usize>,
}

#[derive(Clone, Debug)]
enum Sym {
    Var(VarId),
    Const(ConstId, OpId, usize),
    Op(OpId, usize),
    InstOp {
        op: OpId,
        declared_arity: usize,
        implicit_params: usize,
    },
    SubstExpr(Box<SubstExprInfo>),
    SubstOp(OpId, usize, Option<usize>),
    CapturedLocal(usize, usize),
    InstVar {
        scope_id: u32,
        slot: u16,
        inner: Box<Sym>,
    },
    UnrunnableTheorem(String),
    Builtin(BuiltinOp, usize),
    BuiltinSet(BuiltinSet),
    BooleanSet,
    BoolLiteral(bool),
}

impl Sym {
    const fn arity(&self) -> usize {
        match self {
            Self::Var(_)
            | Self::InstVar { .. }
            | Self::BuiltinSet(_)
            | Self::BooleanSet
            | Self::BoolLiteral(_)
            | Self::UnrunnableTheorem(_) => 0,
            Self::Const(_, _, a)
            | Self::Op(_, a)
            | Self::SubstOp(_, a, _)
            | Self::CapturedLocal(_, a)
            | Self::Builtin(_, a) => *a,
            Self::InstOp { declared_arity, .. } => *declared_arity,
            Self::SubstExpr(boxed) => boxed.arity,
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy)]
struct InstanceLowerOptions {
    hidden_local: bool,
    capture_outer_params: bool,
    parent_isolated: bool,
    in_let: bool,
    unnamed_local_wrap: bool,
}

#[allow(clippy::struct_excessive_bools)]
struct InstanceBuildState<'a> {
    target_name: &'a str,
    full_prefix: Option<&'a str>,
    has_prefix: bool,
    hidden_local: bool,
    force_local_isolated: bool,
    target_is_constant: bool,
    allow_bare_param_passthrough: bool,
    is_parameterized_inst: bool,
    inst_params_start: usize,
    collect_probe_targets: bool,
    probe_const_dummies: bool,
    probe_saw_realtime: bool,
    probe_submod_ranges: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
    probe_dummy_const_ids: HashSet<ConstId>,
    probe_target_ops: Vec<OpId>,
    probe_assume_ops: Vec<OpId>,
    probe_target_exprs: Vec<HirExpr>,
    probe_with_rhs_indices: Vec<usize>,
    probe_proof_define_indices: Vec<usize>,
    bare_param_passthrough_ops: HashSet<OpId>,
    enabled_scope: Option<(u32, u16)>,
    next_enabled_slot: u16,
    extra_params: &'a [OpParamAst],
    own_params_start: usize,
    explicit_subs: &'a HashMap<String, (Expr, ModuleScopeSnapshot)>,
    matched_subs: HashSet<String>,
    parent_snap: &'a ModuleScopeSnapshot,
    submodules: HashMap<String, SubmoduleEntry>,
    per_mod_exports: HashMap<String, ModuleExports>,
    per_mod_isolated: HashMap<String, bool>,
    exported_ops: HashMap<String, (OpId, usize)>,
    exported_builtins: HashMap<String, (BuiltinOp, usize)>,
    exported_unrunnable_thms: HashSet<String>,
    exported_fact_symbols: HashSet<String>,
    exported_theorems: HashMap<String, TheoremStmtAst>,
    exported_theorem_scopes: HashMap<String, TheoremScopeInfo>,
    exported_sub_insts: HashMap<String, InstInfo>,
    exported_std_mods: HashSet<String>,
}

fn collect_non_theorem_ops(info: &InstInfo, out: &mut Vec<OpId>) {
    for (name, &(op_id, _)) in &info.ops {
        if !info.theorems.contains_key(name) {
            out.push(op_id);
        }
    }
    for sub in info.sub_instances.values() {
        collect_non_theorem_ops(sub, out);
    }
}

type LoweredInstanceResult = (HashMap<String, (OpId, usize)>, Vec<String>);

fn check_unique_names<'n>(
    names: impl IntoIterator<Item = (&'n str, Span)>,
    kind: &str,
    mod_name: &str,
) -> Result<(), SemaError> {
    let mut seen: HashSet<&'n str> = HashSet::new();
    for (name, span) in names {
        if !seen.insert(name) {
            return Err(SemaError::new(
                format!("Multiply-defined {kind} '{name}' in module {mod_name}"),
                Some(span),
                Some(mod_name.to_owned()),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct OpAstInfo {
    extra_params: Vec<(String, usize)>,
    params: Vec<(String, usize)>,
    body: Expr,
    scope: Arc<ModuleScopeSnapshot>,
    mod_name: String,
    mod_id: ModuleId,
}

type TheoremScopeInfo = (
    Arc<ModuleScopeSnapshot>,
    ModuleId,
    String,
    Vec<(String, usize)>,
);

#[derive(Clone, Debug)]
struct InstInfo {
    inst_params_len: usize,
    outer_implicit_params: usize,
    ops: HashMap<String, (OpId, usize)>,
    unrunnable_theorems: HashSet<String>,
    fact_symbols: HashSet<String>,
    theorems: HashMap<String, TheoremStmtAst>,
    theorem_scopes: HashMap<String, TheoremScopeInfo>,
    sub_instances: HashMap<String, InstInfo>,
}

#[derive(Clone, Debug)]
struct SubmoduleEntry {
    mod_id: ModuleId,
    ast: Module,
    parent_snap: ModuleScopeSnapshot,
}

#[derive(Clone, Debug, Default)]
struct ModuleScopeSnapshot {
    symbols: HashMap<String, Sym>,
    fact_symbols: HashSet<String>,
    theorem_stmts: HashMap<String, TheoremStmtAst>,
    theorem_scopes: HashMap<String, TheoremScopeInfo>,
    instances: HashMap<String, InstInfo>,
    let_instances: HashMap<String, (InstInfo, Vec<usize>)>,
    submodules: HashMap<String, SubmoduleEntry>,
    std_mods: HashSet<String>,
    extern_indices: Vec<usize>,
    enabled_scope: Option<(u32, u16)>,
}

#[derive(Clone, Debug, Default)]
struct ModuleExports {
    symbols: HashMap<String, Sym>,
    fact_symbols: HashSet<String>,
    theorem_stmts: HashMap<String, TheoremStmtAst>,
    theorem_scopes: HashMap<String, TheoremScopeInfo>,
    instances: HashMap<String, InstInfo>,
    std_mods: HashSet<String>,
    extern_indices: Vec<usize>,
    ops: HashMap<String, (OpId, usize)>,
}

#[derive(Clone)]
struct WithRhsCheck {
    params: Vec<OpParam>,
    own_params_start: usize,
    expected_arity: usize,
    expr: HirExpr,
    max_level: OpLevel,
    owner_op: Option<OpId>,
    let_span: Option<Span>,
    outer_locals: Vec<LocalId>,
    used_in_instance: bool,
}

#[derive(Clone, Copy)]
enum ProofCheckKind {
    Case,
    Take,
    Witness,
    Have,
    PickBound,
}

#[derive(Clone)]
struct ProofLevelCheck {
    params: Vec<OpParam>,
    goal_exprs: Vec<HirExpr>,
    step_exprs: Vec<HirExpr>,
    kind: ProofCheckKind,
    span: Span,
}

struct CompilerCheckpoint {
    vars_len: usize,
    var_map: HashMap<String, VarId>,
    constants_len: usize,
    const_map: HashMap<String, (ConstId, OpId, usize)>,
    ops_len: usize,
    assumes_len: usize,
    extern_modules_lens: Vec<usize>,
    extern_symbol_lookup: HashMap<usize, HashMap<String, (ExternId, OpId)>>,
    next_extern_id: u16,
    with_rhs_checks_len: usize,
    proof_level_checks_len: usize,
    proof_define_exprs_len: usize,
    param_level_constraints_len: usize,
    recursive_locals: HashSet<LocalId>,
    func_def_arity: HashMap<OpId, usize>,
    op_ast_exprs: HashMap<OpId, Expr>,
    op_ast_defs: HashMap<OpId, OpAstInfo>,
    next_unnamed_inst_id: usize,
    next_enabled_scope_id: u32,
}

struct Compiler<'a> {
    graph: &'a LoadedModuleGraph,
    intern: InternTable,
    vars: Vec<VarDecl>,
    var_map: HashMap<String, VarId>,
    constants: Vec<ConstDecl>,
    const_map: HashMap<String, (ConstId, OpId, usize)>,
    ops: Vec<OpDef>,
    assumes: Vec<AssumeDef>,
    extern_modules: Vec<ExternModuleDecl>,
    extern_index_by_name: HashMap<String, usize>,
    extern_symbol_lookup: HashMap<usize, HashMap<String, (ExternId, OpId)>>,
    next_extern_id: u16,
    exports_by_mod: HashMap<String, ModuleExports>,
    with_rhs_checks: Vec<WithRhsCheck>,
    proof_level_checks: Vec<ProofLevelCheck>,
    proof_define_exprs: Vec<HirExpr>,
    param_level_constraints: Vec<(OpId, usize, OpLevel)>,
    recursive_locals: HashSet<LocalId>,
    theorem_op_ids: HashSet<OpId>,
    func_def_arity: HashMap<OpId, usize>,
    op_ast_exprs: HashMap<OpId, Expr>,
    op_ast_defs: HashMap<OpId, OpAstInfo>,
    next_unnamed_inst_id: usize,
    next_enabled_scope_id: u32,
    root_extended_user_mods: HashSet<String>,
    mod_is_constant_cache: HashMap<(String, bool), (bool, bool)>,
    validated_uninst_mods: HashSet<String>,
    checking_const_depth: usize,
    collect_proof_defines: bool,
}

fn compute_root_extended_user_mods(
    graph: &LoadedModuleGraph,
    extern_index_by_name: &HashMap<String, usize>,
) -> HashSet<String> {
    fn visit(
        graph: &LoadedModuleGraph,
        extern_index_by_name: &HashMap<String, usize>,
        mod_name: &str,
        out: &mut HashSet<String>,
    ) {
        let Some((_, ast)) = graph.modules.get(mod_name) else {
            return;
        };
        for ext in &ast.extends {
            if (is_standard_module(ext) && !graph.modules.contains_key(ext.as_str()))
                || extern_index_by_name.contains_key(ext.as_str())
            {
                continue;
            }
            if out.insert(ext.clone()) {
                visit(graph, extern_index_by_name, ext, out);
            }
        }
    }
    let mut out = HashSet::new();
    visit(graph, extern_index_by_name, &graph.root_module, &mut out);
    out
}

impl<'a> Compiler<'a> {
    fn new(graph: &'a LoadedModuleGraph, extern_names: &[&str]) -> Self {
        let mut extern_modules = Vec::new();
        let mut extern_index_by_name = HashMap::new();
        for name in extern_names {
            if !extern_index_by_name.contains_key(*name) {
                let idx = extern_modules.len();
                extern_index_by_name.insert((*name).to_owned(), idx);
                extern_modules.push(ExternModuleDecl {
                    module_name: (*name).to_owned(),
                    symbols: Vec::new(),
                });
            }
        }
        let root_extended_user_mods = compute_root_extended_user_mods(graph, &extern_index_by_name);
        Self {
            graph,
            intern: InternTable::new(),
            vars: Vec::new(),
            var_map: HashMap::new(),
            constants: Vec::new(),
            const_map: HashMap::new(),
            ops: Vec::new(),
            assumes: Vec::new(),
            extern_modules,
            extern_index_by_name,
            extern_symbol_lookup: HashMap::new(),
            next_extern_id: 0,
            exports_by_mod: HashMap::new(),
            with_rhs_checks: Vec::new(),
            proof_level_checks: Vec::new(),
            proof_define_exprs: Vec::new(),
            param_level_constraints: Vec::new(),
            recursive_locals: HashSet::new(),
            theorem_op_ids: HashSet::new(),
            func_def_arity: HashMap::new(),
            op_ast_exprs: HashMap::new(),
            op_ast_defs: HashMap::new(),
            next_unnamed_inst_id: 0,
            next_enabled_scope_id: 1,
            root_extended_user_mods,
            mod_is_constant_cache: HashMap::new(),
            validated_uninst_mods: HashSet::new(),
            checking_const_depth: 0,
            collect_proof_defines: false,
        }
    }

    fn checkpoint(&self) -> CompilerCheckpoint {
        CompilerCheckpoint {
            vars_len: self.vars.len(),
            var_map: self.var_map.clone(),
            constants_len: self.constants.len(),
            const_map: self.const_map.clone(),
            ops_len: self.ops.len(),
            assumes_len: self.assumes.len(),
            extern_modules_lens: self
                .extern_modules
                .iter()
                .map(|m| m.symbols.len())
                .collect(),
            extern_symbol_lookup: self.extern_symbol_lookup.clone(),
            next_extern_id: self.next_extern_id,
            with_rhs_checks_len: self.with_rhs_checks.len(),
            proof_level_checks_len: self.proof_level_checks.len(),
            proof_define_exprs_len: self.proof_define_exprs.len(),
            param_level_constraints_len: self.param_level_constraints.len(),
            recursive_locals: self.recursive_locals.clone(),
            func_def_arity: self.func_def_arity.clone(),
            op_ast_exprs: self.op_ast_exprs.clone(),
            op_ast_defs: self.op_ast_defs.clone(),
            next_unnamed_inst_id: self.next_unnamed_inst_id,
            next_enabled_scope_id: self.next_enabled_scope_id,
        }
    }

    fn restore(&mut self, cp: CompilerCheckpoint) {
        self.vars.truncate(cp.vars_len);
        self.var_map = cp.var_map;
        self.constants.truncate(cp.constants_len);
        self.const_map = cp.const_map;
        self.ops.truncate(cp.ops_len);
        self.assumes.truncate(cp.assumes_len);
        for (m, len) in self.extern_modules.iter_mut().zip(cp.extern_modules_lens) {
            m.symbols.truncate(len);
        }
        self.extern_symbol_lookup = cp.extern_symbol_lookup;
        self.next_extern_id = cp.next_extern_id;
        self.with_rhs_checks.truncate(cp.with_rhs_checks_len);
        self.proof_level_checks.truncate(cp.proof_level_checks_len);
        self.proof_define_exprs.truncate(cp.proof_define_exprs_len);
        self.param_level_constraints
            .truncate(cp.param_level_constraints_len);
        self.recursive_locals = cp.recursive_locals;
        self.func_def_arity = cp.func_def_arity;
        self.op_ast_exprs = cp.op_ast_exprs;
        self.op_ast_defs = cp.op_ast_defs;
        self.next_unnamed_inst_id = cp.next_unnamed_inst_id;
        self.next_enabled_scope_id = cp.next_enabled_scope_id;
    }

    fn pre_intern_binder_pat_tokens(intern: &mut InternTable, pat: &BinderPatAst) {
        match pat {
            BinderPatAst::Single(name) => {
                let _ = intern.intern_str(name);
            }
            BinderPatAst::Tuple(items) => {
                for item in items {
                    Self::pre_intern_binder_pat_tokens(intern, item);
                }
            }
        }
    }

    fn pre_intern_binders_tokens(intern: &mut InternTable, binders: &[BinderAst]) {
        for b in binders {
            Self::pre_intern_binder_pat_tokens(intern, &b.pattern);
            if let Some(s) = &b.set {
                Self::pre_intern_expr_tokens(intern, s);
            }
        }
    }

    fn pre_intern_theorem_stmt_tokens(intern: &mut InternTable, stmt: &TheoremStmtAst) {
        match stmt {
            TheoremStmtAst::Expr(e) => Self::pre_intern_expr_tokens(intern, e),
            TheoremStmtAst::AssumeProve { assumes, prove, .. } => {
                for a in assumes {
                    match a {
                        AssumableAst::New { name, set, .. } => {
                            let _ = intern.intern_str(name);
                            if let Some(s) = set {
                                Self::pre_intern_expr_tokens(intern, s);
                            }
                        }
                        AssumableAst::Expr { label, expr, .. } => {
                            if let Some(l) = label {
                                let _ = intern.intern_str(l);
                            }
                            Self::pre_intern_expr_tokens(intern, expr);
                        }
                        AssumableAst::Sequent(sub) => {
                            Self::pre_intern_theorem_stmt_tokens(intern, sub);
                        }
                    }
                }
                Self::pre_intern_theorem_stmt_tokens(intern, prove);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn pre_intern_expr_tokens(intern: &mut InternTable, expr: &Expr) {
        match expr {
            Expr::Bool(..) | Expr::Int(..) | Expr::Real(..) | Expr::Str(..) | Expr::At(..) => {}
            Expr::Ident(s, _) => {
                let _ = intern.intern_str(s);
            }
            Expr::Paren(e, _)
            | Expr::Prime(e, _)
            | Expr::Unary { expr: e, .. }
            | Expr::UserPostfix { expr: e, .. } => {
                Self::pre_intern_expr_tokens(intern, e);
            }
            Expr::Tuple(es, _) | Expr::SetEnum(es, _) | Expr::Cross(es, _) => {
                for e in es {
                    Self::pre_intern_expr_tokens(intern, e);
                }
            }
            Expr::SetFilter { binder, pred, .. } => {
                Self::pre_intern_binders_tokens(intern, std::slice::from_ref(binder));
                Self::pre_intern_expr_tokens(intern, pred);
            }
            Expr::SetMap {
                expr: e, binders, ..
            }
            | Expr::FuncCtor {
                binders, body: e, ..
            } => {
                Self::pre_intern_expr_tokens(intern, e);
                Self::pre_intern_binders_tokens(intern, binders);
            }
            Expr::FuncSet {
                domain, codomain, ..
            } => {
                Self::pre_intern_expr_tokens(intern, domain);
                Self::pre_intern_expr_tokens(intern, codomain);
            }
            Expr::RecordCtor(fields, _) | Expr::RecordSet(fields, _) => {
                for (k, v) in fields {
                    let _ = intern.intern_str(k);
                    Self::pre_intern_expr_tokens(intern, v);
                }
            }
            Expr::Except { base, updates, .. } => {
                Self::pre_intern_expr_tokens(intern, base);
                for u in updates {
                    for step in &u.path {
                        match step {
                            ExceptStepAst::Field(f, _) => {
                                let _ = intern.intern_str(f);
                            }
                            ExceptStepAst::Index(es, _) => {
                                for e in es {
                                    Self::pre_intern_expr_tokens(intern, e);
                                }
                            }
                        }
                    }
                    Self::pre_intern_expr_tokens(intern, &u.value);
                }
            }
            Expr::BoxAction { action, vars, .. }
            | Expr::AngleAction { action, vars, .. }
            | Expr::WeakFairness { vars, action, .. }
            | Expr::StrongFairness { vars, action, .. } => {
                Self::pre_intern_expr_tokens(intern, action);
                Self::pre_intern_expr_tokens(intern, vars);
            }
            Expr::BinOp { lhs, rhs, .. }
            | Expr::ActionCompose(lhs, rhs, _)
            | Expr::WhilePlus(lhs, rhs, _) => {
                Self::pre_intern_expr_tokens(intern, lhs);
                Self::pre_intern_expr_tokens(intern, rhs);
            }
            Expr::TempForall { vars, body, .. } | Expr::TempExists { vars, body, .. } => {
                for v in vars {
                    let _ = intern.intern_str(v);
                }
                Self::pre_intern_expr_tokens(intern, body);
            }
            Expr::Junction { items, .. } => {
                for item in items {
                    Self::pre_intern_expr_tokens(intern, item);
                }
            }
            Expr::FieldAccess { record, field, .. } => {
                Self::pre_intern_expr_tokens(intern, record);
                let _ = intern.intern_str(field);
            }
            Expr::FuncApp { func, args, .. } => {
                Self::pre_intern_expr_tokens(intern, func);
                for a in args {
                    Self::pre_intern_expr_tokens(intern, a);
                }
            }
            Expr::Call { callee, args, .. } => {
                Self::pre_intern_expr_tokens(intern, callee);
                for a in args {
                    Self::pre_intern_expr_tokens(intern, a);
                }
            }
            Expr::Qualified { module, name, .. } => {
                Self::pre_intern_expr_tokens(intern, module);
                let _ = intern.intern_str(name);
            }
            Expr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                Self::pre_intern_expr_tokens(intern, cond);
                Self::pre_intern_expr_tokens(intern, then_br);
                Self::pre_intern_expr_tokens(intern, else_br);
            }
            Expr::Case { arms, other, .. } => {
                for (c, v) in arms {
                    Self::pre_intern_expr_tokens(intern, c);
                    Self::pre_intern_expr_tokens(intern, v);
                }
                if let Some(o) = other {
                    Self::pre_intern_expr_tokens(intern, o);
                }
            }
            Expr::Let { defs, body, .. } => {
                for d in defs {
                    match d {
                        LetDefAst::Op(op) => {
                            let _ = intern.intern_str(&op.name);
                            for p in &op.params {
                                let _ = intern.intern_str(&p.name);
                            }
                            Self::pre_intern_expr_tokens(intern, &op.body);
                        }
                        LetDefAst::FuncDef(fd) => {
                            let _ = intern.intern_str(&fd.name);
                            Self::pre_intern_binders_tokens(intern, &fd.binders);
                            Self::pre_intern_expr_tokens(intern, &fd.body);
                        }
                        LetDefAst::Recursive(decls, _) => {
                            for r in decls {
                                let _ = intern.intern_str(&r.name);
                            }
                        }
                        LetDefAst::Instance(inst) => {
                            if let Some(a) = &inst.alias {
                                let _ = intern.intern_str(a);
                            }
                            for (_, e, _) in &inst.substitutions {
                                Self::pre_intern_expr_tokens(intern, e);
                            }
                        }
                    }
                }
                Self::pre_intern_expr_tokens(intern, body);
            }
            Expr::Forall { binders, body, .. } | Expr::Exists { binders, body, .. } => {
                Self::pre_intern_binders_tokens(intern, binders);
                Self::pre_intern_expr_tokens(intern, body);
            }
            Expr::Choose { binder, body, .. } => {
                Self::pre_intern_binders_tokens(intern, std::slice::from_ref(binder));
                Self::pre_intern_expr_tokens(intern, body);
            }
            Expr::Lambda { params, body, .. } => {
                for p in params {
                    let _ = intern.intern_str(p);
                }
                Self::pre_intern_expr_tokens(intern, body);
            }
            Expr::Labeled {
                label,
                params,
                expr: e,
                ..
            } => {
                let _ = intern.intern_str(label);
                for p in params {
                    let _ = intern.intern_str(p);
                }
                Self::pre_intern_expr_tokens(intern, e);
            }
            Expr::StepRef { name, .. } => {
                let _ = intern.intern_str(name);
            }
        }
    }

    fn pre_intern_module_tokens(intern: &mut InternTable, module: &Module) {
        for item in &module.items {
            match item {
                ModuleItem::Constants(cs, _) => {
                    for c in cs {
                        let _ = intern.intern_str(&c.name);
                    }
                }
                ModuleItem::Variables(vs, _) => {
                    for v in vs {
                        let _ = intern.intern_str(&v.name);
                    }
                }
                ModuleItem::Recursive(rs, _) => {
                    for r in rs {
                        let _ = intern.intern_str(&r.name);
                    }
                }
                ModuleItem::Assume(a) => Self::pre_intern_expr_tokens(intern, &a.expr),
                ModuleItem::Theorem(t) => Self::pre_intern_theorem_stmt_tokens(intern, &t.stmt),
                ModuleItem::OpDef(op) => {
                    let _ = intern.intern_str(&op.name);
                    for p in &op.params {
                        let _ = intern.intern_str(&p.name);
                    }
                    Self::pre_intern_expr_tokens(intern, &op.body);
                }
                ModuleItem::FuncDef(fd) => {
                    let _ = intern.intern_str(&fd.name);
                    Self::pre_intern_binders_tokens(intern, &fd.binders);
                    Self::pre_intern_expr_tokens(intern, &fd.body);
                }
                ModuleItem::Instance(inst) => {
                    if let Some(a) = &inst.alias {
                        let _ = intern.intern_str(a);
                    }
                    for (_, e, _) in &inst.substitutions {
                        Self::pre_intern_expr_tokens(intern, e);
                    }
                }
                ModuleItem::Submodule(sub) => Self::pre_intern_module_tokens(intern, sub),
                ModuleItem::UseHide(_) => {}
            }
        }
    }

    fn compile(mut self) -> Result<CompiledSpec, SemaError> {
        // Pre-intern identifier and record-field tokens in root-first DFS discovery order
        // (matching SANY token interning before string literals during semantic lowering).
        let mod_order = self.graph.module_names.clone();
        for mod_name in &mod_order {
            if let Some((_, module)) = self.graph.modules.get(mod_name) {
                Self::pre_intern_module_tokens(&mut self.intern, module);
            }
        }
        let topo = self.graph.topo_extends.clone();
        for mod_name in topo {
            self.compile_top_module(&mod_name)?;
        }

        let default_init = self.find_zero_ary_op("Init");
        let default_next = self.find_zero_ary_op("Next");
        let default_spec = self.find_zero_ary_op("Spec");
        let module_std_mods = self.compute_module_std_mods();
        let module_visible_user_mods = self.compute_module_visible_user_mods();
        let with_rhs_checks = self.with_rhs_checks;
        let proof_level_checks = self.proof_level_checks;
        let param_level_constraints = self.param_level_constraints;

        let mut theorem_ops: Vec<OpId> = self.theorem_op_ids.iter().copied().collect();
        theorem_ops.sort_by_key(|id| id.0);
        let mut spec = CompiledSpec {
            root_module: self.graph.root_module.clone(),
            module_names: self.graph.module_names.clone(),
            module_std_mods,
            module_visible_user_mods,
            strings: self.intern.all_strings(),
            vars: self.vars,
            constants: self.constants,
            declared_atoms: Vec::new(),
            ops: self.ops,
            assumes: self.assumes,
            extern_modules: self.extern_modules,
            theorem_ops,
            default_init,
            default_next,
            default_spec,
        };
        compute_fixed_point_levels(&mut spec);
        validate_higher_order_args(&spec, &with_rhs_checks, 0, 0)?;
        validate_prime_and_unchanged_levels(
            &spec,
            &with_rhs_checks,
            &proof_level_checks,
            &param_level_constraints,
            &self.recursive_locals,
            &self.theorem_op_ids,
            0,
            0,
            0,
        )?;
        Ok(spec)
    }

    fn find_zero_ary_op(&self, name: &str) -> Option<OpId> {
        self.ops
            .iter()
            .find(|o| o.name == name && o.params.is_empty())
            .map(|o| o.id)
    }

    fn compute_module_std_mods(&self) -> Vec<Vec<String>> {
        fn add_std_with_transitive(name: &str, out: &mut HashSet<String>) {
            out.insert(name.to_owned());
            match name {
                "Integers" | "NaturalsInduction" => {
                    out.insert("Naturals".to_owned());
                }
                "Reals" => {
                    out.insert("Integers".to_owned());
                    out.insert("Naturals".to_owned());
                }
                "Bags" => {
                    out.insert("TLC".to_owned());
                }
                "RealTime" => {
                    out.insert("Reals".to_owned());
                    out.insert("Integers".to_owned());
                    out.insert("Naturals".to_owned());
                }
                _ => {}
            }
        }
        fn collect(
            graph: &LoadedModuleGraph,
            mod_name: &str,
            is_self: bool,
            visited: &mut HashSet<String>,
            out: &mut HashSet<String>,
        ) {
            if !visited.insert(mod_name.to_owned()) {
                return;
            }
            if !is_self && is_standard_module(mod_name) {
                add_std_with_transitive(mod_name, out);
            }
            let Some((_, ast)) = graph.modules.get(mod_name) else {
                return;
            };
            for ext in &ast.extends {
                if is_standard_module(ext) && !graph.modules.contains_key(ext.as_str()) {
                    add_std_with_transitive(ext, out);
                } else {
                    collect(graph, ext, false, visited, out);
                }
            }
            for item in &ast.items {
                if let ModuleItem::Instance(inst) = item
                    && inst.alias.is_none()
                    && (is_self || !inst.is_local)
                {
                    if is_standard_module(&inst.target_module)
                        && !graph.modules.contains_key(inst.target_module.as_str())
                    {
                        add_std_with_transitive(&inst.target_module, out);
                    } else {
                        collect(graph, &inst.target_module, false, visited, out);
                    }
                }
            }
        }

        self.graph
            .module_names
            .iter()
            .map(|mod_name| {
                let mut visited = HashSet::new();
                let mut out = HashSet::new();
                collect(self.graph, mod_name, true, &mut visited, &mut out);
                let mut sorted: Vec<String> = out.into_iter().collect();
                sorted.sort();
                sorted
            })
            .collect()
    }

    fn compute_module_visible_user_mods(&self) -> Vec<Vec<u16>> {
        fn collect(
            graph: &LoadedModuleGraph,
            extern_names: &HashMap<String, usize>,
            mod_name: &str,
            visited: &mut HashSet<String>,
            out: &mut HashSet<u16>,
        ) {
            if (is_standard_module(mod_name) && !graph.modules.contains_key(mod_name))
                || extern_names.contains_key(mod_name)
                || !visited.insert(mod_name.to_owned())
            {
                return;
            }
            let Some((mod_id, ast)) = graph.modules.get(mod_name) else {
                return;
            };
            out.insert(mod_id.0);
            for ext in &ast.extends {
                collect(graph, extern_names, ext, visited, out);
            }
            for item in &ast.items {
                if let ModuleItem::Instance(inst) = item
                    && inst.alias.is_none()
                    && !inst.is_local
                {
                    collect(graph, extern_names, &inst.target_module, visited, out);
                }
            }
        }

        self.graph
            .module_names
            .iter()
            .map(|mod_name| {
                let mut visited = HashSet::new();
                let mut out = HashSet::new();
                collect(
                    self.graph,
                    &self.extern_index_by_name,
                    mod_name,
                    &mut visited,
                    &mut out,
                );
                let mut sorted: Vec<u16> = out.into_iter().collect();
                sorted.sort_unstable();
                sorted
            })
            .collect()
    }

    fn create_inst_wrapper(
        &mut self,
        wrapper_name: String,
        internal_id: OpId,
    ) -> Result<OpId, SemaError> {
        let internal_op = &self.ops[usize::from(internal_id.0)];
        let span = internal_op.span;
        let module = internal_op.module;
        let level = internal_op.level;
        let inst_isolated = internal_op.inst_isolated;
        let inst_extra_params = internal_op.inst_extra_params;
        let overridable = internal_op.overridable && inst_extra_params == 0;
        let params: Vec<OpParam> = internal_op
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                Ok(OpParam {
                    local: LocalId(u16::try_from(i).map_err(|_| {
                        SemaError::new("Operator parameter overflow", Some(span), None)
                    })?),
                    name: p.name.clone(),
                    arity: p.arity,
                })
            })
            .collect::<Result<Vec<_>, SemaError>>()?;
        let args: Vec<HirExpr> = params
            .iter()
            .map(|p| HirExpr::LocalVar {
                local: p.local,
                span,
            })
            .collect();
        let wrapper_id =
            self.alloc_op_placeholder(wrapper_name, module, params, false, span, overridable)?;
        let slot = &mut self.ops[usize::from(wrapper_id.0)];
        slot.level = level;
        slot.is_inst_wrapper = true;
        slot.inst_isolated = inst_isolated;
        slot.inst_extra_params = inst_extra_params;
        slot.body = OpBody::Expr(HirExpr::OpCall {
            op: internal_id,
            args,
            span,
        });
        if let Some(&f_arity) = self.func_def_arity.get(&internal_id) {
            self.func_def_arity.insert(wrapper_id, f_arity);
        }
        if let Some(ast_expr) = self.op_ast_exprs.get(&internal_id).cloned() {
            self.op_ast_exprs.insert(wrapper_id, ast_expr);
        }
        if let Some(ast_info) = self.op_ast_defs.get(&internal_id).cloned() {
            self.op_ast_defs.insert(wrapper_id, ast_info);
        }
        Ok(wrapper_id)
    }

    fn wrap_inst_info(
        &mut self,
        prefix: &str,
        info: &mut InstInfo,
        skip_param_inst_in_let: bool,
    ) -> Result<(), SemaError> {
        if skip_param_inst_in_let && info.inst_params_len > 0 {
            return Ok(());
        }
        let mut op_names: Vec<String> = info.ops.keys().cloned().collect();
        op_names.sort();
        for name in op_names {
            let (internal_id, arity) = info.ops[&name];
            let internal_op = &self.ops[usize::from(internal_id.0)];
            if !internal_op.overridable && internal_op.inst_extra_params == 0 {
                continue;
            }
            let wrapper_id = self.create_inst_wrapper(format!("{prefix}!{name}"), internal_id)?;
            info.ops.insert(name, (wrapper_id, arity));
        }
        let mut sub_names: Vec<String> = info.sub_instances.keys().cloned().collect();
        sub_names.sort();
        for sub_name in sub_names {
            if let Some(mut sub_info) = info.sub_instances.remove(&sub_name) {
                let sub_prefix = format!("{prefix}!{sub_name}");
                self.wrap_inst_info(&sub_prefix, &mut sub_info, skip_param_inst_in_let)?;
                info.sub_instances.insert(sub_name, sub_info);
            }
        }
        Ok(())
    }

    fn alloc_op_placeholder(
        &mut self,
        name: String,
        module: ModuleId,
        params: Vec<OpParam>,
        is_recursive: bool,
        span: Span,
        overridable: bool,
    ) -> Result<OpId, SemaError> {
        let idx = u16::try_from(self.ops.len())
            .map_err(|_| SemaError::new("Operator table overflow", Some(span), None))?;
        let id = OpId(idx);
        self.ops.push(OpDef {
            id,
            name,
            module,
            params,
            is_recursive,
            level: OpLevel::Constant,
            span,
            body: OpBody::Expr(HirExpr::Bool(false)),
            overridable,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        Ok(id)
    }

    fn get_or_create_extern(
        &mut self,
        extern_idx: usize,
        name: &str,
        module: ModuleId,
        span: Span,
    ) -> Result<OpId, SemaError> {
        if let Some(existing) = self
            .extern_symbol_lookup
            .get(&extern_idx)
            .and_then(|m| m.get(name))
        {
            return Ok(existing.1);
        }
        let eid = ExternId(self.next_extern_id);
        self.next_extern_id = self
            .next_extern_id
            .checked_add(1)
            .ok_or_else(|| SemaError::new("External symbol table overflow", Some(span), None))?;
        let op_idx = u16::try_from(self.ops.len())
            .map_err(|_| SemaError::new("Operator table overflow", Some(span), None))?;
        let op_id = OpId(op_idx);
        self.ops.push(OpDef {
            id: op_id,
            name: name.to_owned(),
            module,
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span,
            body: OpBody::Extern(eid),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        self.extern_modules[extern_idx]
            .symbols
            .push((eid, op_id, name.to_owned()));
        self.extern_symbol_lookup
            .entry(extern_idx)
            .or_default()
            .insert(name.to_owned(), (eid, op_id));
        Ok(op_id)
    }

    fn compile_top_module(&mut self, mod_name: &str) -> Result<(), SemaError> {
        let is_root = mod_name == self.graph.root_module;
        let (mod_id, ast) = self.graph.modules[mod_name].clone();
        let mut scope = ModuleScope::new(mod_name, mod_id);

        for ext in &ast.extends {
            self.import_extends_into_scope(ext, &mut scope, true)?;
        }

        if scope.std_mods.contains("RealTime") && !scope.symbols.contains_key("now") {
            let vid = if let Some(&existing) = self.var_map.get("now") {
                existing
            } else {
                let vid = VarId(u16::try_from(self.vars.len()).map_err(|_| {
                    SemaError::new("Variable table overflow", Some(ast.span), None)
                })?);
                self.vars.push(VarDecl {
                    id: vid,
                    name: "now".to_owned(),
                    span: ast.span,
                });
                self.var_map.insert("now".to_owned(), vid);
                vid
            };
            let sym = Sym::Var(vid);
            scope.symbols.insert("now".to_owned(), sym.clone());
            scope.exported_symbols.insert("now".to_owned(), sym);
        }

        let mut recursive_pending: HashMap<String, (OpId, usize)> = HashMap::new();
        let embedded_std = is_embedded_standard_module(mod_name);
        for item in &ast.items {
            if embedded_std
                && let ModuleItem::OpDef(def) = item
                && let Some((bop, arity, _)) = std_module_builtin_override(mod_name, &def.name)
            {
                let sym = Sym::Builtin(bop, arity);
                scope.symbols.insert(def.name.clone(), sym.clone());
                if !def.is_local {
                    scope.exported_symbols.insert(def.name.clone(), sym);
                }
                continue;
            }
            self.lower_top_item(&ast, item, &mut scope, &mut recursive_pending, is_root)?;
        }

        if let Some((missing, (_, _))) = recursive_pending.into_iter().next() {
            return Err(SemaError::new(
                format!("RECURSIVE operator '{missing}' has no definition in module {mod_name}"),
                Some(ast.span),
                Some(mod_name.to_owned()),
            ));
        }

        self.exports_by_mod.insert(
            mod_name.to_owned(),
            ModuleExports {
                symbols: scope.exported_symbols,
                fact_symbols: scope.exported_fact_symbols,
                theorem_stmts: scope.exported_theorem_stmts,
                theorem_scopes: scope.exported_theorem_scopes,
                instances: scope.exported_instances,
                std_mods: scope.exported_std_mods,
                extern_indices: scope.extern_indices,
                ops: HashMap::new(),
            },
        );
        self.validated_uninst_mods.insert(mod_name.to_owned());
        Ok(())
    }

    fn import_extends_into_scope(
        &self,
        ext: &str,
        scope: &mut ModuleScope,
        export_inherited: bool,
    ) -> Result<(), SemaError> {
        if is_standard_module(ext) && !self.graph.modules.contains_key(ext) {
            scope.add_standard_module(ext);
            if export_inherited {
                scope.exported_std_mods.insert(ext.to_owned());
            }
            return Ok(());
        }
        if let Some(&ext_idx) = self.extern_index_by_name.get(ext) {
            if !scope.extern_indices.contains(&ext_idx) {
                scope.extern_indices.push(ext_idx);
            }
            return Ok(());
        }
        let exports = self.exports_by_mod.get(ext).ok_or_else(|| {
            SemaError::new(
                format!(
                    "Internal error: module '{ext}' not lowered before '{}'",
                    scope.mod_name
                ),
                None,
                Some(scope.mod_name.clone()),
            )
        })?;
        apply_module_exports(exports, scope, export_inherited, None);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn lower_top_item(
        &mut self,
        ast: &Module,
        item: &ModuleItem,
        scope: &mut ModuleScope,
        recursive_pending: &mut HashMap<String, (OpId, usize)>,
        is_root: bool,
    ) -> Result<(), SemaError> {
        match item {
            ModuleItem::Constants(decls, _) => {
                for c in decls {
                    if scope.instances.contains_key(&c.name)
                        || scope.is_imported_std_op(&c.name)
                        || matches!(
                            scope.symbols.get(&c.name),
                            Some(sym) if !matches!(sym, Sym::Const(..))
                        )
                    {
                        return Err(SemaError::new(
                            format!("Multiply-defined symbol '{}'", c.name),
                            Some(c.span),
                            Some(ast.name.clone()),
                        ));
                    }
                    let (cid, op_id, arity) = if let Some(&existing) = self.const_map.get(&c.name) {
                        if existing.2 != c.arity {
                            return Err(SemaError::new(
                                format!(
                                    "Constant '{}' redeclared with arity {} (was {})",
                                    c.name, c.arity, existing.2
                                ),
                                Some(c.span),
                                Some(ast.name.clone()),
                            ));
                        }
                        existing
                    } else {
                        let cid = ConstId(u16::try_from(self.constants.len()).map_err(|_| {
                            SemaError::new("Constant table overflow", Some(c.span), None)
                        })?);
                        let mut params = Vec::with_capacity(c.arity);
                        for i in 0..c.arity {
                            let lid = u16::try_from(i).map_err(|_| {
                                SemaError::new("Constant parameter overflow", Some(c.span), None)
                            })?;
                            params.push(OpParam {
                                local: LocalId(lid),
                                name: format!("_c{i}"),
                                arity: 0,
                            });
                        }
                        let op_id = self.alloc_op_placeholder(
                            c.name.clone(),
                            scope.mod_id,
                            params,
                            false,
                            c.span,
                            true,
                        )?;
                        self.ops[usize::from(op_id.0)].body = OpBody::Constant(cid);
                        self.constants.push(ConstDecl {
                            id: cid,
                            op_id,
                            name: c.name.clone(),
                            span: c.span,
                        });
                        self.const_map.insert(c.name.clone(), (cid, op_id, c.arity));
                        (cid, op_id, c.arity)
                    };
                    let sym = Sym::Const(cid, op_id, arity);
                    scope.symbols.insert(c.name.clone(), sym.clone());
                    scope.exported_symbols.insert(c.name.clone(), sym);
                }
            }
            ModuleItem::Variables(decls, _) => {
                for v in decls {
                    if scope.instances.contains_key(&v.name)
                        || scope.is_imported_std_op(&v.name)
                        || matches!(
                            scope.symbols.get(&v.name),
                            Some(sym) if !matches!(sym, Sym::Var(..))
                        )
                    {
                        return Err(SemaError::new(
                            format!("Multiply-defined symbol '{}'", v.name),
                            Some(v.span),
                            Some(ast.name.clone()),
                        ));
                    }
                    let vid = if let Some(&existing) = self.var_map.get(&v.name) {
                        existing
                    } else {
                        let vid = VarId(u16::try_from(self.vars.len()).map_err(|_| {
                            SemaError::new("Variable table overflow", Some(v.span), None)
                        })?);
                        self.vars.push(VarDecl {
                            id: vid,
                            name: v.name.clone(),
                            span: v.span,
                        });
                        self.var_map.insert(v.name.clone(), vid);
                        vid
                    };
                    let sym = Sym::Var(vid);
                    scope.symbols.insert(v.name.clone(), sym.clone());
                    scope.exported_symbols.insert(v.name.clone(), sym);
                }
            }
            ModuleItem::Recursive(decls, _) => {
                for r in decls {
                    if scope.symbols.contains_key(&r.name)
                        || scope.instances.contains_key(&r.name)
                        || recursive_pending.contains_key(&r.name)
                        || scope.is_imported_std_op(&r.name)
                    {
                        return Err(SemaError::new(
                            format!("Duplicate declaration of '{}'", r.name),
                            Some(r.span),
                            Some(ast.name.clone()),
                        ));
                    }
                    let placeholder_params: Vec<OpParam> = (0..r.arity)
                        .map(|i| OpParam {
                            name: format!("__rec_p{i}"),
                            arity: 0,
                            local: LocalId(0),
                        })
                        .collect();
                    let op_id = self.alloc_op_placeholder(
                        r.name.clone(),
                        scope.mod_id,
                        placeholder_params,
                        true,
                        r.span,
                        true,
                    )?;
                    recursive_pending.insert(r.name.clone(), (op_id, r.arity));
                    let sym = Sym::Op(op_id, r.arity);
                    scope.symbols.insert(r.name.clone(), sym.clone());
                    scope.exported_symbols.insert(r.name.clone(), sym);
                }
            }
            ModuleItem::Assume(assume) => {
                let expr = self.lower_expr_in_scope(scope, &assume.expr)?;
                let span = expr.span().unwrap_or_else(|| assume.expr.span());
                self.assumes.push(AssumeDef {
                    name: assume.name.clone(),
                    expr: expr.clone(),
                    span,
                });
                if let Some(name) = &assume.name {
                    if scope.symbols.contains_key(name)
                        || scope.instances.contains_key(name)
                        || recursive_pending.contains_key(name)
                        || scope.is_imported_std_op(name)
                    {
                        return Err(SemaError::new(
                            format!("Duplicate definition of '{name}' in module {}", ast.name),
                            Some(assume.span),
                            Some(ast.name.clone()),
                        ));
                    }
                    let op_id = self.alloc_op_placeholder(
                        name.clone(),
                        scope.mod_id,
                        Vec::new(),
                        false,
                        assume.span,
                        true,
                    )?;
                    self.ops[usize::from(op_id.0)].body = OpBody::Expr(expr);
                    self.op_ast_exprs.insert(op_id, assume.expr.clone());
                    self.op_ast_defs.insert(
                        op_id,
                        OpAstInfo {
                            extra_params: Vec::new(),
                            params: Vec::new(),
                            body: assume.expr.clone(),
                            scope: Arc::new(scope.snapshot()),
                            mod_name: ast.name.clone(),
                            mod_id: scope.mod_id,
                        },
                    );
                    let sym = Sym::Op(op_id, 0);
                    scope.symbols.insert(name.clone(), sym.clone());
                    scope.exported_symbols.insert(name.clone(), sym);
                    scope.fact_symbols.insert(name.clone());
                    scope.exported_fact_symbols.insert(name.clone());
                }
            }
            ModuleItem::Theorem(thm) => {
                self.lower_theorem_item(
                    thm,
                    None,
                    &[],
                    scope,
                    recursive_pending,
                    &ast.name,
                    false,
                    false,
                    false,
                )?;
            }
            ModuleItem::UseHide(uh) => {
                self.validate_use_hide(uh, scope, &[], &ast.name)?;
            }
            ModuleItem::OpDef(def) => {
                self.lower_op_def(
                    def,
                    None,
                    &[],
                    scope,
                    recursive_pending,
                    !def.is_local,
                    false,
                    false,
                )?;
            }
            ModuleItem::FuncDef(fdef) => {
                self.lower_func_def(
                    fdef,
                    None,
                    &[],
                    scope,
                    recursive_pending,
                    !fdef.is_local,
                    false,
                    false,
                )?;
            }
            ModuleItem::Instance(inst) => {
                let _ = self.lower_instance_decl(
                    inst,
                    scope,
                    None,
                    &[],
                    InstanceLowerOptions {
                        hidden_local: !is_root && inst.is_local && inst.alias.is_some(),
                        capture_outer_params: false,
                        parent_isolated: false,
                        in_let: false,
                        unnamed_local_wrap: !is_root && inst.is_local && inst.alias.is_none(),
                    },
                )?;
            }
            ModuleItem::Submodule(sub) => {
                if scope.submodules.contains_key(&sub.name) {
                    return Err(SemaError::new(
                        format!("Duplicate submodule '{}' in module {}", sub.name, ast.name),
                        Some(sub.span),
                        Some(ast.name.clone()),
                    ));
                }
                let snap = scope.snapshot();
                self.validate_submodule(sub, scope.mod_id, &snap)?;
                scope.submodules.insert(
                    sub.name.clone(),
                    SubmoduleEntry {
                        mod_id: scope.mod_id,
                        ast: sub.as_ref().clone(),
                        parent_snap: snap,
                    },
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_func_def(
        &mut self,
        fdef: &FuncDefAst,
        name_prefix: Option<&str>,
        extra_params: &[OpParamAst],
        scope: &mut ModuleScope,
        recursive_pending: &mut HashMap<String, (OpId, usize)>,
        export: bool,
        hidden_local: bool,
        inst_isolated: bool,
    ) -> Result<(), SemaError> {
        let is_local_effective = fdef.is_local || hidden_local;
        let overridable = !is_local_effective && extra_params.is_empty();
        let extra_len_u16 = u16::try_from(extra_params.len())
            .map_err(|_| SemaError::new("Operator parameter overflow", Some(fdef.span), None))?;
        let full_name = match (name_prefix, is_local_effective) {
            (Some(prefix), false) => format!("{prefix}!$impl!{}", fdef.name),
            (Some(prefix), true) => format!("{prefix}!LOCAL!{}", fdef.name),
            (None, true) => format!("{}!LOCAL!{}", scope.mod_name, fdef.name),
            (None, false) => fdef.name.clone(),
        };

        let (op_id, is_rec) =
            if let Some((id, expected_arity)) = recursive_pending.remove(&fdef.name) {
                if expected_arity != 0 {
                    return Err(SemaError::new(
                        format!(
                            "RECURSIVE arity mismatch for '{}': expected {expected_arity}, found 0",
                            fdef.name
                        ),
                        Some(fdef.span),
                        Some(scope.mod_name.clone()),
                    ));
                }
                (id, true)
            } else {
                if scope.symbols.contains_key(&fdef.name)
                    || scope.instances.contains_key(&fdef.name)
                    || scope.is_imported_std_op(&fdef.name)
                {
                    return Err(SemaError::new(
                        format!(
                            "Duplicate definition of '{}' in module {}",
                            fdef.name, scope.mod_name
                        ),
                        Some(fdef.span),
                        Some(scope.mod_name.clone()),
                    ));
                }
                let id = self.alloc_op_placeholder(
                    full_name.clone(),
                    scope.mod_id,
                    Vec::new(),
                    false,
                    fdef.span,
                    overridable,
                )?;
                (id, false)
            };

        let mut expr_ctx = ExprLowerer::new(self, scope);
        expr_ctx.owner_op = Some(op_id);
        let hir_params = Self::bind_op_params(
            &mut expr_ctx,
            extra_params,
            extra_params.len(),
            is_rec,
            &fdef.name,
            fdef.span,
            &scope.mod_name,
        )?;
        let body = expr_ctx.lower_func_def_body(
            &fdef.name,
            &fdef.binders,
            &fdef.body,
            fdef.span,
            is_rec,
        )?;
        let param_constraints = expr_ctx.param_level_constraints;
        for (idx, p) in hir_params.iter().enumerate() {
            if let Some(&max_lvl) = param_constraints.get(&p.local) {
                self.param_level_constraints.push((op_id, idx, max_lvl));
            }
        }
        self.func_def_arity.insert(op_id, fdef.binders.len());

        let slot = &mut self.ops[usize::from(op_id.0)];
        slot.name = full_name;
        slot.params = hir_params;
        slot.is_recursive = is_rec;
        slot.span = fdef.span;
        slot.body = OpBody::Expr(body);
        slot.overridable = overridable;
        slot.inst_extra_params = extra_len_u16;
        slot.is_inst_wrapper = false;
        slot.inst_isolated = inst_isolated;

        let sym = if extra_params.is_empty() {
            Sym::Op(op_id, 0)
        } else {
            Sym::InstOp {
                op: op_id,
                declared_arity: 0,
                implicit_params: extra_params.len(),
            }
        };
        scope.symbols.insert(fdef.name.clone(), sym.clone());
        if export && !fdef.is_local {
            scope.exported_symbols.insert(fdef.name.clone(), sym);
        } else if fdef.is_local {
            scope.exported_symbols.remove(&fdef.name);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_op_def(
        &mut self,
        def: &OpDefAst,
        name_prefix: Option<&str>,
        extra_params: &[OpParamAst],
        scope: &mut ModuleScope,
        recursive_pending: &mut HashMap<String, (OpId, usize)>,
        export: bool,
        hidden_local: bool,
        inst_isolated: bool,
    ) -> Result<(), SemaError> {
        check_unique_names(
            def.params.iter().map(|p| (p.name.as_str(), p.span)),
            "parameter",
            &scope.mod_name,
        )?;
        let mut combined_params = Vec::with_capacity(extra_params.len() + def.params.len());
        combined_params.extend_from_slice(extra_params);
        combined_params.extend_from_slice(&def.params);
        let is_local_effective = def.is_local || hidden_local;
        let overridable = !is_local_effective && extra_params.is_empty();
        let extra_len_u16 = u16::try_from(extra_params.len())
            .map_err(|_| SemaError::new("Operator parameter overflow", Some(def.span), None))?;
        let full_name = match (name_prefix, is_local_effective) {
            (Some(prefix), false) => format!("{prefix}!$impl!{}", def.name),
            (Some(prefix), true) => format!("{prefix}!LOCAL!{}", def.name),
            (None, true) => format!("{}!LOCAL!{}", scope.mod_name, def.name),
            (None, false) => def.name.clone(),
        };

        let (op_id, is_rec) = if let Some((id, expected_arity)) =
            recursive_pending.remove(&def.name)
        {
            if expected_arity != def.params.len() {
                return Err(SemaError::new(
                    format!(
                        "RECURSIVE arity mismatch for '{}': expected {expected_arity}, found {}",
                        def.name,
                        def.params.len()
                    ),
                    Some(def.span),
                    Some(scope.mod_name.clone()),
                ));
            }
            (id, true)
        } else {
            if scope.symbols.contains_key(&def.name)
                || scope.instances.contains_key(&def.name)
                || scope.is_imported_std_op(&def.name)
            {
                return Err(SemaError::new(
                    format!(
                        "Duplicate definition of '{}' in module {}",
                        def.name, scope.mod_name
                    ),
                    Some(def.span),
                    Some(scope.mod_name.clone()),
                ));
            }
            let id = self.alloc_op_placeholder(
                full_name.clone(),
                scope.mod_id,
                Vec::new(),
                false,
                def.span,
                overridable,
            )?;
            (id, false)
        };

        let mut expr_ctx = ExprLowerer::new(self, scope);
        expr_ctx.owner_op = Some(op_id);
        let hir_params = Self::bind_op_params(
            &mut expr_ctx,
            &combined_params,
            extra_params.len(),
            is_rec,
            &def.name,
            def.span,
            &scope.mod_name,
        )?;
        let body = expr_ctx.lower_expr(&def.body)?;
        let param_constraints = expr_ctx.param_level_constraints;
        for (idx, p) in hir_params.iter().enumerate() {
            if let Some(&max_lvl) = param_constraints.get(&p.local) {
                self.param_level_constraints.push((op_id, idx, max_lvl));
            }
        }

        let slot = &mut self.ops[usize::from(op_id.0)];
        slot.name = full_name;
        slot.params = hir_params;
        slot.is_recursive = is_rec;
        slot.span = def.span;
        slot.body = OpBody::Expr(body);
        slot.overridable = overridable;
        slot.inst_extra_params = extra_len_u16;
        slot.is_inst_wrapper = false;
        slot.inst_isolated = inst_isolated;
        slot.is_plain_literal = def.params.is_empty()
            && matches!(
                unwrap_expr_parens(&def.body),
                Expr::Int(_, _) | Expr::Str(_, _)
            );

        let sym = if extra_params.is_empty() {
            Sym::Op(op_id, def.params.len())
        } else {
            Sym::InstOp {
                op: op_id,
                declared_arity: def.params.len(),
                implicit_params: extra_params.len(),
            }
        };
        self.op_ast_exprs.insert(op_id, def.body.clone());
        self.op_ast_defs.insert(
            op_id,
            OpAstInfo {
                extra_params: extra_params
                    .iter()
                    .map(|p| (p.name.clone(), p.arity))
                    .collect(),
                params: def
                    .params
                    .iter()
                    .map(|p| (p.name.clone(), p.arity))
                    .collect(),
                body: def.body.clone(),
                scope: Arc::new(scope.snapshot()),
                mod_name: scope.mod_name.clone(),
                mod_id: scope.mod_id,
            },
        );
        scope.symbols.insert(def.name.clone(), sym.clone());
        if export && !def.is_local {
            scope.exported_symbols.insert(def.name.clone(), sym);
        } else if def.is_local {
            scope.exported_symbols.remove(&def.name);
        }
        Ok(())
    }

    fn bind_op_params(
        expr_ctx: &mut ExprLowerer<'_, '_>,
        combined_params: &[OpParamAst],
        extra_len: usize,
        is_rec: bool,
        def_name: &str,
        span: Span,
        mod_name: &str,
    ) -> Result<Vec<OpParam>, SemaError> {
        let mut hir_params = Vec::with_capacity(combined_params.len());
        for (i, p) in combined_params.iter().enumerate() {
            let local = expr_ctx.alloc_local();
            if i < extra_len {
                // Keep implicit INSTANCE parameters separate so they never shadow
                // target-module symbols or explicit WITH substitutions.
                expr_ctx
                    .instance_param_locals
                    .push((p.name.clone(), local, p.arity));
            } else {
                if !is_rec && p.name == def_name {
                    return Err(SemaError::new(
                        format!("Multiply-defined symbol '{}'", p.name),
                        Some(span),
                        Some(mod_name.to_owned()),
                    ));
                }
                expr_ctx.check_local_binding(&p.name, span)?;
                expr_ctx.push_local(p.name.clone(), local, p.arity);
            }
            hir_params.push(OpParam {
                local,
                name: p.name.clone(),
                arity: p.arity,
            });
        }
        Ok(hir_params)
    }

    fn ensure_uninstantiated_submodules_validated(
        &mut self,
        target_chain: &[String],
    ) -> Result<(), SemaError> {
        let needs_validation = target_chain.iter().any(|m| {
            !self.validated_uninst_mods.contains(m)
                && self.graph.modules.get(m.as_str()).is_some_and(|(_, ast)| {
                    ast.items
                        .iter()
                        .any(|it| matches!(it, ModuleItem::Submodule(_) | ModuleItem::Assume(_)))
                })
        });
        if !needs_validation {
            return Ok(());
        }
        let cp = self.checkpoint();
        let saved_exports = self.exports_by_mod.clone();
        let res = (|| -> Result<(), SemaError> {
            let mut keep_consts: HashSet<String> = HashSet::new();
            let mut keep_vars: HashSet<String> = HashSet::new();
            for m in target_chain {
                if let Some(exp) = self.exports_by_mod.get(m.as_str()) {
                    for (k, sym) in &exp.symbols {
                        match sym {
                            Sym::Const(..) => {
                                keep_consts.insert(k.clone());
                            }
                            Sym::Var(_) => {
                                keep_vars.insert(k.clone());
                            }
                            _ => {}
                        }
                    }
                }
            }
            self.const_map.retain(|k, _| keep_consts.contains(k));
            self.var_map.retain(|k, _| keep_vars.contains(k));
            for m in target_chain {
                if !self.validated_uninst_mods.contains(m)
                    && !self.exports_by_mod.contains_key(m.as_str())
                    && self.graph.modules.contains_key(m.as_str())
                {
                    self.compile_top_module(m)?;
                }
            }
            if self.assumes.len() > cp.assumes_len {
                let mut tmp_spec = CompiledSpec {
                    root_module: target_chain.last().cloned().unwrap_or_default(),
                    module_names: self.graph.module_names.clone(),
                    module_std_mods: Vec::new(),
                    module_visible_user_mods: Vec::new(),
                    strings: Vec::new(),
                    vars: self.vars.clone(),
                    constants: self.constants.clone(),
                    declared_atoms: Vec::new(),
                    ops: self.ops.clone(),
                    assumes: self.assumes[cp.assumes_len..].to_vec(),
                    extern_modules: Vec::new(),
                    theorem_ops: Vec::new(),
                    default_init: None,
                    default_next: None,
                    default_spec: None,
                };
                compute_fixed_point_levels(&mut tmp_spec);
                validate_higher_order_args(
                    &tmp_spec,
                    &self.with_rhs_checks,
                    cp.ops_len,
                    cp.with_rhs_checks_len,
                )?;
                validate_prime_and_unchanged_levels(
                    &tmp_spec,
                    &self.with_rhs_checks,
                    &self.proof_level_checks,
                    &self.param_level_constraints,
                    &self.recursive_locals,
                    &self.theorem_op_ids,
                    cp.ops_len,
                    cp.with_rhs_checks_len,
                    cp.proof_level_checks_len,
                )?;
            }
            Ok(())
        })();
        self.exports_by_mod = saved_exports;
        self.restore(cp);
        res
    }

    fn is_instance_target_constant(
        &mut self,
        target_name: &str,
        target_chain: &[String],
        parent_scope: &ModuleScope,
        outer_extra_params: &[OpParamAst],
        target_has_vars: bool,
        is_parameterized_inst: bool,
    ) -> Result<(bool, bool), SemaError> {
        if target_has_vars {
            return Ok((false, false));
        }
        let has_builtin_realtime = target_chain.iter().any(|m_name| {
            let exts = if let Some(entry) = parent_scope.submodules.get(m_name) {
                &entry.ast.extends
            } else if let Some((_, ast)) = self.graph.modules.get(m_name) {
                &ast.extends
            } else {
                return false;
            };
            exts.iter().any(|ext| {
                ext == "RealTime"
                    && !self.graph.modules.contains_key("RealTime")
                    && !parent_scope.submodules.contains_key("RealTime")
            })
        });
        if has_builtin_realtime {
            return Ok((false, false));
        }
        let has_submod_in_chain = target_chain
            .iter()
            .any(|m| parent_scope.submodules.contains_key(m));
        if !has_submod_in_chain
            && let Some(&cached) = self
                .mod_is_constant_cache
                .get(&(target_name.to_owned(), is_parameterized_inst))
        {
            return Ok(cached);
        }

        let cp = self.checkpoint();
        let saved_collect = std::mem::replace(&mut self.collect_proof_defines, false);
        self.checking_const_depth += 1;
        let probe_extra = if has_submod_in_chain {
            outer_extra_params
        } else {
            &[]
        };
        let res = self.is_instance_target_constant_inner(
            target_name,
            target_chain,
            parent_scope,
            probe_extra,
            cp.with_rhs_checks_len,
            is_parameterized_inst,
        );
        self.checking_const_depth -= 1;
        self.collect_proof_defines = saved_collect;
        self.restore(cp);

        if let Ok(is_const) = res
            && !has_submod_in_chain
        {
            self.mod_is_constant_cache
                .insert((target_name.to_owned(), is_parameterized_inst), is_const);
        }
        res
    }

    fn is_instance_target_constant_inner(
        &mut self,
        target_name: &str,
        target_chain: &[String],
        parent_scope: &ModuleScope,
        probe_extra_params: &[OpParamAst],
        start_with_idx: usize,
        is_parameterized_inst: bool,
    ) -> Result<(bool, bool), SemaError> {
        self.const_map.clear();
        self.var_map.clear();
        let parent_snap = parent_scope.snapshot();
        let explicit_subs = HashMap::new();
        let mut state = InstanceBuildState {
            target_name,
            full_prefix: None,
            has_prefix: false,
            hidden_local: false,
            force_local_isolated: false,
            target_is_constant: true,
            allow_bare_param_passthrough: false,
            is_parameterized_inst,
            inst_params_start: probe_extra_params.len(),
            collect_probe_targets: true,
            probe_const_dummies: true,
            probe_saw_realtime: false,
            probe_submod_ranges: Vec::new(),
            probe_dummy_const_ids: HashSet::new(),
            probe_target_ops: Vec::new(),
            probe_assume_ops: Vec::new(),
            probe_target_exprs: Vec::new(),
            probe_with_rhs_indices: Vec::new(),
            probe_proof_define_indices: Vec::new(),
            bare_param_passthrough_ops: HashSet::new(),
            enabled_scope: None,
            next_enabled_slot: 0,
            extra_params: probe_extra_params,
            own_params_start: 0,
            explicit_subs: &explicit_subs,
            matched_subs: HashSet::new(),
            parent_snap: &parent_snap,
            submodules: parent_scope.submodules.clone(),
            per_mod_exports: HashMap::new(),
            per_mod_isolated: HashMap::new(),
            exported_ops: HashMap::new(),
            exported_builtins: HashMap::new(),
            exported_unrunnable_thms: HashSet::new(),
            exported_fact_symbols: HashSet::new(),
            exported_theorems: HashMap::new(),
            exported_theorem_scopes: HashMap::new(),
            exported_sub_insts: HashMap::new(),
            exported_std_mods: HashSet::new(),
        };
        for chain_mod in target_chain {
            self.lower_instance_chain_module(chain_mod, &mut state)?;
        }
        if state.probe_saw_realtime {
            return Ok((false, false));
        }
        self.evaluate_probe_target_constantness(target_name, &state, start_with_idx)
    }

    #[allow(clippy::too_many_lines)]
    fn evaluate_probe_target_constantness(
        &self,
        target_name: &str,
        state: &InstanceBuildState<'_>,
        start_with_idx: usize,
    ) -> Result<(bool, bool), SemaError> {
        let mut tmp_spec = CompiledSpec {
            root_module: target_name.to_owned(),
            module_names: self.graph.module_names.clone(),
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: self.vars.clone(),
            constants: self.constants.clone(),
            declared_atoms: Vec::new(),
            ops: self.ops.clone(),
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        compute_fixed_point_levels(&mut tmp_spec);
        let (sigs, with_checks_by_let) = compute_op_level_sigs(
            &tmp_spec,
            &self.with_rhs_checks,
            &self.param_level_constraints,
            &self.recursive_locals,
            &self.theorem_op_ids,
            start_with_idx,
        )?;
        let mut assume_is_constant = true;
        for op_id in &state.probe_assume_ops {
            if sigs[usize::from(op_id.0)].body_level > OpLevel::Constant {
                assume_is_constant = false;
                break;
            }
        }
        if assume_is_constant {
            for expr in &state.probe_target_exprs {
                let mut ctx = LevelCheckCtx::new(&tmp_spec, &sigs, false);
                ctx.with_checks_by_let = Some(&with_checks_by_let);
                ctx.recursive_locals = Some(&self.recursive_locals);
                if ctx.eval(expr)?.level > OpLevel::Constant {
                    assume_is_constant = false;
                    break;
                }
            }
        }
        let allow_bare = state.is_parameterized_inst && assume_is_constant;
        if !assume_is_constant {
            return Ok((false, false));
        }
        for op_id in &state.probe_target_ops {
            if sigs[usize::from(op_id.0)].body_level > OpLevel::Constant {
                return Ok((false, allow_bare));
            }
        }
        for &w_idx in &state.probe_with_rhs_indices {
            let check = &self.with_rhs_checks[w_idx];
            let mut ctx = LevelCheckCtx::new(&tmp_spec, &sigs, false);
            ctx.with_checks_by_let = Some(&with_checks_by_let);
            ctx.recursive_locals = Some(&self.recursive_locals);
            for p in &check.params {
                ctx.active_param_max.insert(p.local, OpLevel::Temporal);
                if p.arity > 0 {
                    ctx.active_ho_arg_level
                        .insert(p.local, vec![OpLevel::Constant; p.arity]);
                    ctx.active_ho_arg_deps
                        .insert(p.local, vec![HashSet::new(); p.arity]);
                }
            }
            if ctx.eval(&check.expr)?.level > OpLevel::Constant {
                return Ok((false, allow_bare));
            }
        }
        for &d_idx in &state.probe_proof_define_indices {
            let mut ctx = LevelCheckCtx::new(&tmp_spec, &sigs, false);
            ctx.with_checks_by_let = Some(&with_checks_by_let);
            ctx.recursive_locals = Some(&self.recursive_locals);
            if ctx.eval(&self.proof_define_exprs[d_idx])?.level > OpLevel::Constant {
                return Ok((false, allow_bare));
            }
        }
        if !state.probe_dummy_const_ids.is_empty() {
            for (op_range, with_range) in &state.probe_submod_ranges {
                let mut has_temporal = false;
                let mut uses_const = false;
                let mut visited = HashSet::new();
                for op_idx in op_range.clone() {
                    if let Some(sig) = sigs.get(op_idx)
                        && sig.body_level == OpLevel::Temporal
                    {
                        has_temporal = true;
                    }
                    if let Some(OpBody::Expr(expr)) = tmp_spec.ops.get(op_idx).map(|o| &o.body)
                        && expr_transitively_uses_const(
                            &tmp_spec.ops,
                            expr,
                            &state.probe_dummy_const_ids,
                            &mut visited,
                        )
                    {
                        uses_const = true;
                    }
                }
                for w_idx in with_range.clone() {
                    if let Some(check) = self.with_rhs_checks.get(w_idx) {
                        let mut ctx = LevelCheckCtx::new(&tmp_spec, &sigs, false);
                        ctx.with_checks_by_let = Some(&with_checks_by_let);
                        ctx.recursive_locals = Some(&self.recursive_locals);
                        for p in &check.params {
                            ctx.active_param_max.insert(p.local, OpLevel::Temporal);
                            if p.arity > 0 {
                                ctx.active_ho_arg_level
                                    .insert(p.local, vec![OpLevel::Constant; p.arity]);
                                ctx.active_ho_arg_deps
                                    .insert(p.local, vec![HashSet::new(); p.arity]);
                            }
                        }
                        if ctx.eval(&check.expr)?.level == OpLevel::Temporal {
                            has_temporal = true;
                        }
                        if expr_transitively_uses_const(
                            &tmp_spec.ops,
                            &check.expr,
                            &state.probe_dummy_const_ids,
                            &mut visited,
                        ) {
                            uses_const = true;
                        }
                    }
                }
                if has_temporal && uses_const {
                    return Ok((false, allow_bare));
                }
            }
        }
        Ok((true, false))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_instance_decl(
        &mut self,
        inst: &InstanceDeclAst,
        parent_scope: &mut ModuleScope,
        parent_prefix: Option<&str>,
        outer_extra_params: &[OpParamAst],
        opts: InstanceLowerOptions,
    ) -> Result<LoweredInstanceResult, SemaError> {
        let saved_collect_proof_defines = std::mem::replace(&mut self.collect_proof_defines, false);
        let res = self.lower_instance_decl_inner(
            inst,
            parent_scope,
            parent_prefix,
            outer_extra_params,
            opts,
        );
        self.collect_proof_defines = saved_collect_proof_defines;
        res
    }

    #[allow(clippy::too_many_lines)]
    fn lower_instance_decl_inner(
        &mut self,
        inst: &InstanceDeclAst,
        parent_scope: &mut ModuleScope,
        parent_prefix: Option<&str>,
        outer_extra_params: &[OpParamAst],
        opts: InstanceLowerOptions,
    ) -> Result<LoweredInstanceResult, SemaError> {
        let target_name = &inst.target_module;
        if is_standard_module(target_name) && !self.graph.modules.contains_key(target_name.as_str())
        {
            if inst.alias.is_none() && !opts.hidden_local {
                parent_scope.add_standard_module(target_name);
                if !inst.is_local {
                    parent_scope.exported_std_mods.insert(target_name.clone());
                }
                return Ok((HashMap::new(), Vec::new()));
            }
            return self.lower_std_module_instance(
                inst,
                parent_scope,
                parent_prefix,
                opts.hidden_local || opts.in_let,
            );
        }
        if !parent_scope.submodules.contains_key(target_name)
            && !self.graph.modules.contains_key(target_name)
        {
            return Err(SemaError::new(
                format!(
                    "Cannot find source file for module {target_name} imported in module {}.",
                    parent_scope.mod_name
                ),
                Some(inst.span),
                Some(parent_scope.mod_name.clone()),
            ));
        }

        let mut target_chain = Vec::new();
        let mut visited = HashSet::new();
        self.collect_target_extends(
            target_name,
            &parent_scope.submodules,
            &mut visited,
            &mut target_chain,
        );

        let full_prefix = match (parent_prefix, &inst.alias) {
            (Some(p), Some(a)) => Some(format!("{p}!{a}")),
            (None, Some(a)) => Some(a.clone()),
            (p, None) => p.map(str::to_owned),
        };
        let parent_snap = parent_scope.snapshot();
        let mut explicit_subs: HashMap<String, (Expr, ModuleScopeSnapshot)> = HashMap::new();
        for (lhs, rhs, sub_span) in &inst.substitutions {
            if explicit_subs
                .insert(lhs.clone(), (rhs.clone(), parent_snap.clone()))
                .is_some()
            {
                return Err(SemaError::new(
                    format!(
                        "Multiple substitutions for '{lhs}' in WITH clause of INSTANCE {target_name}"
                    ),
                    Some(*sub_span),
                    Some(parent_scope.mod_name.clone()),
                ));
            }
        }

        check_unique_names(
            inst.params.iter().map(|p| (p.name.as_str(), p.span)),
            "parameter",
            &parent_scope.mod_name,
        )?;
        for p in &inst.params {
            if parent_scope.symbols.contains_key(&p.name)
                || parent_scope.instances.contains_key(&p.name)
                || parent_scope.let_instances.contains_key(&p.name)
            {
                return Err(SemaError::new(
                    format!(
                        "Multiply-defined symbol '{}' in INSTANCE parameter list",
                        p.name
                    ),
                    Some(p.span),
                    Some(parent_scope.mod_name.clone()),
                ));
            }
        }

        let mut combined_extra = Vec::with_capacity(outer_extra_params.len() + inst.params.len());
        combined_extra.extend_from_slice(outer_extra_params);
        combined_extra.extend_from_slice(&inst.params);
        let own_params_start = if opts.capture_outer_params {
            0
        } else {
            outer_extra_params.len()
        };

        let target_var_count: usize = target_chain
            .iter()
            .map(|m_name| {
                let items = if let Some(entry) = parent_scope.submodules.get(m_name) {
                    &entry.ast.items
                } else if let Some((_, ast)) = self.graph.modules.get(m_name) {
                    &ast.items
                } else {
                    return 0;
                };
                items
                    .iter()
                    .filter_map(|it| match it {
                        ModuleItem::Variables(decls, _) => Some(decls.len()),
                        _ => None,
                    })
                    .sum()
            })
            .sum();
        let target_has_vars = target_var_count > 0;
        let is_parameterized_inst = !inst.params.is_empty();
        let (target_is_constant, allow_bare_param_passthrough) = self.is_instance_target_constant(
            target_name,
            &target_chain,
            parent_scope,
            outer_extra_params,
            target_has_vars,
            is_parameterized_inst,
        )?;
        if self.checking_const_depth == 0 {
            self.ensure_uninstantiated_submodules_validated(&target_chain)?;
        }
        let enabled_scope = if target_has_vars {
            let sid = self.next_enabled_scope_id;
            self.next_enabled_scope_id += 1;
            let nvars = u16::try_from(target_var_count).map_err(|_| {
                SemaError::new(
                    "Instanced module variable count exceeds u16",
                    Some(inst.span),
                    Some(parent_scope.mod_name.clone()),
                )
            })?;
            Some((sid, nvars))
        } else {
            None
        };

        let mut state = InstanceBuildState {
            target_name,
            full_prefix: full_prefix.as_deref(),
            has_prefix: inst.alias.is_some() || parent_prefix.is_some(),
            hidden_local: opts.hidden_local,
            force_local_isolated: inst.alias.is_none() && inst.is_local,
            target_is_constant,
            allow_bare_param_passthrough,
            is_parameterized_inst,
            inst_params_start: outer_extra_params.len(),
            collect_probe_targets: false,
            probe_const_dummies: false,
            probe_saw_realtime: false,
            probe_submod_ranges: Vec::new(),
            probe_dummy_const_ids: HashSet::new(),
            probe_target_ops: Vec::new(),
            probe_assume_ops: Vec::new(),
            probe_target_exprs: Vec::new(),
            probe_with_rhs_indices: Vec::new(),
            probe_proof_define_indices: Vec::new(),
            bare_param_passthrough_ops: HashSet::new(),
            enabled_scope,
            next_enabled_slot: 0,
            extra_params: &combined_extra,
            own_params_start,
            explicit_subs: &explicit_subs,
            matched_subs: HashSet::new(),
            parent_snap: &parent_snap,
            submodules: parent_scope.submodules.clone(),
            per_mod_exports: HashMap::new(),
            per_mod_isolated: HashMap::new(),
            exported_ops: HashMap::new(),
            exported_builtins: HashMap::new(),
            exported_unrunnable_thms: HashSet::new(),
            exported_fact_symbols: HashSet::new(),
            exported_theorems: HashMap::new(),
            exported_theorem_scopes: HashMap::new(),
            exported_sub_insts: HashMap::new(),
            exported_std_mods: HashSet::new(),
        };
        for chain_mod in &target_chain {
            self.lower_instance_chain_module(chain_mod, &mut state)?;
        }
        for (lhs, _, sub_span) in &inst.substitutions {
            if !state.matched_subs.contains(lhs) {
                return Err(SemaError::new(
                    format!("Unknown symbol '{lhs}' in WITH clause of INSTANCE {target_name}"),
                    Some(*sub_span),
                    Some(parent_scope.mod_name.clone()),
                ));
            }
        }

        let res = if let Some(alias) = &inst.alias {
            if parent_scope.symbols.contains_key(alias)
                || parent_scope.instances.contains_key(alias)
            {
                return Err(SemaError::new(
                    format!(
                        "Multiply-defined symbol '{alias}' in INSTANCE of module {target_name}"
                    ),
                    Some(inst.span),
                    Some(parent_scope.mod_name.clone()),
                ));
            }
            let mut info = InstInfo {
                inst_params_len: inst.params.len(),
                outer_implicit_params: outer_extra_params.len(),
                ops: state.exported_ops,
                unrunnable_theorems: state.exported_unrunnable_thms,
                fact_symbols: state.exported_fact_symbols,
                theorems: state.exported_theorems,
                theorem_scopes: state.exported_theorem_scopes,
                sub_instances: state.exported_sub_insts,
            };
            if parent_prefix.is_none() && !opts.hidden_local {
                self.wrap_inst_info(alias, &mut info, false)?;
            } else if opts.in_let {
                let let_prefix = full_prefix.as_deref().unwrap_or(alias.as_str());
                self.wrap_inst_info(let_prefix, &mut info, true)?;
            }
            parent_scope.instances.insert(alias.clone(), info.clone());
            if !inst.is_local {
                parent_scope.exported_instances.insert(alias.clone(), info);
            }
            (HashMap::new(), vec![alias.clone()])
        } else {
            let can_wrap_unnamed = !opts.hidden_local;
            let needs_unnamed_wrap = can_wrap_unnamed
                && state.exported_ops.iter().any(|(_, &(op_id, _))| {
                    let op = &self.ops[usize::from(op_id.0)];
                    op.inst_isolated && (op.overridable || op.inst_extra_params > 0)
                });
            let unnamed_seq = if needs_unnamed_wrap {
                let seq = self.next_unnamed_inst_id;
                self.next_unnamed_inst_id += 1;
                Some(seq)
            } else {
                None
            };
            let mut imported_ops = HashMap::new();
            let mut imported_names = HashSet::new();
            let mut op_names: Vec<String> = state.exported_ops.keys().cloned().collect();
            op_names.sort();
            for name in op_names {
                let (mut op_id, arity) = state.exported_ops[&name];
                if parent_scope.symbols.contains_key(&name)
                    || parent_scope.instances.contains_key(&name)
                {
                    continue;
                }
                imported_names.insert(name.clone());
                if let Some(seq) = unnamed_seq
                    && self.ops[usize::from(op_id.0)].inst_isolated
                    && (self.ops[usize::from(op_id.0)].overridable
                        || self.ops[usize::from(op_id.0)].inst_extra_params > 0)
                {
                    let (impl_name, wrapper_name) = if opts.unnamed_local_wrap {
                        let impl_n = match parent_prefix {
                            Some(p) => format!("{p}!$inst{seq}!$impl!{name}"),
                            None => format!("$inst{seq}!$impl!{name}"),
                        };
                        let wrap_n = match parent_prefix {
                            Some(p) => format!("{p}!LOCAL!{name}"),
                            None => format!("{}!LOCAL!{name}", parent_scope.mod_name),
                        };
                        (impl_n, wrap_n)
                    } else {
                        match parent_prefix {
                            Some(p) => (
                                format!("{p}!$inst{seq}!$impl!{name}"),
                                format!("{p}!$impl!{name}"),
                            ),
                            None => (format!("$inst{seq}!$impl!{name}"), name.clone()),
                        }
                    };
                    self.ops[usize::from(op_id.0)].name = impl_name;
                    op_id = self.create_inst_wrapper(wrapper_name, op_id)?;
                    let wrapper_slot = &mut self.ops[usize::from(op_id.0)];
                    wrapper_slot.module = parent_scope.mod_id;
                    wrapper_slot.inst_isolated = opts.parent_isolated || inst.is_local;
                    if opts.unnamed_local_wrap {
                        wrapper_slot.overridable = false;
                    }
                }
                let sym = if combined_extra.is_empty() {
                    Sym::Op(op_id, arity)
                } else {
                    Sym::InstOp {
                        op: op_id,
                        declared_arity: arity.saturating_sub(combined_extra.len()),
                        implicit_params: combined_extra.len(),
                    }
                };
                parent_scope.symbols.insert(name.clone(), sym.clone());
                if !inst.is_local {
                    parent_scope.exported_symbols.insert(name.clone(), sym);
                }
                imported_ops.insert(name, (op_id, arity));
            }
            let mut b_names: Vec<String> = state.exported_builtins.keys().cloned().collect();
            b_names.sort();
            for b_name in b_names {
                let (bop, arity) = state.exported_builtins[&b_name];
                if parent_scope.symbols.contains_key(&b_name)
                    || parent_scope.instances.contains_key(&b_name)
                {
                    continue;
                }
                let sym = Sym::Builtin(bop, arity);
                parent_scope.symbols.insert(b_name.clone(), sym.clone());
                if !inst.is_local {
                    parent_scope.exported_symbols.insert(b_name, sym);
                }
            }
            let mut ut_names: Vec<String> = state.exported_unrunnable_thms.into_iter().collect();
            ut_names.sort();
            for ut_name in ut_names {
                if parent_scope.symbols.contains_key(&ut_name)
                    || parent_scope.instances.contains_key(&ut_name)
                {
                    continue;
                }
                imported_names.insert(ut_name.clone());
                let sym = Sym::UnrunnableTheorem(
                    "ASSUME/PROVE used where an expression is required.".to_owned(),
                );
                parent_scope.symbols.insert(ut_name.clone(), sym.clone());
                if !inst.is_local {
                    parent_scope.exported_symbols.insert(ut_name, sym);
                }
            }
            for f_name in state.exported_fact_symbols {
                if imported_names.contains(&f_name) {
                    parent_scope.fact_symbols.insert(f_name.clone());
                    if !inst.is_local {
                        parent_scope.exported_fact_symbols.insert(f_name);
                    }
                }
            }
            for (t_name, t_stmt) in state.exported_theorems {
                if imported_names.contains(&t_name) {
                    parent_scope
                        .theorem_stmts
                        .insert(t_name.clone(), t_stmt.clone());
                    if !inst.is_local {
                        parent_scope
                            .exported_theorem_stmts
                            .insert(t_name.clone(), t_stmt);
                    }
                    if let Some(t_scope) = state.exported_theorem_scopes.get(&t_name).cloned() {
                        parent_scope
                            .theorem_scopes
                            .insert(t_name.clone(), t_scope.clone());
                        if !inst.is_local {
                            parent_scope.exported_theorem_scopes.insert(t_name, t_scope);
                        }
                    }
                }
            }
            let mut inserted_aliases = Vec::new();
            for (sub_alias, sub_info) in state.exported_sub_insts {
                if parent_scope.symbols.contains_key(&sub_alias)
                    || parent_scope.instances.contains_key(&sub_alias)
                {
                    continue;
                }
                inserted_aliases.push(sub_alias.clone());
                parent_scope
                    .instances
                    .insert(sub_alias.clone(), sub_info.clone());
                if !inst.is_local {
                    parent_scope.exported_instances.insert(sub_alias, sub_info);
                }
            }
            let mut std_names: Vec<String> = state.exported_std_mods.into_iter().collect();
            std_names.sort();
            for std_mod in std_names {
                parent_scope.add_standard_module_preserving(&std_mod);
                if !inst.is_local {
                    parent_scope.exported_std_mods.insert(std_mod);
                }
            }
            (imported_ops, inserted_aliases)
        };
        Ok(res)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_std_module_instance(
        &mut self,
        inst: &InstanceDeclAst,
        parent_scope: &mut ModuleScope,
        parent_prefix: Option<&str>,
        hidden_local: bool,
    ) -> Result<LoweredInstanceResult, SemaError> {
        let target_name = &inst.target_module;
        let Some(alias) = &inst.alias else {
            parent_scope.add_standard_module(target_name);
            if !inst.is_local {
                parent_scope.exported_std_mods.insert(target_name.clone());
            }
            return Ok((HashMap::new(), Vec::new()));
        };
        if !inst.params.is_empty() {
            return Err(SemaError::new(
                format!("Standard module '{target_name}' does not accept INSTANCE parameters"),
                Some(inst.span),
                Some(parent_scope.mod_name.clone()),
            ));
        }
        if let Some((lhs, _, sub_span)) = inst.substitutions.first() {
            return Err(SemaError::new(
                format!("Unknown symbol '{lhs}' in WITH clause of INSTANCE {target_name}"),
                Some(*sub_span),
                Some(parent_scope.mod_name.clone()),
            ));
        }
        if parent_scope.symbols.contains_key(alias) || parent_scope.instances.contains_key(alias) {
            return Err(SemaError::new(
                format!("Multiply-defined symbol '{alias}' in INSTANCE of module {target_name}"),
                Some(inst.span),
                Some(parent_scope.mod_name.clone()),
            ));
        }
        let full_prefix = match parent_prefix {
            Some(p) => format!("{p}!{alias}"),
            None => alias.clone(),
        };
        let mut ops = HashMap::new();
        for (sym_name, kind) in std_module_inst_exports(target_name) {
            let arity = kind.arity();
            let mut params = Vec::with_capacity(arity);
            let mut arg_exprs = Vec::with_capacity(arity);
            for i in 0..arity {
                let lid = LocalId(u16::try_from(i).expect("std arity <= 5"));
                let param_arity = match kind {
                    StdExportKind::Builtin(bop, _) => builtin_ho_slots(bop)
                        .iter()
                        .find(|&&(slot, _)| slot == i)
                        .map_or(0, |&(_, a)| a),
                    _ => 0,
                };
                params.push(OpParam {
                    local: lid,
                    name: format!("_p{i}"),
                    arity: param_arity,
                });
                arg_exprs.push(HirExpr::LocalVar {
                    local: lid,
                    span: inst.span,
                });
            }
            let body = match kind {
                StdExportKind::Set(bs) => HirExpr::BuiltinSet(bs),
                StdExportKind::Builtin(bop, _) => HirExpr::Builtin {
                    op: bop,
                    args: arg_exprs,
                    span: inst.span,
                },
                StdExportKind::UnaryOp(uop) => HirExpr::UnaryOp {
                    op: uop,
                    expr: Box::new(arg_exprs.into_iter().next().expect("unary arg 0")),
                    span: inst.span,
                },
                StdExportKind::BinOp(bop) => {
                    let mut it = arg_exprs.into_iter();
                    let lhs = Box::new(it.next().expect("binop arg 0"));
                    let rhs = Box::new(it.next().expect("binop arg 1"));
                    HirExpr::BinOp {
                        op: bop,
                        lhs,
                        rhs,
                        span: inst.span,
                    }
                }
            };
            let op_name = if hidden_local {
                format!("{full_prefix}!LOCAL!{sym_name}")
            } else {
                format!("{full_prefix}!$impl!{sym_name}")
            };
            let op_id = self.alloc_op_placeholder(
                op_name,
                parent_scope.mod_id,
                params,
                false,
                inst.span,
                !hidden_local,
            )?;
            let slot = &mut self.ops[usize::from(op_id.0)];
            slot.body = OpBody::Expr(body);
            slot.inst_isolated = true;
            slot.std_inst_isolated = true;
            ops.insert(sym_name.to_owned(), (op_id, arity));
        }
        let mut info = InstInfo {
            inst_params_len: 0,
            outer_implicit_params: 0,
            ops,
            unrunnable_theorems: HashSet::new(),
            fact_symbols: HashSet::new(),
            theorems: HashMap::new(),
            theorem_scopes: HashMap::new(),
            sub_instances: HashMap::new(),
        };
        if parent_prefix.is_none() && !hidden_local {
            self.wrap_inst_info(alias, &mut info, false)?;
        }
        parent_scope.instances.insert(alias.clone(), info.clone());
        if !inst.is_local {
            parent_scope.exported_instances.insert(alias.clone(), info);
        }
        Ok((HashMap::new(), vec![alias.clone()]))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_instance_chain_module(
        &mut self,
        chain_mod: &str,
        state: &mut InstanceBuildState<'_>,
    ) -> Result<(), SemaError> {
        let (m_id, m_ast, sub_entry) = if let Some(entry) = state.submodules.get(chain_mod) {
            (
                entry.mod_id,
                entry.ast.clone(),
                Some(entry.parent_snap.clone()),
            )
        } else {
            let (id, ast) = self.graph.modules[chain_mod].clone();
            (id, ast, None)
        };
        let mut mod_scope = match sub_entry {
            Some(snap) => ModuleScope::from_snapshot(chain_mod, m_id, snap),
            None => ModuleScope::new(chain_mod, m_id),
        };
        mod_scope.enabled_scope = state.enabled_scope;
        let mut mod_exported_ops: HashMap<String, (OpId, usize)> = HashMap::new();
        for ext in &m_ast.extends {
            if is_standard_module(ext) && !state.per_mod_exports.contains_key(ext.as_str()) {
                mod_scope.add_standard_module(ext);
                mod_scope.exported_std_mods.insert(ext.clone());
            } else if let Some(&eidx) = self.extern_index_by_name.get(ext.as_str()) {
                if !mod_scope.extern_indices.contains(&eidx) {
                    mod_scope.extern_indices.push(eidx);
                }
            } else if let Some(ext_exports) = state.per_mod_exports.get(ext.as_str()) {
                apply_module_exports(
                    ext_exports,
                    &mut mod_scope,
                    true,
                    Some(&mut mod_exported_ops),
                );
            }
        }
        let self_has_params = m_ast.items.iter().any(|it| {
            matches!(it, ModuleItem::Constants(decls, _) if !decls.is_empty())
                || matches!(it, ModuleItem::Variables(decls, _) if !decls.is_empty())
        });
        let extends_isolated = m_ast.extends.iter().any(|ext| {
            state
                .per_mod_isolated
                .get(ext.as_str())
                .copied()
                .unwrap_or(false)
        });
        let is_root_extended = self.root_extended_user_mods.contains(chain_mod);
        let mod_isolated = state.hidden_local
            || state.force_local_isolated
            || (!is_root_extended && (self_has_params || extends_isolated));
        state
            .per_mod_isolated
            .insert(chain_mod.to_owned(), mod_isolated);
        let mut rec_pending = HashMap::new();

        for item in &m_ast.items {
            match item {
                ModuleItem::Constants(decls, _) => {
                    for c in decls {
                        self.bind_instance_param(
                            &c.name,
                            c.arity,
                            c.span,
                            true,
                            &mut mod_scope,
                            state,
                        )?;
                    }
                }
                ModuleItem::Variables(decls, _) => {
                    for v in decls {
                        self.bind_instance_param(&v.name, 0, v.span, false, &mut mod_scope, state)?;
                    }
                }
                ModuleItem::Recursive(decls, _) => {
                    for r in decls {
                        if rec_pending.contains_key(&r.name)
                            || mod_scope.symbols.contains_key(&r.name)
                            || mod_scope.instances.contains_key(&r.name)
                            || mod_scope.is_imported_std_op(&r.name)
                        {
                            return Err(SemaError::new(
                                format!(
                                    "Multiply-defined symbol '{}' in RECURSIVE declaration",
                                    r.name
                                ),
                                Some(r.span),
                                Some(chain_mod.to_owned()),
                            ));
                        }
                        let total_arity = state.extra_params.len() + r.arity;
                        let placeholder_params: Vec<OpParam> = (0..total_arity)
                            .map(|i| OpParam {
                                name: format!("__rec_p{i}"),
                                arity: 0,
                                local: LocalId(0),
                            })
                            .collect();
                        let rec_name = if state.has_prefix {
                            let prefix = state.full_prefix.unwrap_or(state.target_name);
                            if state.hidden_local {
                                format!("{prefix}!LOCAL!{}", r.name)
                            } else {
                                format!("{prefix}!$impl!{}", r.name)
                            }
                        } else {
                            r.name.clone()
                        };
                        let op_id = self.alloc_op_placeholder(
                            rec_name,
                            m_id,
                            placeholder_params,
                            true,
                            r.span,
                            false,
                        )?;
                        let rec_slot = &mut self.ops[usize::from(op_id.0)];
                        rec_slot.inst_extra_params = u16::try_from(state.extra_params.len())
                            .map_err(|_| {
                                SemaError::new("Operator parameter overflow", Some(r.span), None)
                            })?;
                        rec_slot.inst_isolated = mod_isolated;
                        rec_pending.insert(r.name.clone(), (op_id, r.arity));
                        let sym = if state.extra_params.is_empty() {
                            Sym::Op(op_id, r.arity)
                        } else {
                            Sym::InstOp {
                                op: op_id,
                                declared_arity: r.arity,
                                implicit_params: state.extra_params.len(),
                            }
                        };
                        mod_scope.symbols.insert(r.name.clone(), sym);
                    }
                }
                ModuleItem::Assume(assume) => {
                    if let Some(name) = &assume.name {
                        let op_prefix = if state.has_prefix {
                            state.full_prefix
                        } else {
                            None
                        };
                        let def = OpDefAst {
                            is_local: false,
                            name: name.clone(),
                            params: Vec::new(),
                            body: assume.expr.clone(),
                            span: assume.span,
                        };
                        self.lower_op_def(
                            &def,
                            op_prefix,
                            state.extra_params,
                            &mut mod_scope,
                            &mut rec_pending,
                            true,
                            state.hidden_local,
                            mod_isolated,
                        )?;
                        mod_scope.fact_symbols.insert(name.clone());
                        mod_scope.exported_fact_symbols.insert(name.clone());
                        match mod_scope.symbols.get(name) {
                            Some(Sym::Op(op_id, arity)) => {
                                if state.collect_probe_targets {
                                    state.probe_assume_ops.push(*op_id);
                                }
                                mod_exported_ops.insert(name.clone(), (*op_id, *arity));
                            }
                            Some(Sym::InstOp {
                                op,
                                declared_arity,
                                implicit_params,
                            }) => {
                                if state.collect_probe_targets {
                                    state.probe_assume_ops.push(*op);
                                }
                                mod_exported_ops
                                    .insert(name.clone(), (*op, declared_arity + implicit_params));
                            }
                            _ => {}
                        }
                    } else {
                        let expr = self.lower_expr_in_scope(&mod_scope, &assume.expr)?;
                        if state.collect_probe_targets {
                            state.probe_target_exprs.push(expr);
                        }
                    }
                }
                ModuleItem::Theorem(thm) => {
                    let op_prefix = if state.has_prefix {
                        state.full_prefix
                    } else {
                        None
                    };
                    let with_start = self.with_rhs_checks.len();
                    let def_start = self.proof_define_exprs.len();
                    let saved_collect = self.collect_proof_defines;
                    self.collect_proof_defines = state.collect_probe_targets;
                    let thm_res = self.lower_theorem_item(
                        thm,
                        op_prefix,
                        state.extra_params,
                        &mut mod_scope,
                        &rec_pending,
                        chain_mod,
                        state.hidden_local,
                        mod_isolated,
                        true,
                    );
                    self.collect_proof_defines = saved_collect;
                    let op_info = thm_res?;
                    if state.collect_probe_targets {
                        for (idx, check) in self.with_rhs_checks.iter().enumerate().skip(with_start)
                        {
                            if check.let_span.is_none() {
                                state.probe_with_rhs_indices.push(idx);
                            }
                        }
                        state
                            .probe_proof_define_indices
                            .extend(def_start..self.proof_define_exprs.len());
                    }
                    if let Some(op_info) = op_info {
                        if state.collect_probe_targets {
                            state.probe_target_ops.push(op_info.0);
                        }
                        mod_exported_ops.insert(thm.name.clone().expect("named theorem"), op_info);
                    }
                }
                ModuleItem::UseHide(uh) => {
                    if !state.collect_probe_targets {
                        self.validate_use_hide(uh, &mod_scope, state.extra_params, chain_mod)?;
                    }
                }
                ModuleItem::OpDef(def) => {
                    if is_embedded_standard_module(chain_mod)
                        && let Some((bop, arity, ho_slots)) =
                            std_module_builtin_override(chain_mod, &def.name)
                    {
                        if !state.has_prefix || def.is_local {
                            let sym = Sym::Builtin(bop, arity);
                            mod_scope.symbols.insert(def.name.clone(), sym.clone());
                            if !def.is_local {
                                mod_scope.exported_symbols.insert(def.name.clone(), sym);
                            }
                            continue;
                        }
                        let full_name = match state.full_prefix {
                            Some(prefix) => format!("{prefix}!$impl!{}", def.name),
                            None => def.name.clone(),
                        };
                        let extra_len = state.extra_params.len();
                        let total_arity = extra_len + arity;
                        let mut params = Vec::with_capacity(total_arity);
                        for (ei, ep) in state.extra_params.iter().enumerate() {
                            let lid = LocalId(u16::try_from(ei).expect("extra params fit u16"));
                            params.push(OpParam {
                                local: lid,
                                name: ep.name.clone(),
                                arity: ep.arity,
                            });
                        }
                        let mut args = Vec::with_capacity(arity);
                        for i in 0..arity {
                            let lid =
                                LocalId(u16::try_from(extra_len + i).expect("std arity fits u16"));
                            let p_arity = ho_slots
                                .iter()
                                .find(|&&(slot_idx, _)| slot_idx == i)
                                .map_or(0, |&(_, a)| a);
                            params.push(OpParam {
                                local: lid,
                                name: format!("_p{i}"),
                                arity: p_arity,
                            });
                            args.push(HirExpr::LocalVar {
                                local: lid,
                                span: def.span,
                            });
                        }
                        let op_id = self
                            .alloc_op_placeholder(full_name, m_id, params, false, def.span, true)?;
                        let slot = &mut self.ops[usize::from(op_id.0)];
                        slot.body = OpBody::Expr(HirExpr::Builtin {
                            op: bop,
                            args,
                            span: def.span,
                        });
                        slot.inst_extra_params = u16::try_from(extra_len).map_err(|_| {
                            SemaError::new("Operator parameter overflow", Some(def.span), None)
                        })?;
                        slot.inst_isolated = true;
                        slot.std_inst_isolated = true;
                        let sym = if extra_len == 0 {
                            Sym::Op(op_id, arity)
                        } else {
                            Sym::InstOp {
                                op: op_id,
                                declared_arity: arity,
                                implicit_params: extra_len,
                            }
                        };
                        mod_scope.symbols.insert(def.name.clone(), sym.clone());
                        mod_scope.exported_symbols.insert(def.name.clone(), sym);
                        mod_exported_ops.insert(def.name.clone(), (op_id, total_arity));
                        continue;
                    }
                    let op_prefix = if state.has_prefix {
                        state.full_prefix
                    } else {
                        None
                    };
                    let constraint_start = self.param_level_constraints.len();
                    self.lower_op_def(
                        def,
                        op_prefix,
                        state.extra_params,
                        &mut mod_scope,
                        &mut rec_pending,
                        !def.is_local,
                        state.hidden_local,
                        mod_isolated,
                    )?;
                    if state.allow_bare_param_passthrough
                        && !state.collect_probe_targets
                        && let Some(Sym::Op(op_id, _) | Sym::InstOp { op: op_id, .. }) =
                            mod_scope.symbols.get(&def.name)
                    {
                        let is_bare = match unwrap_expr_parens(&def.body) {
                            Expr::Ident(ident, _) => match mod_scope.symbols.get(ident) {
                                Some(Sym::SubstExpr(boxed)) => boxed.arity == 0,
                                Some(Sym::InstOp {
                                    op: target_op,
                                    declared_arity: 0,
                                    ..
                                }) => state.bare_param_passthrough_ops.contains(target_op),
                                _ => false,
                            },
                            _ => false,
                        };
                        if is_bare {
                            let extra_len = state.extra_params.len();
                            let mut idx = constraint_start;
                            while idx < self.param_level_constraints.len() {
                                let (cid, pidx, _) = self.param_level_constraints[idx];
                                if cid == *op_id && pidx < extra_len {
                                    self.param_level_constraints.remove(idx);
                                } else {
                                    idx += 1;
                                }
                            }
                            state.bare_param_passthrough_ops.insert(*op_id);
                        }
                    }
                    if is_embedded_standard_module(chain_mod)
                        && (state.has_prefix || state.hidden_local || state.force_local_isolated)
                        && let Some(Sym::Op(op_id, _)) = mod_scope.symbols.get(&def.name)
                    {
                        self.ops[usize::from(op_id.0)].std_inst_isolated = true;
                    }
                    if state.collect_probe_targets
                        && let Some(Sym::Op(op_id, _) | Sym::InstOp { op: op_id, .. }) =
                            mod_scope.symbols.get(&def.name)
                    {
                        state.probe_target_ops.push(*op_id);
                    }
                    if !def.is_local {
                        match mod_scope.symbols.get(&def.name) {
                            Some(Sym::Op(op_id, arity)) => {
                                mod_exported_ops.insert(def.name.clone(), (*op_id, *arity));
                            }
                            Some(Sym::InstOp {
                                op,
                                declared_arity,
                                implicit_params,
                            }) => {
                                mod_exported_ops.insert(
                                    def.name.clone(),
                                    (*op, declared_arity + implicit_params),
                                );
                            }
                            _ => {}
                        }
                    }
                }
                ModuleItem::FuncDef(fdef) => {
                    let op_prefix = if state.has_prefix {
                        state.full_prefix
                    } else {
                        None
                    };
                    self.lower_func_def(
                        fdef,
                        op_prefix,
                        state.extra_params,
                        &mut mod_scope,
                        &mut rec_pending,
                        !fdef.is_local,
                        state.hidden_local,
                        mod_isolated,
                    )?;
                    if state.collect_probe_targets
                        && let Some(Sym::Op(op_id, _) | Sym::InstOp { op: op_id, .. }) =
                            mod_scope.symbols.get(&fdef.name)
                    {
                        state.probe_target_ops.push(*op_id);
                    }
                    if !fdef.is_local {
                        match mod_scope.symbols.get(&fdef.name) {
                            Some(Sym::Op(op_id, arity)) => {
                                mod_exported_ops.insert(fdef.name.clone(), (*op_id, *arity));
                            }
                            Some(Sym::InstOp {
                                op,
                                declared_arity,
                                implicit_params,
                            }) => {
                                mod_exported_ops.insert(
                                    fdef.name.clone(),
                                    (*op, declared_arity + implicit_params),
                                );
                            }
                            _ => {}
                        }
                    }
                }
                ModuleItem::Instance(sub_inst) => {
                    if state.collect_probe_targets
                        && sub_inst.target_module == "RealTime"
                        && is_standard_module("RealTime")
                        && !self.graph.modules.contains_key("RealTime")
                        && !mod_scope.submodules.contains_key("RealTime")
                    {
                        state.probe_saw_realtime = true;
                    }
                    let is_submod_target =
                        mod_scope.submodules.contains_key(&sub_inst.target_module);
                    let ops_before = self.ops.len();
                    let with_before = self.with_rhs_checks.len();
                    let (sub_exported, sub_aliases) = self.lower_instance_decl(
                        sub_inst,
                        &mut mod_scope,
                        state.full_prefix,
                        state.extra_params,
                        InstanceLowerOptions {
                            hidden_local: state.hidden_local
                                || (sub_inst.is_local && sub_inst.alias.is_some()),
                            capture_outer_params: false,
                            parent_isolated: mod_isolated,
                            in_let: false,
                            unnamed_local_wrap: !state.hidden_local
                                && sub_inst.is_local
                                && sub_inst.alias.is_none(),
                        },
                    )?;
                    if state.collect_probe_targets && is_submod_target {
                        state.probe_submod_ranges.push((
                            ops_before..self.ops.len(),
                            with_before..self.with_rhs_checks.len(),
                        ));
                    }
                    if state.collect_probe_targets {
                        if let Some(alias) = &sub_inst.alias {
                            if let Some(info) = mod_scope.instances.get(alias) {
                                collect_non_theorem_ops(info, &mut state.probe_target_ops);
                            }
                        } else {
                            for (name, &(op_id, _)) in &sub_exported {
                                if !mod_scope.theorem_stmts.contains_key(name) {
                                    state.probe_target_ops.push(op_id);
                                }
                            }
                            for sub_alias in &sub_aliases {
                                if let Some(info) = mod_scope.instances.get(sub_alias) {
                                    collect_non_theorem_ops(info, &mut state.probe_target_ops);
                                }
                            }
                        }
                        if mod_scope.exported_std_mods.contains("RealTime")
                            && !self.graph.modules.contains_key("RealTime")
                            && !mod_scope.submodules.contains_key("RealTime")
                        {
                            state.probe_saw_realtime = true;
                        }
                    }
                    if !sub_inst.is_local && sub_inst.alias.is_none() {
                        for (name, val) in sub_exported {
                            mod_exported_ops.entry(name).or_insert(val);
                        }
                    }
                }
                ModuleItem::Submodule(sub) => {
                    if mod_scope.submodules.contains_key(&sub.name) {
                        return Err(SemaError::new(
                            format!("Duplicate submodule '{}' in module {chain_mod}", sub.name),
                            Some(sub.span),
                            Some(chain_mod.to_owned()),
                        ));
                    }
                    let snap = mod_scope.snapshot();
                    mod_scope.submodules.insert(
                        sub.name.clone(),
                        SubmoduleEntry {
                            mod_id: m_id,
                            ast: sub.as_ref().clone(),
                            parent_snap: snap,
                        },
                    );
                }
            }
        }
        if let Some((missing, _)) = rec_pending.into_iter().next() {
            return Err(SemaError::new(
                format!("Symbol '{missing}' declared in RECURSIVE statement but not defined"),
                Some(m_ast.span),
                Some(chain_mod.to_owned()),
            ));
        }
        if is_standard_module(chain_mod) {
            mod_scope.exported_std_mods.insert(chain_mod.to_owned());
        }
        if chain_mod == state.target_name {
            state.exported_ops = mod_exported_ops;
            for (k, sym) in &mod_scope.exported_symbols {
                match sym {
                    Sym::Builtin(bop, arity) => {
                        state.exported_builtins.insert(k.clone(), (*bop, *arity));
                    }
                    Sym::UnrunnableTheorem(_) => {
                        state.exported_unrunnable_thms.insert(k.clone());
                    }
                    _ => {}
                }
            }
            state.exported_fact_symbols = mod_scope.exported_fact_symbols;
            state.exported_theorems = mod_scope.exported_theorem_stmts;
            state.exported_theorem_scopes = mod_scope.exported_theorem_scopes;
            state.exported_sub_insts = mod_scope.exported_instances;
            state.exported_std_mods = mod_scope.exported_std_mods;
        } else {
            state.per_mod_exports.insert(
                chain_mod.to_owned(),
                ModuleExports {
                    symbols: mod_scope.exported_symbols,
                    fact_symbols: mod_scope.exported_fact_symbols,
                    theorem_stmts: mod_scope.exported_theorem_stmts,
                    theorem_scopes: mod_scope.exported_theorem_scopes,
                    instances: mod_scope.exported_instances,
                    std_mods: mod_scope.exported_std_mods,
                    extern_indices: mod_scope.extern_indices,
                    ops: mod_exported_ops,
                },
            );
        }
        Ok(())
    }

    fn collect_target_extends(
        &self,
        mod_name: &str,
        submodules: &HashMap<String, SubmoduleEntry>,
        visited: &mut HashSet<String>,
        out: &mut Vec<String>,
    ) {
        if (is_standard_module(mod_name) && !self.graph.modules.contains_key(mod_name))
            || self.extern_index_by_name.contains_key(mod_name)
            || !visited.insert(mod_name.to_owned())
        {
            return;
        }
        if let Some(entry) = submodules.get(mod_name) {
            for ext in &entry.ast.extends {
                self.collect_target_extends(ext, submodules, visited, out);
            }
        } else if let Some((_, ast)) = self.graph.modules.get(mod_name) {
            for ext in &ast.extends {
                self.collect_target_extends(ext, submodules, visited, out);
            }
        }
        out.push(mod_name.to_owned());
    }

    fn lower_expr_in_scope(
        &mut self,
        scope: &ModuleScope,
        expr: &Expr,
    ) -> Result<HirExpr, SemaError> {
        let mut lowerer = ExprLowerer::new(self, scope);
        lowerer.lower_expr(expr)
    }

    fn validate_use_hide(
        &mut self,
        uh: &UseHideAst,
        scope: &ModuleScope,
        extra_params: &[OpParamAst],
        mod_name: &str,
    ) -> Result<(), SemaError> {
        let mut expr_ctx = ExprLowerer::new(self, scope);
        expr_ctx.allow_unbounded_binders = true;
        expr_ctx.suppress_mark_used = true;
        let hir_params = Self::bind_op_params(
            &mut expr_ctx,
            extra_params,
            extra_params.len(),
            false,
            "$use_hide",
            uh.span,
            mod_name,
        )?;
        let val_exprs = expr_ctx.validate_use_hide_facts(!uh.is_use, &uh.facts, &uh.defs)?;
        for val_expr in val_exprs {
            self.with_rhs_checks.push(WithRhsCheck {
                params: hir_params.clone(),
                own_params_start: extra_params.len(),
                expected_arity: 0,
                expr: val_expr,
                max_level: OpLevel::Temporal,
                owner_op: None,
                let_span: None,
                outer_locals: Vec::new(),
                used_in_instance: false,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_theorem_item(
        &mut self,
        thm: &TheoremAst,
        op_prefix: Option<&str>,
        extra_params: &[OpParamAst],
        scope: &mut ModuleScope,
        recursive_pending: &HashMap<String, (OpId, usize)>,
        mod_name: &str,
        hidden_local: bool,
        inst_isolated: bool,
        in_instance: bool,
    ) -> Result<Option<(OpId, usize)>, SemaError> {
        if let Some(name) = &thm.name
            && (scope.symbols.contains_key(name)
                || scope.instances.contains_key(name)
                || recursive_pending.contains_key(name)
                || scope.is_imported_std_op(name))
        {
            return Err(SemaError::new(
                format!("Duplicate definition of '{name}' in module {mod_name}"),
                Some(thm.span),
                Some(mod_name.to_owned()),
            ));
        }
        let op_label = thm.name.as_deref().unwrap_or("$anon_theorem");
        let (pending_sym, result_info, thm_goal_exprs, expr_next_local) = match &thm.stmt {
            TheoremStmtAst::AssumeProve { .. } => {
                let mut expr_ctx = ExprLowerer::new(self, scope);
                expr_ctx.allow_unbounded_binders = true;
                expr_ctx.suppress_mark_used = true;
                let hir_params = Self::bind_op_params(
                    &mut expr_ctx,
                    extra_params,
                    extra_params.len(),
                    false,
                    op_label,
                    thm.span,
                    mod_name,
                )?;
                let val_exprs = expr_ctx.validate_assume_prove(&thm.stmt)?;
                let thm_goal_exprs = val_exprs.clone();
                let expr_next_local = expr_ctx.next_local;
                for val_expr in val_exprs {
                    self.with_rhs_checks.push(WithRhsCheck {
                        params: hir_params.clone(),
                        own_params_start: extra_params.len(),
                        expected_arity: 0,
                        expr: val_expr,
                        max_level: OpLevel::Temporal,
                        owner_op: None,
                        let_span: None,
                        outer_locals: Vec::new(),
                        used_in_instance: false,
                    });
                }
                let sym = thm.name.as_ref().map(|_| {
                    Sym::UnrunnableTheorem(
                        "ASSUME/PROVE used where an expression is required.".to_owned(),
                    )
                });
                (sym, None, thm_goal_exprs, expr_next_local)
            }
            TheoremStmtAst::Expr(e) => {
                let check_start = self.with_rhs_checks.len();
                let mut expr_ctx = ExprLowerer::new(self, scope);
                if thm.name.is_none() {
                    expr_ctx.suppress_mark_used = true;
                }
                let hir_params = Self::bind_op_params(
                    &mut expr_ctx,
                    extra_params,
                    extra_params.len(),
                    false,
                    op_label,
                    thm.span,
                    mod_name,
                )?;
                match expr_ctx.lower_expr(e) {
                    Ok(body) => {
                        let thm_goal_exprs = vec![body.clone()];
                        let expr_next_local = expr_ctx.next_local;
                        if let Some(name) = &thm.name {
                            let overridable = if in_instance {
                                !hidden_local && extra_params.is_empty()
                            } else {
                                true
                            };
                            let extra_len_u16 =
                                u16::try_from(extra_params.len()).map_err(|_| {
                                    SemaError::new(
                                        "Operator parameter overflow",
                                        Some(thm.span),
                                        None,
                                    )
                                })?;
                            let full_name = match (op_prefix, hidden_local) {
                                (Some(prefix), false) => format!("{prefix}!$impl!{name}"),
                                (Some(prefix), true) => format!("{prefix}!LOCAL!{name}"),
                                (None, true) => format!("{mod_name}!LOCAL!{name}"),
                                (None, false) => name.clone(),
                            };
                            let param_constraints = expr_ctx.param_level_constraints;
                            let op_id = self.alloc_op_placeholder(
                                full_name,
                                scope.mod_id,
                                hir_params.clone(),
                                false,
                                thm.span,
                                overridable,
                            )?;
                            for check in &mut self.with_rhs_checks[check_start..] {
                                if check.owner_op.is_none() && check.let_span.is_some() {
                                    check.owner_op = Some(op_id);
                                }
                            }
                            for (idx, p) in hir_params.iter().enumerate() {
                                if let Some(&max_lvl) = param_constraints.get(&p.local) {
                                    self.param_level_constraints.push((op_id, idx, max_lvl));
                                }
                            }
                            let slot = &mut self.ops[usize::from(op_id.0)];
                            slot.body = OpBody::Expr(body);
                            slot.inst_extra_params = extra_len_u16;
                            slot.inst_isolated = inst_isolated;
                            if in_instance && !extra_params.is_empty() {
                                self.theorem_op_ids.insert(op_id);
                            }
                            self.op_ast_exprs.insert(op_id, e.clone());
                            self.op_ast_defs.insert(
                                op_id,
                                OpAstInfo {
                                    extra_params: extra_params
                                        .iter()
                                        .map(|p| (p.name.clone(), p.arity))
                                        .collect(),
                                    params: Vec::new(),
                                    body: e.clone(),
                                    scope: Arc::new(scope.snapshot()),
                                    mod_name: scope.mod_name.clone(),
                                    mod_id: scope.mod_id,
                                },
                            );
                            let (sym, total_arity) = if extra_params.is_empty() {
                                (Sym::Op(op_id, 0), 0)
                            } else {
                                (
                                    Sym::InstOp {
                                        op: op_id,
                                        declared_arity: 0,
                                        implicit_params: extra_params.len(),
                                    },
                                    extra_params.len(),
                                )
                            };
                            (
                                Some(sym),
                                Some((op_id, total_arity)),
                                thm_goal_exprs,
                                expr_next_local,
                            )
                        } else {
                            self.with_rhs_checks.push(WithRhsCheck {
                                params: hir_params,
                                own_params_start: extra_params.len(),
                                expected_arity: 0,
                                expr: body,
                                max_level: OpLevel::Temporal,
                                owner_op: None,
                                let_span: None,
                                outer_locals: Vec::new(),
                                used_in_instance: false,
                            });
                            (None, None, thm_goal_exprs, expr_next_local)
                        }
                    }
                    Err(orig_err) => {
                        let mut val_ctx = ExprLowerer::new(self, scope);
                        val_ctx.allow_unbounded_binders = true;
                        val_ctx.suppress_mark_used = true;
                        let val_params = Self::bind_op_params(
                            &mut val_ctx,
                            extra_params,
                            extra_params.len(),
                            false,
                            op_label,
                            thm.span,
                            mod_name,
                        )?;
                        let val_body = val_ctx.lower_expr(e)?;
                        let thm_goal_exprs = vec![val_body.clone()];
                        let expr_next_local = val_ctx.next_local;
                        self.with_rhs_checks.push(WithRhsCheck {
                            params: val_params,
                            own_params_start: extra_params.len(),
                            expected_arity: 0,
                            expr: val_body,
                            max_level: OpLevel::Temporal,
                            owner_op: None,
                            let_span: None,
                            outer_locals: Vec::new(),
                            used_in_instance: false,
                        });
                        let sym = thm
                            .name
                            .as_ref()
                            .map(|_| Sym::UnrunnableTheorem(orig_err.message));
                        (sym, None, thm_goal_exprs, expr_next_local)
                    }
                }
            }
        };

        if let Some(name) = &thm.name {
            let thm_scope_info = (
                Arc::new(scope.snapshot()),
                scope.mod_id,
                scope.mod_name.clone(),
                extra_params
                    .iter()
                    .map(|p| (p.name.clone(), p.arity))
                    .collect(),
            );
            if let Some(sym) = pending_sym {
                scope.symbols.insert(name.clone(), sym.clone());
                scope.exported_symbols.insert(name.clone(), sym);
            }
            scope.fact_symbols.insert(name.clone());
            scope.exported_fact_symbols.insert(name.clone());
            scope.theorem_stmts.insert(name.clone(), thm.stmt.clone());
            scope
                .exported_theorem_stmts
                .insert(name.clone(), thm.stmt.clone());
            scope
                .theorem_scopes
                .insert(name.clone(), thm_scope_info.clone());
            scope
                .exported_theorem_scopes
                .insert(name.clone(), thm_scope_info);
        }

        if let Some(proof) = &thm.proof {
            let mut proof_ctx = ExprLowerer::new(self, scope);
            proof_ctx.allow_unbounded_binders = true;
            proof_ctx.suppress_mark_used = true;
            proof_ctx.in_proof = true;
            proof_ctx.current_theorem.clone_from(&thm.name);
            let proof_params = Self::bind_op_params(
                &mut proof_ctx,
                extra_params,
                extra_params.len(),
                false,
                op_label,
                thm.span,
                mod_name,
            )?;
            proof_ctx.next_local = proof_ctx.next_local.max(expr_next_local);
            let (proof_exprs, proof_checks) =
                if let TheoremStmtAst::AssumeProve { assumes, span, .. } = &thm.stmt {
                    proof_ctx.push_scope();
                    let res = (|| -> Result<(Vec<HirExpr>, Vec<ProofLevelCheck>), SemaError> {
                        let top_new_defs = proof_ctx.bind_assume_news(assumes)?;
                        let (inner, inner_checks) =
                            proof_ctx.validate_proof(proof, &thm_goal_exprs)?;
                        Ok((
                            wrap_with_let_defs(top_new_defs.clone(), inner, *span),
                            wrap_proof_checks_with_let_defs(&top_new_defs, inner_checks, *span),
                        ))
                    })();
                    proof_ctx.pop_scope();
                    res?
                } else {
                    proof_ctx.validate_proof(proof, &thm_goal_exprs)?
                };
            for proof_expr in proof_exprs {
                self.with_rhs_checks.push(WithRhsCheck {
                    params: proof_params.clone(),
                    own_params_start: extra_params.len(),
                    expected_arity: 0,
                    expr: proof_expr,
                    max_level: OpLevel::Temporal,
                    owner_op: None,
                    let_span: None,
                    outer_locals: Vec::new(),
                    used_in_instance: false,
                });
            }
            for mut check in proof_checks {
                check.params.clone_from(&proof_params);
                self.proof_level_checks.push(check);
            }
        }
        Ok(result_info)
    }

    fn validate_submodule(
        &mut self,
        sub: &Module,
        mod_id: ModuleId,
        parent_snap: &ModuleScopeSnapshot,
    ) -> Result<(), SemaError> {
        let cp = self.checkpoint();
        let saved_ops_len = cp.ops_len;
        let saved_assumes_len = cp.assumes_len;
        let saved_with_len = cp.with_rhs_checks_len;
        let saved_proof_len = cp.proof_level_checks_len;
        let res = self.validate_submodule_inner(
            sub,
            mod_id,
            parent_snap,
            saved_ops_len,
            saved_assumes_len,
            saved_with_len,
            saved_proof_len,
        );
        self.restore(cp);
        res
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn validate_submodule_inner(
        &mut self,
        sub: &Module,
        mod_id: ModuleId,
        parent_snap: &ModuleScopeSnapshot,
        saved_ops_len: usize,
        saved_assumes_len: usize,
        saved_with_len: usize,
        saved_proof_len: usize,
    ) -> Result<(), SemaError> {
        let mut sub_scope = ModuleScope::from_snapshot(&sub.name, mod_id, parent_snap.clone());
        for ext in &sub.extends {
            if (is_standard_module(ext) && !self.graph.modules.contains_key(ext.as_str()))
                || self.extern_index_by_name.contains_key(ext.as_str())
            {
                self.import_extends_into_scope(ext, &mut sub_scope, false)?;
            } else if sub_scope.submodules.contains_key(ext.as_str()) {
                let mut chain = Vec::new();
                let mut visited = HashSet::new();
                self.collect_target_extends(ext, &sub_scope.submodules, &mut visited, &mut chain);
                for cm in chain {
                    if let Some(entry) = sub_scope.submodules.get(&cm).cloned() {
                        let mut sibling_scope =
                            ModuleScope::from_snapshot(&cm, entry.mod_id, entry.parent_snap);
                        for sext in &entry.ast.extends {
                            if (is_standard_module(sext)
                                && !self.graph.modules.contains_key(sext.as_str()))
                                || self.extern_index_by_name.contains_key(sext.as_str())
                            {
                                self.import_extends_into_scope(sext, &mut sibling_scope, true)?;
                            }
                        }
                        let mut sib_rec = HashMap::new();
                        for item in &entry.ast.items {
                            self.lower_top_item(
                                &entry.ast,
                                item,
                                &mut sibling_scope,
                                &mut sib_rec,
                                false,
                            )?;
                        }
                        for std_name in &sibling_scope.exported_std_mods {
                            sub_scope.add_standard_module(std_name);
                        }
                        for eidx in sibling_scope.extern_indices {
                            if !sub_scope.extern_indices.contains(&eidx) {
                                sub_scope.extern_indices.push(eidx);
                            }
                        }
                        let mut sib_added = HashSet::new();
                        for (k, v) in sibling_scope.exported_symbols {
                            if !sub_scope.symbols.contains_key(&k)
                                && !sub_scope.instances.contains_key(&k)
                            {
                                sib_added.insert(k.clone());
                                sub_scope.symbols.insert(k, v);
                            }
                        }
                        for k in sibling_scope.exported_fact_symbols {
                            if sib_added.contains(&k) {
                                sub_scope.fact_symbols.insert(k);
                            }
                        }
                        for (k, v) in sibling_scope.exported_theorem_stmts {
                            if sib_added.contains(&k) {
                                sub_scope.theorem_stmts.insert(k, v);
                            }
                        }
                        for (k, v) in sibling_scope.exported_theorem_scopes {
                            if sib_added.contains(&k) {
                                sub_scope.theorem_scopes.insert(k, v);
                            }
                        }
                        for (k, v) in sibling_scope.exported_instances {
                            sub_scope.instances.entry(k).or_insert(v);
                        }
                    } else {
                        self.import_extends_into_scope(&cm, &mut sub_scope, false)?;
                    }
                }
            } else {
                self.import_extends_into_scope(ext, &mut sub_scope, false)?;
            }
        }
        let mut recursive_pending: HashMap<String, (OpId, usize)> = HashMap::new();
        for item in &sub.items {
            self.lower_top_item(sub, item, &mut sub_scope, &mut recursive_pending, false)?;
        }
        if let Some((missing, _)) = recursive_pending.into_iter().next() {
            return Err(SemaError::new(
                format!(
                    "RECURSIVE operator '{missing}' has no definition in module {}",
                    sub.name
                ),
                Some(sub.span),
                Some(sub.name.clone()),
            ));
        }
        let mut tmp_spec = CompiledSpec {
            root_module: sub.name.clone(),
            module_names: self.graph.module_names.clone(),
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: self.vars.clone(),
            constants: self.constants.clone(),
            declared_atoms: Vec::new(),
            ops: self.ops.clone(),
            assumes: self.assumes[saved_assumes_len..].to_vec(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        compute_fixed_point_levels(&mut tmp_spec);
        validate_higher_order_args(
            &tmp_spec,
            &self.with_rhs_checks,
            saved_ops_len,
            saved_with_len,
        )?;
        validate_prime_and_unchanged_levels(
            &tmp_spec,
            &self.with_rhs_checks,
            &self.proof_level_checks,
            &self.param_level_constraints,
            &self.recursive_locals,
            &self.theorem_op_ids,
            saved_ops_len,
            saved_with_len,
            saved_proof_len,
        )?;
        Ok(())
    }
}

fn apply_module_exports(
    exports: &ModuleExports,
    scope: &mut ModuleScope,
    export_inherited: bool,
    mut imported_ops: Option<&mut HashMap<String, (OpId, usize)>>,
) {
    for std_name in &exports.std_mods {
        scope.add_standard_module(std_name);
        if export_inherited {
            scope.exported_std_mods.insert(std_name.clone());
        }
    }
    for &eidx in &exports.extern_indices {
        if !scope.extern_indices.contains(&eidx) {
            scope.extern_indices.push(eidx);
        }
    }
    let mut added_names = HashSet::new();
    for (k, v) in &exports.symbols {
        if scope.symbols.contains_key(k) || scope.instances.contains_key(k) {
            continue;
        }
        added_names.insert(k.as_str());
        scope.symbols.insert(k.clone(), v.clone());
        if export_inherited {
            scope.exported_symbols.insert(k.clone(), v.clone());
        }
        if let Some(ops) = imported_ops.as_deref_mut()
            && let Some(&op_entry) = exports.ops.get(k)
        {
            ops.insert(k.clone(), op_entry);
        }
    }
    for k in &exports.fact_symbols {
        if added_names.contains(k.as_str()) {
            scope.fact_symbols.insert(k.clone());
            if export_inherited {
                scope.exported_fact_symbols.insert(k.clone());
            }
        }
    }
    for (k, v) in &exports.theorem_stmts {
        if added_names.contains(k.as_str()) {
            scope.theorem_stmts.insert(k.clone(), v.clone());
            if export_inherited {
                scope.exported_theorem_stmts.insert(k.clone(), v.clone());
            }
        }
    }
    for (k, v) in &exports.theorem_scopes {
        if added_names.contains(k.as_str()) {
            scope.theorem_scopes.insert(k.clone(), v.clone());
            if export_inherited {
                scope.exported_theorem_scopes.insert(k.clone(), v.clone());
            }
        }
    }
    for (k, v) in &exports.instances {
        if scope.symbols.contains_key(k) || scope.instances.contains_key(k) {
            continue;
        }
        scope.instances.insert(k.clone(), v.clone());
        if export_inherited {
            scope.exported_instances.insert(k.clone(), v.clone());
        }
    }
}

impl Compiler<'_> {
    #[allow(clippy::too_many_arguments)]
    fn validate_with_rhs(
        &mut self,
        mod_id: ModuleId,
        mod_name: &str,
        expected_arity: usize,
        rhs_expr: &Expr,
        rhs_snap: &ModuleScopeSnapshot,
        extra_params: &[OpParamAst],
        own_params_start: usize,
        max_level: OpLevel,
    ) -> Result<(), SemaError> {
        let sub_scope = ModuleScope::from_snapshot(mod_name, mod_id, rhs_snap.clone());
        let mut sub_lowerer = ExprLowerer::new(self, &sub_scope);
        let mut vis_params = Vec::with_capacity(extra_params.len());
        let mut hir_params = Vec::with_capacity(extra_params.len());
        for p in extra_params {
            let lid = sub_lowerer.alloc_local();
            vis_params.push((p.name.clone(), lid, p.arity));
            hir_params.push(OpParam {
                name: p.name.clone(),
                local: lid,
                arity: p.arity,
            });
        }
        push_instance_param_slice(&vis_params, own_params_start, &mut sub_lowerer);
        let lowered = sub_lowerer.lower_expr(rhs_expr)?;
        self.with_rhs_checks.push(WithRhsCheck {
            params: hir_params,
            own_params_start,
            expected_arity,
            expr: lowered,
            max_level,
            owner_op: None,
            let_span: None,
            outer_locals: Vec::new(),
            used_in_instance: false,
        });
        Ok(())
    }

    fn bind_probe_const_dummy(
        &mut self,
        name: &str,
        arity: usize,
        span: Span,
        mod_scope: &mut ModuleScope,
    ) -> Result<ConstId, SemaError> {
        let cid = ConstId(
            u16::try_from(self.constants.len())
                .map_err(|_| SemaError::new("Constant table overflow", Some(span), None))?,
        );
        let mut params = Vec::with_capacity(arity);
        for i in 0..arity {
            let lid = u16::try_from(i)
                .map_err(|_| SemaError::new("Constant parameter overflow", Some(span), None))?;
            params.push(OpParam {
                local: LocalId(lid),
                name: format!("_c{i}"),
                arity: 0,
            });
        }
        let op_id = self.alloc_op_placeholder(
            name.to_owned(),
            mod_scope.mod_id,
            params,
            false,
            span,
            true,
        )?;
        self.ops[usize::from(op_id.0)].body = OpBody::Constant(cid);
        self.constants.push(ConstDecl {
            id: cid,
            op_id,
            name: name.to_owned(),
            span,
        });
        let sym = Sym::Const(cid, op_id, arity);
        mod_scope.symbols.insert(name.to_owned(), sym.clone());
        mod_scope.exported_symbols.insert(name.to_owned(), sym);
        Ok(cid)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_instance_param(
        &mut self,
        name: &str,
        arity: usize,
        span: Span,
        is_const: bool,
        mod_scope: &mut ModuleScope,
        state: &mut InstanceBuildState<'_>,
    ) -> Result<(), SemaError> {
        if state.probe_const_dummies && is_const {
            let cid = self.bind_probe_const_dummy(name, arity, span, mod_scope)?;
            state.probe_dummy_const_ids.insert(cid);
            return Ok(());
        }
        let max_level = if is_const {
            if state.target_is_constant {
                OpLevel::Temporal
            } else {
                OpLevel::Constant
            }
        } else {
            OpLevel::State
        };
        let with_check_idx = if let Some((rhs_expr, rhs_snap)) = state.explicit_subs.get(name) {
            state.matched_subs.insert(name.to_owned());
            if arity == 0
                && !state.collect_probe_targets
                && let Some(parent_sym) = state.parent_snap.symbols.get(name)
                && parent_sym.arity() > 0
            {
                return Err(SemaError::new(
                    format!(
                        "Wrong number of arguments (0) given to operator '{name}', which requires {} arguments.",
                        parent_sym.arity()
                    ),
                    Some(span),
                    Some(mod_scope.mod_name.clone()),
                ));
            }
            self.validate_with_rhs(
                mod_scope.mod_id,
                &mod_scope.mod_name,
                arity,
                rhs_expr,
                rhs_snap,
                state.extra_params,
                state.own_params_start,
                max_level,
            )?;
            Some(self.with_rhs_checks.len() - 1)
        } else if max_level < OpLevel::Temporal
            && !state.extra_params[state.inst_params_start..]
                .iter()
                .any(|p| p.name == name)
            && matches!(state.parent_snap.symbols.get(name), Some(s) if s.arity() == arity)
        {
            let ident_rhs = Expr::Ident(name.to_owned(), span);
            self.validate_with_rhs(
                mod_scope.mod_id,
                &mod_scope.mod_name,
                arity,
                &ident_rhs,
                state.parent_snap,
                state.extra_params,
                state.own_params_start,
                max_level,
            )?;
            Some(self.with_rhs_checks.len() - 1)
        } else {
            None
        };
        let lowered_rhs_arity = with_check_idx.map(|idx| match &self.with_rhs_checks[idx].expr {
            HirExpr::Lambda { params, .. } => params.len(),
            HirExpr::OpRef { op, .. } => self.ops[usize::from(op.0)].params.len(),
            _ => 0,
        });
        let sym = resolve_instance_param_sym(
            name,
            arity,
            max_level,
            with_check_idx,
            lowered_rhs_arity,
            state.explicit_subs,
            state.extra_params,
            state.own_params_start,
            state.parent_snap,
            state.target_name,
            span,
        )?;
        let sym = if !is_const && let Some((scope_id, _)) = state.enabled_scope {
            let slot = state.next_enabled_slot;
            state.next_enabled_slot += 1;
            Sym::InstVar {
                scope_id,
                slot,
                inner: Box::new(sym),
            }
        } else {
            sym
        };
        mod_scope.symbols.insert(name.to_owned(), sym.clone());
        mod_scope.exported_symbols.insert(name.to_owned(), sym);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_explicit_with_sym(
    name: &str,
    arity: usize,
    max_level: OpLevel,
    with_check_idx: Option<usize>,
    lowered_rhs_arity: Option<usize>,
    rhs_expr: &Expr,
    rhs_snap: &ModuleScopeSnapshot,
    extra_params: &[OpParamAst],
    own_params_start: usize,
    target_mod: &str,
    span: Span,
) -> Result<Sym, SemaError> {
    let err = |msg: String| SemaError::new(msg, Some(span), Some(target_mod.to_owned()));
    match rhs_expr {
        Expr::Ident(target_op, _) => {
            let resolved_arity = extra_params[own_params_start..]
                .iter()
                .rev()
                .find(|p| &p.name == target_op)
                .map(|p| p.arity)
                .or_else(|| rhs_snap.symbols.get(target_op).map(Sym::arity));
            if let Some(got_arity) = resolved_arity
                && got_arity != arity
            {
                return Err(err(format!(
                    "Arity mismatch for '{name}' in WITH clause of INSTANCE {target_mod}: expected arity {arity}, got {got_arity}"
                )));
            }
            if arity > 0 {
                match rhs_snap.symbols.get(target_op) {
                    Some(Sym::Op(op_id, op_arity) | Sym::Const(_, op_id, op_arity)) => {
                        return Ok(Sym::SubstOp(*op_id, *op_arity, with_check_idx));
                    }
                    Some(Sym::InstOp {
                        op,
                        declared_arity,
                        implicit_params,
                    }) if *implicit_params == 0 => {
                        return Ok(Sym::SubstOp(*op, *declared_arity, with_check_idx));
                    }
                    _ => {}
                }
            }
        }
        Expr::Lambda { params, .. } if params.len() != arity => {
            return Err(err(format!(
                "Arity mismatch for '{name}' in WITH clause of INSTANCE {target_mod}: expected arity {arity}, got {}",
                params.len()
            )));
        }
        Expr::Lambda { .. } => {}
        Expr::Qualified { .. } => {
            let got_arity = match lowered_rhs_arity {
                Some(a) => a,
                None => validate_with_qualified_arity(rhs_expr, rhs_snap, target_mod, span)?,
            };
            if got_arity != arity {
                return Err(err(format!(
                    "Arity mismatch for '{name}' in WITH clause of INSTANCE {target_mod}: expected arity {arity}, got {got_arity}"
                )));
            }
        }
        Expr::Call { callee, .. } if matches!(callee.as_ref(), Expr::Qualified { .. }) => {
            let got_arity = match lowered_rhs_arity {
                Some(a) => a,
                None => validate_with_qualified_arity(rhs_expr, rhs_snap, target_mod, span)?,
            };
            if got_arity != arity {
                return Err(err(format!(
                    "Arity mismatch for '{name}' in WITH clause of INSTANCE {target_mod}: expected arity {arity}, got {got_arity}"
                )));
            }
        }
        _ if arity > 0 => {
            return Err(err(format!(
                "Arity mismatch for '{name}' in WITH clause of INSTANCE {target_mod}: expected arity {arity}, got 0"
            )));
        }
        _ => {}
    }
    Ok(Sym::SubstExpr(Box::new(SubstExprInfo {
        rhs: rhs_expr.clone(),
        snap: rhs_snap.clone(),
        own_start: own_params_start,
        visible: extra_params.len(),
        arity,
        max_level,
        with_check_idx,
    })))
}

fn decompose_qualified_segments(mut cur: &Expr) -> Option<Vec<(&str, &[Expr])>> {
    let mut segments: Vec<(&str, &[Expr])> = Vec::new();
    loop {
        match cur {
            Expr::Qualified { module, name, .. } => {
                segments.push((name.as_str(), &[]));
                cur = module;
            }
            Expr::Call { callee, args, .. } => match callee.as_ref() {
                Expr::Qualified { module, name, .. } => {
                    segments.push((name.as_str(), args.as_slice()));
                    cur = module;
                }
                Expr::Ident(name, _) => {
                    segments.push((name.as_str(), args.as_slice()));
                    break;
                }
                _ => return None,
            },
            Expr::Ident(name, _) => {
                segments.push((name.as_str(), &[]));
                break;
            }
            _ => return None,
        }
    }
    if segments.len() < 2 {
        return None;
    }
    segments.reverse();
    Some(segments)
}

type AstSelectorList<'a> = Vec<(&'a str, Option<&'a [Expr]>)>;
type LabeledExprPath<'e> = (Vec<&'e [LetDefAst]>, &'e [String], &'e Expr);
type HirSelectorList<'s> = Vec<(&'s str, Option<Vec<HirExpr>>)>;

fn decompose_step_ref_qualified_chain(mut cur: &Expr) -> Option<(u32, &str, AstSelectorList<'_>)> {
    let mut rev: Vec<(&str, Option<&[Expr]>)> = Vec::new();
    let (level, name, base_sels) = loop {
        match cur {
            Expr::Qualified { module, name, .. } => {
                rev.push((name.as_str(), None));
                cur = module;
            }
            Expr::Call { callee, args, .. } => match callee.as_ref() {
                Expr::Qualified { module, name, .. } => {
                    rev.push((name.as_str(), Some(args.as_slice())));
                    cur = module;
                }
                _ => return None,
            },
            Expr::StepRef {
                level,
                name,
                selectors,
                ..
            } => {
                break (*level, name.as_str(), selectors.as_slice());
            }
            _ => return None,
        }
    };
    let mut all = Vec::with_capacity(base_sels.len() + rev.len());
    for (sel, _) in base_sels {
        all.push((sel.as_str(), None));
    }
    rev.reverse();
    all.extend(rev);
    Some((level, name, all))
}

fn validate_with_qualified_arity(
    rhs_expr: &Expr,
    rhs_snap: &ModuleScopeSnapshot,
    target_mod: &str,
    span: Span,
) -> Result<usize, SemaError> {
    let err = |msg: String| SemaError::new(msg, Some(span), Some(target_mod.to_owned()));
    let Some(segments) = decompose_qualified_segments(rhs_expr) else {
        return Err(err("Invalid qualified module expression".to_owned()));
    };
    let (root_inst_name, inst_args_ast) = segments[0];
    if segments.len() == 2
        && segments[1].0 == ":"
        && segments[1].1.is_empty()
        && inst_args_ast.is_empty()
    {
        return match rhs_snap.symbols.get(root_inst_name) {
            Some(sym) => Ok(sym.arity()),
            None => Err(err(format!(
                "Unknown theorem or operator '{root_inst_name}'"
            ))),
        };
    }
    let Some(mut inst) = rhs_snap
        .let_instances
        .get(root_inst_name)
        .map(|(i, _)| i.clone())
        .or_else(|| rhs_snap.instances.get(root_inst_name).cloned())
    else {
        return Err(err(format!("Unknown module instance '{root_inst_name}'")));
    };
    if inst_args_ast.len() != inst.inst_params_len {
        return Err(err(format!(
            "Instance '{root_inst_name}' expects {} parameter(s), got {}",
            inst.inst_params_len,
            inst_args_ast.len()
        )));
    }
    let mut provided = inst.outer_implicit_params + inst_args_ast.len();
    for &(seg, seg_args_ast) in &segments[1..segments.len() - 1] {
        let Some(next_inst) = inst.sub_instances.get(seg).cloned() else {
            return Err(err(format!("Unknown nested instance '{seg}'")));
        };
        if seg_args_ast.len() != next_inst.inst_params_len {
            return Err(err(format!(
                "Instance '{seg}' expects {} parameter(s), got {}",
                next_inst.inst_params_len,
                seg_args_ast.len()
            )));
        }
        provided += seg_args_ast.len();
        inst = next_inst;
    }
    let (target_op, trailing_args) = *segments.last().expect("segments non-empty");
    let Some(&(_op_id, total_arity)) = inst.ops.get(target_op) else {
        return Err(err(format!(
            "Operator '{target_op}' not found in instance '{root_inst_name}'"
        )));
    };
    if !trailing_args.is_empty() {
        if provided + trailing_args.len() != total_arity {
            return Err(err(format!(
                "Qualified operator '{root_inst_name}!{target_op}' expects {} argument(s), got {}",
                total_arity.saturating_sub(provided),
                trailing_args.len()
            )));
        }
        return Ok(0);
    }
    total_arity.checked_sub(provided).ok_or_else(|| {
        err(format!(
            "Qualified operator '{root_inst_name}!{target_op}' has invalid parameter count"
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_instance_param_sym(
    name: &str,
    arity: usize,
    max_level: OpLevel,
    with_check_idx: Option<usize>,
    lowered_rhs_arity: Option<usize>,
    explicit_subs: &HashMap<String, (Expr, ModuleScopeSnapshot)>,
    extra_params: &[OpParamAst],
    own_params_start: usize,
    parent_snap: &ModuleScopeSnapshot,
    target_mod: &str,
    span: Span,
) -> Result<Sym, SemaError> {
    if let Some((rhs_expr, rhs_snap)) = explicit_subs.get(name) {
        return resolve_explicit_with_sym(
            name,
            arity,
            max_level,
            with_check_idx,
            lowered_rhs_arity,
            rhs_expr,
            rhs_snap,
            extra_params,
            own_params_start,
            target_mod,
            span,
        );
    }
    if let Some(param) = extra_params[own_params_start..]
        .iter()
        .rev()
        .find(|p| p.name == name)
    {
        if param.arity != arity {
            return Err(SemaError::new(
                format!(
                    "Arity mismatch for implicit parameter '{name}' in INSTANCE {target_mod}: expected arity {arity}, got {}",
                    param.arity
                ),
                Some(span),
                Some(target_mod.to_owned()),
            ));
        }
        return Ok(Sym::SubstExpr(Box::new(SubstExprInfo {
            rhs: Expr::Ident(name.to_owned(), span),
            snap: parent_snap.clone(),
            own_start: own_params_start,
            visible: extra_params.len(),
            arity,
            max_level,
            with_check_idx,
        })));
    }
    if let Some(parent_sym) = parent_snap.symbols.get(name) {
        let got_arity = parent_sym.arity();
        if got_arity != arity {
            return Err(SemaError::new(
                format!(
                    "Arity mismatch for implicit parameter '{name}' in INSTANCE {target_mod}: expected arity {arity}, got {got_arity}"
                ),
                Some(span),
                Some(target_mod.to_owned()),
            ));
        }
        if with_check_idx.is_some() && matches!(parent_sym, Sym::CapturedLocal(..)) {
            return Ok(Sym::SubstExpr(Box::new(SubstExprInfo {
                rhs: Expr::Ident(name.to_owned(), span),
                snap: parent_snap.clone(),
                own_start: own_params_start,
                visible: extra_params.len(),
                arity,
                max_level,
                with_check_idx,
            })));
        }
        return Ok(parent_sym.clone());
    }
    if let Some((lam_expr, got_arity)) = std_op_subst_expr(name, &parent_snap.std_mods, span) {
        if got_arity != arity {
            return Err(SemaError::new(
                format!(
                    "Arity mismatch for implicit parameter '{name}' in INSTANCE {target_mod}: expected arity {arity}, got {got_arity}"
                ),
                Some(span),
                Some(target_mod.to_owned()),
            ));
        }
        return Ok(Sym::SubstExpr(Box::new(SubstExprInfo {
            rhs: lam_expr,
            snap: parent_snap.clone(),
            own_start: own_params_start,
            visible: extra_params.len(),
            arity: got_arity,
            max_level,
            with_check_idx,
        })));
    }
    Err(SemaError::new(
        format!("Missing substitution for parameter '{name}' in INSTANCE {target_mod}"),
        Some(span),
        Some(target_mod.to_owned()),
    ))
}

#[derive(Clone, Debug)]
struct ModuleScope {
    mod_name: String,
    mod_id: ModuleId,
    symbols: HashMap<String, Sym>,
    exported_symbols: HashMap<String, Sym>,
    fact_symbols: HashSet<String>,
    exported_fact_symbols: HashSet<String>,
    theorem_stmts: HashMap<String, TheoremStmtAst>,
    exported_theorem_stmts: HashMap<String, TheoremStmtAst>,
    theorem_scopes: HashMap<String, TheoremScopeInfo>,
    exported_theorem_scopes: HashMap<String, TheoremScopeInfo>,
    instances: HashMap<String, InstInfo>,
    exported_instances: HashMap<String, InstInfo>,
    let_instances: HashMap<String, (InstInfo, Vec<usize>)>,
    submodules: HashMap<String, SubmoduleEntry>,
    std_mods: HashSet<String>,
    exported_std_mods: HashSet<String>,
    extern_indices: Vec<usize>,
    enabled_scope: Option<(u32, u16)>,
}

impl ModuleScope {
    fn new(mod_name: &str, mod_id: ModuleId) -> Self {
        let mut symbols = HashMap::new();
        symbols.insert("BOOLEAN".to_owned(), Sym::BooleanSet);
        symbols.insert("STRING".to_owned(), Sym::BuiltinSet(BuiltinSet::Str));
        Self {
            mod_name: mod_name.to_owned(),
            mod_id,
            symbols,
            exported_symbols: HashMap::new(),
            fact_symbols: HashSet::new(),
            exported_fact_symbols: HashSet::new(),
            theorem_stmts: HashMap::new(),
            exported_theorem_stmts: HashMap::new(),
            theorem_scopes: HashMap::new(),
            exported_theorem_scopes: HashMap::new(),
            instances: HashMap::new(),
            exported_instances: HashMap::new(),
            let_instances: HashMap::new(),
            submodules: HashMap::new(),
            std_mods: HashSet::new(),
            exported_std_mods: HashSet::new(),
            extern_indices: Vec::new(),
            enabled_scope: None,
        }
    }

    fn snapshot(&self) -> ModuleScopeSnapshot {
        ModuleScopeSnapshot {
            symbols: self.symbols.clone(),
            fact_symbols: self.fact_symbols.clone(),
            theorem_stmts: self.theorem_stmts.clone(),
            theorem_scopes: self.theorem_scopes.clone(),
            instances: self.instances.clone(),
            let_instances: self.let_instances.clone(),
            submodules: self.submodules.clone(),
            std_mods: self.std_mods.clone(),
            extern_indices: self.extern_indices.clone(),
            enabled_scope: self.enabled_scope,
        }
    }

    fn from_snapshot(mod_name: &str, mod_id: ModuleId, snap: ModuleScopeSnapshot) -> Self {
        Self {
            mod_name: mod_name.to_owned(),
            mod_id,
            symbols: snap.symbols,
            exported_symbols: HashMap::new(),
            fact_symbols: snap.fact_symbols,
            exported_fact_symbols: HashSet::new(),
            theorem_stmts: snap.theorem_stmts,
            exported_theorem_stmts: HashMap::new(),
            theorem_scopes: snap.theorem_scopes,
            exported_theorem_scopes: HashMap::new(),
            instances: snap.instances,
            exported_instances: HashMap::new(),
            let_instances: snap.let_instances,
            submodules: snap.submodules,
            std_mods: snap.std_mods,
            exported_std_mods: HashSet::new(),
            extern_indices: snap.extern_indices,
            enabled_scope: snap.enabled_scope,
        }
    }

    fn add_standard_module_preserving(&mut self, name: &str) {
        let mut tmp = Self::new(&self.mod_name, self.mod_id);
        tmp.add_standard_module(name);
        self.std_mods.extend(tmp.std_mods);
        for (k, v) in tmp.symbols {
            if !self.instances.contains_key(&k) {
                self.symbols.entry(k).or_insert(v);
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn add_standard_module(&mut self, name: &str) {
        self.std_mods.insert(name.to_owned());
        match name {
            "Naturals" | "NaturalsInduction" => {
                self.symbols
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
            }
            "Integers" => {
                self.symbols
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
                self.symbols
                    .insert("Int".to_owned(), Sym::BuiltinSet(BuiltinSet::Int));
            }
            "Reals" => {
                self.symbols
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
                self.symbols
                    .insert("Int".to_owned(), Sym::BuiltinSet(BuiltinSet::Int));
                self.symbols
                    .insert("Real".to_owned(), Sym::BuiltinSet(BuiltinSet::Real));
                self.symbols
                    .insert("Infinity".to_owned(), Sym::Builtin(BuiltinOp::Infinity, 0));
            }
            "RealTime" => {
                self.add_standard_module("Reals");
                self.symbols
                    .insert("RTBound".to_owned(), Sym::Builtin(BuiltinOp::RTBound, 4));
                self.symbols
                    .insert("RTnow".to_owned(), Sym::Builtin(BuiltinOp::RTnow, 1));
            }
            "FiniteSets" => {
                self.symbols.insert(
                    "IsFiniteSet".to_owned(),
                    Sym::Builtin(BuiltinOp::IsFiniteSet, 1),
                );
                self.symbols.insert(
                    "Cardinality".to_owned(),
                    Sym::Builtin(BuiltinOp::Cardinality, 1),
                );
            }
            "Sequences" => {
                self.symbols
                    .insert("Seq".to_owned(), Sym::Builtin(BuiltinOp::Seq, 1));
                self.symbols
                    .insert("Len".to_owned(), Sym::Builtin(BuiltinOp::Len, 1));
                self.symbols
                    .insert("Head".to_owned(), Sym::Builtin(BuiltinOp::Head, 1));
                self.symbols
                    .insert("Tail".to_owned(), Sym::Builtin(BuiltinOp::Tail, 1));
                self.symbols
                    .insert("Append".to_owned(), Sym::Builtin(BuiltinOp::Append, 2));
                self.symbols
                    .insert("SubSeq".to_owned(), Sym::Builtin(BuiltinOp::SubSeq, 3));
                self.symbols.insert(
                    "SelectSeq".to_owned(),
                    Sym::Builtin(BuiltinOp::SelectSeq, 2),
                );
            }
            "Strings" => {
                self.symbols
                    .insert("STRING".to_owned(), Sym::BuiltinSet(BuiltinSet::Str));
                self.symbols
                    .insert("Len".to_owned(), Sym::Builtin(BuiltinOp::Len, 1));
                self.symbols
                    .insert("SubSeq".to_owned(), Sym::Builtin(BuiltinOp::SubSeq, 3));
            }
            "TLC" => {
                self.symbols
                    .insert("Print".to_owned(), Sym::Builtin(BuiltinOp::Print, 2));
                self.symbols
                    .insert("PrintT".to_owned(), Sym::Builtin(BuiltinOp::PrintT, 1));
                self.symbols
                    .insert("Assert".to_owned(), Sym::Builtin(BuiltinOp::Assert, 2));
                self.symbols.insert(
                    "Permutations".to_owned(),
                    Sym::Builtin(BuiltinOp::Permutations, 1),
                );
                self.symbols.insert(
                    "RandomElement".to_owned(),
                    Sym::Builtin(BuiltinOp::RandomElement, 1),
                );
                self.symbols
                    .insert("SortSeq".to_owned(), Sym::Builtin(BuiltinOp::SortSeq, 2));
                self.symbols
                    .insert("ToString".to_owned(), Sym::Builtin(BuiltinOp::ToString, 1));
                self.symbols
                    .insert("Any".to_owned(), Sym::Builtin(BuiltinOp::Any, 0));
                self.symbols
                    .insert("TLCGet".to_owned(), Sym::Builtin(BuiltinOp::TLCGet, 1));
                self.symbols
                    .insert("TLCSet".to_owned(), Sym::Builtin(BuiltinOp::TLCSet, 2));
                self.symbols
                    .insert("JavaTime".to_owned(), Sym::Builtin(BuiltinOp::JavaTime, 0));
                self.symbols
                    .insert("TLCEval".to_owned(), Sym::Builtin(BuiltinOp::TLCEval, 1));
            }
            "TLCExt" => {
                self.symbols
                    .insert("TLCFP".to_owned(), Sym::Builtin(BuiltinOp::TLCFP, 1));
                self.symbols
                    .insert("TLCDefer".to_owned(), Sym::Builtin(BuiltinOp::TLCDefer, 1));
            }
            "Bags" => {
                self.add_standard_module("TLC");
                self.symbols
                    .insert("EmptyBag".to_owned(), Sym::Builtin(BuiltinOp::EmptyBag, 0));
                self.symbols
                    .insert("IsABag".to_owned(), Sym::Builtin(BuiltinOp::IsABag, 1));
                self.symbols
                    .insert("BagToSet".to_owned(), Sym::Builtin(BuiltinOp::BagToSet, 1));
                self.symbols
                    .insert("SetToBag".to_owned(), Sym::Builtin(BuiltinOp::SetToBag, 1));
                self.symbols
                    .insert("BagIn".to_owned(), Sym::Builtin(BuiltinOp::BagIn, 2));
                self.symbols
                    .insert("CopiesIn".to_owned(), Sym::Builtin(BuiltinOp::CopiesIn, 2));
                self.symbols
                    .insert("\\oplus".to_owned(), Sym::Builtin(BuiltinOp::BagAdd, 2));
                self.symbols
                    .insert("\\ominus".to_owned(), Sym::Builtin(BuiltinOp::BagSub, 2));
                self.symbols.insert(
                    "\\sqsubseteq".to_owned(),
                    Sym::Builtin(BuiltinOp::BagLeq, 2),
                );
                self.symbols
                    .insert("BagUnion".to_owned(), Sym::Builtin(BuiltinOp::BagUnion, 1));
                self.symbols
                    .insert("SubBag".to_owned(), Sym::Builtin(BuiltinOp::SubBag, 1));
                self.symbols
                    .insert("BagOfAll".to_owned(), Sym::Builtin(BuiltinOp::BagOfAll, 2));
                self.symbols.insert(
                    "BagCardinality".to_owned(),
                    Sym::Builtin(BuiltinOp::BagCardinality, 1),
                );
            }
            "Randomization" => {
                self.symbols.insert(
                    "RandomSubset".to_owned(),
                    Sym::Builtin(BuiltinOp::RandomSubset, 2),
                );
                self.symbols.insert(
                    "RandomSetOfSubsets".to_owned(),
                    Sym::Builtin(BuiltinOp::RandomSetOfSubsets, 3),
                );
                self.symbols.insert(
                    "TestRandomSetOfSubsets".to_owned(),
                    Sym::Builtin(BuiltinOp::TestRandomSetOfSubsets, 3),
                );
            }
            "Toolbox" => {
                self.symbols.insert(
                    "_TETrace".to_owned(),
                    Sym::Builtin(BuiltinOp::ToolboxTETrace, 0),
                );
                self.symbols.insert(
                    "_TEPosition".to_owned(),
                    Sym::Builtin(BuiltinOp::ToolboxTEPosition, 0),
                );
            }
            "TransitiveClosure" => {
                self.symbols
                    .insert("Warshall".to_owned(), Sym::Builtin(BuiltinOp::Warshall, 1));
            }
            "SequencesExt" => {
                self.symbols
                    .insert("Cons".to_owned(), Sym::Builtin(BuiltinOp::Cons, 2));
                self.symbols.insert(
                    "SelectInSeq".to_owned(),
                    Sym::Builtin(BuiltinOp::SelectInSeq, 2),
                );
                self.symbols
                    .insert("InsertAt".to_owned(), Sym::Builtin(BuiltinOp::InsertAt, 3));
            }
            "TLAPS" => {
                for pragma in [
                    "Isa",
                    "Zenon",
                    "SMT",
                    "CVC3",
                    "Yices",
                    "Z3",
                    "Smb",
                    "Cooper",
                    "Spass",
                    "LS4",
                    "SetExtensionality",
                    "SimpleArithmetic",
                    "Auto",
                    "Blast",
                    "Force",
                    "Propositional",
                    "AllProvers",
                    "AllSMT",
                    "AllIsa",
                    "Slow",
                    "Slower",
                    "Slowest",
                    "VerySlow",
                    "SlowerZenon",
                    "VerySlowZenon",
                    "SlowestZenon",
                    "IsaWithSetTheory",
                    "IsaM",
                ] {
                    self.symbols
                        .insert(pragma.to_owned(), Sym::BoolLiteral(true));
                }
            }
            _ => {}
        }
    }

    fn is_imported_std_op(&self, name: &str) -> bool {
        std_mods_has_op(&self.std_mods, name)
    }
}

fn std_mods_has_op(std_mods: &HashSet<String>, name: &str) -> bool {
    let has_nat = [
        "Naturals",
        "Integers",
        "Reals",
        "RealTime",
        "NaturalsInduction",
    ]
    .iter()
    .any(|m| std_mods.contains(*m));
    if has_nat
        && matches!(
            name,
            "+" | "-" | "*" | "\\div" | "%" | "^" | ".." | "<" | ">" | "<=" | ">="
        )
    {
        return true;
    }
    if (std_mods.contains("Integers")
        || std_mods.contains("Reals")
        || std_mods.contains("RealTime"))
        && name == "-."
    {
        return true;
    }
    if (std_mods.contains("Reals") || std_mods.contains("RealTime")) && name == "/" {
        return true;
    }
    if (std_mods.contains("Sequences") || std_mods.contains("Strings")) && name == "\\o" {
        return true;
    }
    if std_mods.contains("Bags") && matches!(name, "\\oplus" | "\\ominus" | "\\sqsubseteq") {
        return true;
    }
    if std_mods.contains("Bitwise") && matches!(name, "&" | "|" | "^^") {
        return true;
    }
    (std_mods.contains("TLC") || std_mods.contains("Bags")) && matches!(name, ":>" | "@@")
}

#[derive(Clone, Copy)]
enum StdExportKind {
    Set(BuiltinSet),
    Builtin(BuiltinOp, usize),
    UnaryOp(UnaryOp),
    BinOp(BinOp),
}

impl StdExportKind {
    const fn arity(self) -> usize {
        match self {
            Self::Set(_) => 0,
            Self::Builtin(_, a) => a,
            Self::UnaryOp(_) => 1,
            Self::BinOp(_) => 2,
        }
    }
}

#[allow(clippy::too_many_lines)]
fn std_module_inst_exports(name: &str) -> Vec<(&'static str, StdExportKind)> {
    let naturals = [
        ("Nat", StdExportKind::Set(BuiltinSet::Nat)),
        ("+", StdExportKind::BinOp(BinOp::Add)),
        ("-", StdExportKind::BinOp(BinOp::Sub)),
        ("*", StdExportKind::BinOp(BinOp::Mul)),
        ("\\div", StdExportKind::BinOp(BinOp::IntDiv)),
        ("%", StdExportKind::BinOp(BinOp::Mod)),
        ("^", StdExportKind::BinOp(BinOp::Pow)),
        ("..", StdExportKind::BinOp(BinOp::Range)),
        ("<", StdExportKind::BinOp(BinOp::Lt)),
        (">", StdExportKind::BinOp(BinOp::Gt)),
        ("<=", StdExportKind::BinOp(BinOp::Le)),
        (">=", StdExportKind::BinOp(BinOp::Ge)),
    ];
    match name {
        "Naturals" | "NaturalsInduction" => naturals.to_vec(),
        "Integers" => {
            let mut out = naturals.to_vec();
            out.push(("Int", StdExportKind::Set(BuiltinSet::Int)));
            out.push(("-.", StdExportKind::UnaryOp(UnaryOp::Neg)));
            out
        }
        "Reals" => {
            let mut out = naturals.to_vec();
            out.push(("Int", StdExportKind::Set(BuiltinSet::Int)));
            out.push(("Real", StdExportKind::Set(BuiltinSet::Real)));
            out.push(("Infinity", StdExportKind::Builtin(BuiltinOp::Infinity, 0)));
            out.push(("-.", StdExportKind::UnaryOp(UnaryOp::Neg)));
            out.push(("/", StdExportKind::BinOp(BinOp::RealDiv)));
            out
        }
        "FiniteSets" => vec![
            (
                "IsFiniteSet",
                StdExportKind::Builtin(BuiltinOp::IsFiniteSet, 1),
            ),
            (
                "Cardinality",
                StdExportKind::Builtin(BuiltinOp::Cardinality, 1),
            ),
        ],
        "Sequences" => vec![
            ("\\o", StdExportKind::BinOp(BinOp::Concat)),
            ("Seq", StdExportKind::Builtin(BuiltinOp::Seq, 1)),
            ("Len", StdExportKind::Builtin(BuiltinOp::Len, 1)),
            ("Head", StdExportKind::Builtin(BuiltinOp::Head, 1)),
            ("Tail", StdExportKind::Builtin(BuiltinOp::Tail, 1)),
            ("Append", StdExportKind::Builtin(BuiltinOp::Append, 2)),
            ("SubSeq", StdExportKind::Builtin(BuiltinOp::SubSeq, 3)),
            ("SelectSeq", StdExportKind::Builtin(BuiltinOp::SelectSeq, 2)),
        ],
        "Strings" => vec![
            ("STRING", StdExportKind::Set(BuiltinSet::Str)),
            ("\\o", StdExportKind::BinOp(BinOp::Concat)),
            ("Len", StdExportKind::Builtin(BuiltinOp::Len, 1)),
            ("SubSeq", StdExportKind::Builtin(BuiltinOp::SubSeq, 3)),
        ],
        "TLC" => vec![
            ("Print", StdExportKind::Builtin(BuiltinOp::Print, 2)),
            ("PrintT", StdExportKind::Builtin(BuiltinOp::PrintT, 1)),
            ("Assert", StdExportKind::Builtin(BuiltinOp::Assert, 2)),
            (
                "Permutations",
                StdExportKind::Builtin(BuiltinOp::Permutations, 1),
            ),
            (
                "RandomElement",
                StdExportKind::Builtin(BuiltinOp::RandomElement, 1),
            ),
            ("SortSeq", StdExportKind::Builtin(BuiltinOp::SortSeq, 2)),
            ("ToString", StdExportKind::Builtin(BuiltinOp::ToString, 1)),
            ("Any", StdExportKind::Builtin(BuiltinOp::Any, 0)),
            ("TLCGet", StdExportKind::Builtin(BuiltinOp::TLCGet, 1)),
            ("TLCSet", StdExportKind::Builtin(BuiltinOp::TLCSet, 2)),
            ("JavaTime", StdExportKind::Builtin(BuiltinOp::JavaTime, 0)),
            ("TLCEval", StdExportKind::Builtin(BuiltinOp::TLCEval, 1)),
            (":>", StdExportKind::BinOp(BinOp::MapTo)),
            ("@@", StdExportKind::BinOp(BinOp::FuncCombine)),
        ],
        "TLCExt" => vec![
            ("TLCFP", StdExportKind::Builtin(BuiltinOp::TLCFP, 1)),
            ("TLCDefer", StdExportKind::Builtin(BuiltinOp::TLCDefer, 1)),
            ("AssertEq", StdExportKind::Builtin(BuiltinOp::AssertEq, 2)),
            (
                "AssertError",
                StdExportKind::Builtin(BuiltinOp::AssertError, 2),
            ),
            ("TLCNoOp", StdExportKind::Builtin(BuiltinOp::TLCNoOp, 1)),
            (
                "TLCModelValue",
                StdExportKind::Builtin(BuiltinOp::TLCModelValue, 1),
            ),
            (
                "TLCGetOrDefault",
                StdExportKind::Builtin(BuiltinOp::TLCGetOrDefault, 2),
            ),
            ("Trace", StdExportKind::Builtin(BuiltinOp::Trace, 0)),
            ("ToTrace", StdExportKind::Builtin(BuiltinOp::ToTrace, 1)),
            (
                "CounterExample",
                StdExportKind::Builtin(BuiltinOp::CounterExample, 0),
            ),
            (
                "PickSuccessor",
                StdExportKind::Builtin(BuiltinOp::PickSuccessor, 1),
            ),
            ("TLCCache", StdExportKind::Builtin(BuiltinOp::TLCCache, 2)),
        ],
        "Bags" => vec![
            ("EmptyBag", StdExportKind::Builtin(BuiltinOp::EmptyBag, 0)),
            ("IsABag", StdExportKind::Builtin(BuiltinOp::IsABag, 1)),
            ("BagToSet", StdExportKind::Builtin(BuiltinOp::BagToSet, 1)),
            ("SetToBag", StdExportKind::Builtin(BuiltinOp::SetToBag, 1)),
            ("BagIn", StdExportKind::Builtin(BuiltinOp::BagIn, 2)),
            ("CopiesIn", StdExportKind::Builtin(BuiltinOp::CopiesIn, 2)),
            ("\\oplus", StdExportKind::Builtin(BuiltinOp::BagAdd, 2)),
            ("\\ominus", StdExportKind::Builtin(BuiltinOp::BagSub, 2)),
            ("\\sqsubseteq", StdExportKind::Builtin(BuiltinOp::BagLeq, 2)),
            ("BagUnion", StdExportKind::Builtin(BuiltinOp::BagUnion, 1)),
            ("SubBag", StdExportKind::Builtin(BuiltinOp::SubBag, 1)),
            ("BagOfAll", StdExportKind::Builtin(BuiltinOp::BagOfAll, 2)),
            (
                "BagCardinality",
                StdExportKind::Builtin(BuiltinOp::BagCardinality, 1),
            ),
        ],
        "Randomization" => vec![
            (
                "RandomSubset",
                StdExportKind::Builtin(BuiltinOp::RandomSubset, 2),
            ),
            (
                "RandomSetOfSubsets",
                StdExportKind::Builtin(BuiltinOp::RandomSetOfSubsets, 3),
            ),
            (
                "TestRandomSetOfSubsets",
                StdExportKind::Builtin(BuiltinOp::TestRandomSetOfSubsets, 3),
            ),
        ],
        "Toolbox" => vec![
            (
                "_TETrace",
                StdExportKind::Builtin(BuiltinOp::ToolboxTETrace, 0),
            ),
            (
                "_TEPosition",
                StdExportKind::Builtin(BuiltinOp::ToolboxTEPosition, 0),
            ),
        ],
        "TransitiveClosure" => {
            vec![("Warshall", StdExportKind::Builtin(BuiltinOp::Warshall, 1))]
        }
        "SequencesExt" => vec![
            ("Cons", StdExportKind::Builtin(BuiltinOp::Cons, 2)),
            (
                "SelectInSeq",
                StdExportKind::Builtin(BuiltinOp::SelectInSeq, 2),
            ),
            ("InsertAt", StdExportKind::Builtin(BuiltinOp::InsertAt, 3)),
        ],
        _ => Vec::new(),
    }
}

fn std_op_subst_expr(name: &str, std_mods: &HashSet<String>, span: Span) -> Option<(Expr, usize)> {
    if !std_mods_has_op(std_mods, name) {
        return None;
    }
    if name == "-." {
        let body = Expr::Unary {
            op: UnaryOpAst::Neg,
            expr: Box::new(Expr::Ident("$a".to_owned(), span)),
            span,
        };
        return Some((
            Expr::Lambda {
                params: vec!["$a".to_owned()],
                body: Box::new(body),
                span,
            },
            1,
        ));
    }
    let bin_op = match name {
        "+" => BinOpAst::Add,
        "-" => BinOpAst::Sub,
        "*" => BinOpAst::Mul,
        "\\div" => BinOpAst::IntDiv,
        "%" => BinOpAst::Mod,
        "^" => BinOpAst::Pow,
        ".." => BinOpAst::Range,
        "<" => BinOpAst::Lt,
        ">" => BinOpAst::Gt,
        "<=" => BinOpAst::Le,
        ">=" => BinOpAst::Ge,
        "\\o" => BinOpAst::Concat,
        ":>" => BinOpAst::MapTo,
        "@@" => BinOpAst::FuncCombine,
        "/" => BinOpAst::UserInfix("/"),
        "\\oplus" => BinOpAst::UserInfix("\\oplus"),
        "\\ominus" => BinOpAst::UserInfix("\\ominus"),
        "\\sqsubseteq" => BinOpAst::UserInfix("\\sqsubseteq"),
        "&" => BinOpAst::UserInfix("&"),
        "|" => BinOpAst::UserInfix("|"),
        "^^" => BinOpAst::UserInfix("^^"),
        _ => return None,
    };
    let body = Expr::BinOp {
        op: bin_op,
        lhs: Box::new(Expr::Ident("$a".to_owned(), span)),
        rhs: Box::new(Expr::Ident("$b".to_owned(), span)),
        span,
    };
    Some((
        Expr::Lambda {
            params: vec!["$a".to_owned(), "$b".to_owned()],
            body: Box::new(body),
            span,
        },
        2,
    ))
}

type LetInstanceFrame = HashMap<String, (InstInfo, Vec<(LocalId, usize)>)>;

#[derive(Clone, Debug)]
enum StepBodyFact {
    Stmt(TheoremStmtAst),
    Suffices(TheoremStmtAst),
    SingleExpr(Expr),
    ExprList(Vec<Expr>),
    Empty,
}

impl StepBodyFact {
    fn as_subexpr_node(&self) -> SubexprNode<'_> {
        match self {
            Self::Stmt(s) => SubexprNode::Stmt(s),
            Self::Suffices(s) => SubexprNode::Suffices(s),
            Self::SingleExpr(e) => SubexprNode::SingleExpr(e),
            Self::ExprList(es) => SubexprNode::ExprList(es),
            Self::Empty => SubexprNode::Empty,
        }
    }
}

#[derive(Clone, Debug)]
struct StepFactInfo {
    body: StepBodyFact,
    allow_internal_new: bool,
}

#[derive(Clone, Copy)]
enum SubexprNode<'a> {
    Stmt(&'a TheoremStmtAst),
    Suffices(&'a TheoremStmtAst),
    SingleExpr(&'a Expr),
    ExprList(&'a [Expr]),
    Expr(&'a Expr),
    NewDecl,
    Empty,
}

fn collect_dedup_binder_sets(binders: &[BinderAst]) -> Vec<Expr> {
    let mut out = Vec::new();
    let mut last_span: Option<Span> = None;
    for b in binders {
        if let Some(s) = &b.set {
            let sp = s.span();
            if last_span != Some(sp) {
                out.push((**s).clone());
                last_span = Some(sp);
            }
        } else {
            last_span = None;
        }
    }
    out
}

fn collect_dedup_binder_set_refs(binders: &[BinderAst]) -> Vec<&Expr> {
    let mut out = Vec::new();
    let mut last_span: Option<Span> = None;
    for b in binders {
        if let Some(s) = &b.set {
            let sp = s.span();
            if last_span != Some(sp) {
                out.push(s.as_ref());
                last_span = Some(sp);
            }
        } else {
            last_span = None;
        }
    }
    out
}

fn unwrap_expr_parens_keep_labels(mut e: &Expr) -> &Expr {
    while let Expr::Paren(inner, _) = e {
        e = inner;
    }
    e
}

fn unwrap_expr_parens_and_labels(mut e: &Expr) -> &Expr {
    loop {
        match e {
            Expr::Paren(inner, _) | Expr::Labeled { expr: inner, .. } => e = inner,
            _ => return e,
        }
    }
}

fn expr_direct_operands(expr: &Expr) -> Vec<&Expr> {
    match unwrap_expr_parens_and_labels(expr) {
        Expr::Bool(..)
        | Expr::Int(..)
        | Expr::Real(..)
        | Expr::Str(..)
        | Expr::Ident(..)
        | Expr::At(..)
        | Expr::StepRef { .. }
        | Expr::Lambda { .. }
        | Expr::Qualified { .. }
        | Expr::TempForall { .. }
        | Expr::TempExists { .. } => Vec::new(),
        Expr::Unary { expr: e, .. }
        | Expr::UserPostfix { expr: e, .. }
        | Expr::Prime(e, _)
        | Expr::FieldAccess { record: e, .. } => vec![e.as_ref()],
        Expr::BinOp { lhs, rhs, .. }
        | Expr::ActionCompose(lhs, rhs, _)
        | Expr::WhilePlus(lhs, rhs, _)
        | Expr::FuncSet {
            domain: lhs,
            codomain: rhs,
            ..
        } => vec![lhs.as_ref(), rhs.as_ref()],
        Expr::BoxAction { action, vars, .. } | Expr::AngleAction { action, vars, .. } => {
            vec![action.as_ref(), vars.as_ref()]
        }
        Expr::WeakFairness { vars, action, .. } | Expr::StrongFairness { vars, action, .. } => {
            vec![vars.as_ref(), action.as_ref()]
        }
        Expr::If {
            cond,
            then_br,
            else_br,
            ..
        } => vec![cond.as_ref(), then_br.as_ref(), else_br.as_ref()],
        Expr::Case { arms, other, .. } => {
            let mut out = Vec::with_capacity(arms.len() * 2 + usize::from(other.is_some()));
            for (c, v) in arms {
                out.push(c);
                out.push(v);
            }
            if let Some(o) = other {
                out.push(o.as_ref());
            }
            out
        }
        Expr::Tuple(items, _)
        | Expr::SetEnum(items, _)
        | Expr::Cross(items, _)
        | Expr::Junction { items, .. } => items.iter().collect(),
        Expr::FuncApp { func, args, .. } => {
            let mut out = Vec::with_capacity(1 + args.len());
            out.push(func.as_ref());
            out.extend(args.iter());
            out
        }
        Expr::Call { args, .. } => args.iter().collect(),
        Expr::Forall { binders, .. }
        | Expr::Exists { binders, .. }
        | Expr::SetMap { binders, .. }
        | Expr::FuncCtor { binders, .. } => collect_dedup_binder_set_refs(binders),
        Expr::Choose { binder, .. } | Expr::SetFilter { binder, .. } => {
            binder.set.as_deref().into_iter().collect()
        }
        Expr::Let { body, .. } => vec![body.as_ref()],
        Expr::RecordCtor(fields, _) | Expr::RecordSet(fields, _) => {
            fields.iter().map(|(_, e)| e).collect()
        }
        Expr::Except { base, .. } => vec![base.as_ref()],
        Expr::Paren(..) | Expr::Labeled { .. } => unreachable!("unwrapped above"),
    }
}

#[derive(Clone)]
enum SubexprCursor {
    Expr(Expr),
    Stmt(TheoremStmtAst),
    Suffices(TheoremStmtAst),
    CaseArm(Expr, Expr),
    CaseOther(Expr),
    NewDecl,
}

fn flatten_binder_pat_names(pat: &BinderPatAst, out: &mut Vec<String>) {
    match pat {
        BinderPatAst::Single(name) => out.push(name.clone()),
        BinderPatAst::Tuple(items) => {
            for item in items {
                flatten_binder_pat_names(item, out);
            }
        }
    }
}

fn collect_expr_binder_param_names(expr: &Expr) -> Option<(Vec<String>, &Expr)> {
    match unwrap_expr_parens_and_labels(expr) {
        Expr::Forall { binders, body, .. }
        | Expr::Exists { binders, body, .. }
        | Expr::FuncCtor { binders, body, .. }
        | Expr::SetMap {
            expr: body,
            binders,
            ..
        } => {
            let mut names = Vec::new();
            for b in binders {
                flatten_binder_pat_names(&b.pattern, &mut names);
            }
            Some((names, body.as_ref()))
        }
        Expr::Choose { binder, body, .. } => {
            let mut names = Vec::new();
            flatten_binder_pat_names(&binder.pattern, &mut names);
            Some((names, body.as_ref()))
        }
        Expr::SetFilter { binder, pred, .. } => {
            let mut names = Vec::new();
            flatten_binder_pat_names(&binder.pattern, &mut names);
            Some((names, pred.as_ref()))
        }
        Expr::TempForall { vars, body, .. } | Expr::TempExists { vars, body, .. } => {
            Some((vars.clone(), body.as_ref()))
        }
        _ => None,
    }
}

fn subexpr_direct_operands(expr: &Expr) -> Vec<Expr> {
    match unwrap_expr_parens_and_labels(expr) {
        Expr::FieldAccess {
            record,
            field,
            span,
        } => {
            vec![record.as_ref().clone(), Expr::Str(field.clone(), *span)]
        }
        other => expr_direct_operands(other).into_iter().cloned().collect(),
    }
}

fn find_labeled_path<'e>(expr: &'e Expr, target_label: &str) -> Option<LabeledExprPath<'e>> {
    match expr {
        Expr::Paren(inner, _) => find_labeled_path(inner, target_label),
        Expr::Labeled {
            label,
            params,
            expr: inner,
            ..
        } => {
            if label == target_label {
                Some((Vec::new(), params.as_slice(), inner.as_ref()))
            } else {
                find_labeled_path(inner, target_label)
            }
        }
        Expr::Let { defs, body, .. } => {
            if let Some((mut lets, params, target)) = find_labeled_path(body, target_label) {
                lets.insert(0, defs.as_slice());
                return Some((lets, params, target));
            }
            for (idx, d) in defs.iter().enumerate() {
                let rhs = match d {
                    LetDefAst::Op(op) => &op.body,
                    LetDefAst::FuncDef(fdef) => &fdef.body,
                    _ => continue,
                };
                if let Some((mut lets, params, target)) = find_labeled_path(rhs, target_label) {
                    lets.insert(0, &defs[..idx]);
                    return Some((lets, params, target));
                }
            }
            None
        }
        Expr::Forall { binders, body, .. }
        | Expr::Exists { binders, body, .. }
        | Expr::FuncCtor { binders, body, .. }
        | Expr::SetMap {
            expr: body,
            binders,
            ..
        } => {
            for b in collect_dedup_binder_set_refs(binders) {
                if let Some(found) = find_labeled_path(b, target_label) {
                    return Some(found);
                }
            }
            find_labeled_path(body, target_label)
        }
        Expr::Choose { binder, body, .. } => {
            if let Some(s) = binder.set.as_deref()
                && let Some(found) = find_labeled_path(s, target_label)
            {
                return Some(found);
            }
            find_labeled_path(body, target_label)
        }
        Expr::SetFilter { binder, pred, .. } => {
            if let Some(s) = binder.set.as_deref()
                && let Some(found) = find_labeled_path(s, target_label)
            {
                return Some(found);
            }
            find_labeled_path(pred, target_label)
        }
        Expr::TempForall { body, .. } | Expr::TempExists { body, .. } => {
            find_labeled_path(body, target_label)
        }
        Expr::Case { arms, other, .. } => {
            for (c, v) in arms {
                if let Some(found) = find_labeled_path(c, target_label) {
                    return Some(found);
                }
                if let Some(found) = find_labeled_path(v, target_label) {
                    return Some(found);
                }
            }
            if let Some(o) = other {
                return find_labeled_path(o, target_label);
            }
            None
        }
        other => {
            for child in expr_direct_operands(other) {
                if let Some(found) = find_labeled_path(child, target_label) {
                    return Some(found);
                }
            }
            None
        }
    }
}

#[allow(clippy::too_many_lines)]
fn resolve_subexpr_selectors<'a>(
    mut node: SubexprNode<'a>,
    selectors: &[(String, Span)],
    allow_internal_new: bool,
    mod_name: &str,
    fallback_span: Span,
) -> Result<SubexprNode<'a>, SemaError> {
    for (idx, (sel, sp)) in selectors.iter().enumerate() {
        let sel_span = if *sp == Span::default() {
            fallback_span
        } else {
            *sp
        };
        if sel == ":" {
            if idx > 0 {
                return Err(SemaError::new(
                    "!: should not follow an operand selector.",
                    Some(sel_span),
                    Some(mod_name.to_owned()),
                ));
            }
            if idx + 1 < selectors.len() {
                return Err(SemaError::new(
                    "!:' can be used only after a name and either at the end after an operator name or before an operator name.",
                    Some(sel_span),
                    Some(mod_name.to_owned()),
                ));
            }
            continue;
        }
        if let SubexprNode::Stmt(TheoremStmtAst::Expr(e)) = node {
            node = SubexprNode::Expr(e);
        }
        match node {
            SubexprNode::Stmt(TheoremStmtAst::AssumeProve { assumes, prove, .. }) => {
                if let Ok(idx) = sel.parse::<usize>()
                    && idx >= 1
                {
                    let mut seen_new = false;
                    if idx <= assumes.len() {
                        for (i, a) in assumes.iter().enumerate() {
                            if i + 1 == idx {
                                if !allow_internal_new && seen_new {
                                    return Err(SemaError::new(
                                        "Accessing ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope.",
                                        Some(sel_span),
                                        Some(mod_name.to_owned()),
                                    ));
                                }
                                node = match a {
                                    AssumableAst::New { .. } => SubexprNode::NewDecl,
                                    AssumableAst::Expr { expr, .. } => SubexprNode::Expr(expr),
                                    AssumableAst::Sequent(inner) => SubexprNode::Stmt(inner),
                                };
                                break;
                            }
                            if matches!(a, AssumableAst::New { .. }) {
                                seen_new = true;
                            }
                        }
                    } else if idx == assumes.len() + 1 {
                        let any_new = assumes
                            .iter()
                            .any(|a| matches!(a, AssumableAst::New { .. }));
                        if !allow_internal_new && any_new {
                            return Err(SemaError::new(
                                "Accessing ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope.",
                                Some(sel_span),
                                Some(mod_name.to_owned()),
                            ));
                        }
                        node = SubexprNode::Stmt(prove);
                    } else {
                        return Err(SemaError::new(
                            format!("Nonexistent operand specified by 'argument selector {sel}'"),
                            Some(sel_span),
                            Some(mod_name.to_owned()),
                        ));
                    }
                } else {
                    let mut seen_new = false;
                    let mut matched = None;
                    for a in assumes {
                        match a {
                            AssumableAst::Expr {
                                label: Some(lbl),
                                expr,
                                ..
                            } if lbl == sel => {
                                if !allow_internal_new && seen_new {
                                    return Err(SemaError::new(
                                        format!(
                                            "Accessing subexpression labeled '{sel}' of ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope."
                                        ),
                                        Some(sel_span),
                                        Some(mod_name.to_owned()),
                                    ));
                                }
                                matched = Some(SubexprNode::Expr(expr));
                                break;
                            }
                            AssumableAst::New { .. } => {
                                seen_new = true;
                            }
                            _ => {}
                        }
                    }
                    if matched.is_none()
                        && let TheoremStmtAst::Expr(pe) = prove.as_ref()
                        && let Expr::Labeled {
                            label, expr: inner, ..
                        } = unwrap_expr_parens_keep_labels(pe)
                        && label == sel
                    {
                        if !allow_internal_new && seen_new {
                            return Err(SemaError::new(
                                format!(
                                    "Accessing subexpression labeled '{sel}' of ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope."
                                ),
                                Some(sel_span),
                                Some(mod_name.to_owned()),
                            ));
                        }
                        matched = Some(SubexprNode::Expr(inner));
                    }
                    node = matched.ok_or_else(|| {
                        SemaError::new(
                            format!("Nonexistent operand specified by 'argument selector {sel}'"),
                            Some(sel_span),
                            Some(mod_name.to_owned()),
                        )
                    })?;
                }
            }
            SubexprNode::Stmt(TheoremStmtAst::Expr(_)) => unreachable!("normalized above"),
            SubexprNode::Suffices(s) => {
                if sel == "1" {
                    node = SubexprNode::Stmt(s);
                } else {
                    return Err(SemaError::new(
                        format!("Nonexistent operand specified by 'argument selector {sel}'"),
                        Some(sel_span),
                        Some(mod_name.to_owned()),
                    ));
                }
            }
            SubexprNode::SingleExpr(e) => {
                if sel == "1" {
                    node = SubexprNode::Expr(e);
                } else {
                    return Err(SemaError::new(
                        format!("Nonexistent operand specified by 'argument selector {sel}'"),
                        Some(sel_span),
                        Some(mod_name.to_owned()),
                    ));
                }
            }
            SubexprNode::ExprList(es) => {
                if let Ok(idx) = sel.parse::<usize>()
                    && idx >= 1
                    && idx <= es.len()
                {
                    node = SubexprNode::Expr(&es[idx - 1]);
                } else {
                    return Err(SemaError::new(
                        format!("Nonexistent operand specified by 'argument selector {sel}'"),
                        Some(sel_span),
                        Some(mod_name.to_owned()),
                    ));
                }
            }
            SubexprNode::NewDecl => {
                return Err(SemaError::new(
                    "Selected a subexpression of a NEW clause of an ASSUME.",
                    Some(sel_span),
                    Some(mod_name.to_owned()),
                ));
            }
            SubexprNode::Expr(expr) => {
                let unwrapped = unwrap_expr_parens_keep_labels(expr);
                if sel == "<<" || sel == ">>" {
                    let operands = expr_direct_operands(unwrapped);
                    if operands.is_empty() {
                        return Err(SemaError::new(
                            format!("Nonexistent operand specified by 'argument selector {sel}'"),
                            Some(sel_span),
                            Some(mod_name.to_owned()),
                        ));
                    }
                    let chosen = if sel == "<<" {
                        operands[0]
                    } else {
                        operands[operands.len() - 1]
                    };
                    node = SubexprNode::Expr(chosen);
                } else if let Ok(idx) = sel.parse::<usize>()
                    && idx >= 1
                {
                    let operands = expr_direct_operands(unwrapped);
                    if idx <= operands.len() {
                        node = SubexprNode::Expr(operands[idx - 1]);
                    } else {
                        return Err(SemaError::new(
                            format!("Nonexistent operand specified by 'argument selector {sel}'"),
                            Some(sel_span),
                            Some(mod_name.to_owned()),
                        ));
                    }
                } else if let Expr::Labeled {
                    label, expr: inner, ..
                } = unwrapped
                    && label == sel
                {
                    node = SubexprNode::Expr(inner);
                } else {
                    return Err(SemaError::new(
                        format!("Nonexistent operand specified by 'argument selector {sel}'"),
                        Some(sel_span),
                        Some(mod_name.to_owned()),
                    ));
                }
            }
            SubexprNode::Empty => {
                return Err(SemaError::new(
                    format!("Nonexistent operand specified by 'argument selector {sel}'"),
                    Some(sel_span),
                    Some(mod_name.to_owned()),
                ));
            }
        }
    }
    Ok(node)
}

struct ExprLowerer<'c, 'a> {
    compiler: &'c mut Compiler<'a>,
    scope: &'c ModuleScope,
    owner_op: Option<OpId>,
    current_theorem: Option<String>,
    in_proof: bool,
    active_steps: HashMap<(u32, String), StepFactInfo>,
    locals: Vec<HashMap<String, (LocalId, usize)>>,
    let_instances: Vec<LetInstanceFrame>,
    instance_param_locals: Vec<(String, LocalId, usize)>,
    local_func_def_arity: HashMap<LocalId, usize>,
    local_op_ast_exprs: HashMap<LocalId, (Vec<(String, usize)>, Expr)>,
    temporal_locals: HashSet<LocalId>,
    param_level_constraints: HashMap<LocalId, OpLevel>,
    allow_unbounded_binders: bool,
    suppress_mark_used: bool,
    at_stack: Vec<LocalId>,
    next_local: u16,
}

impl<'c, 'a> ExprLowerer<'c, 'a> {
    fn new(compiler: &'c mut Compiler<'a>, scope: &'c ModuleScope) -> Self {
        Self {
            compiler,
            scope,
            owner_op: None,
            current_theorem: None,
            in_proof: false,
            active_steps: HashMap::new(),
            locals: vec![HashMap::new()],
            let_instances: vec![HashMap::new()],
            instance_param_locals: Vec::new(),
            local_func_def_arity: HashMap::new(),
            local_op_ast_exprs: HashMap::new(),
            temporal_locals: HashSet::new(),
            param_level_constraints: HashMap::new(),
            allow_unbounded_binders: false,
            suppress_mark_used: false,
            at_stack: Vec::new(),
            next_local: 0,
        }
    }

    fn record_param_level_constraint(&mut self, local: LocalId, max_level: OpLevel) {
        self.param_level_constraints
            .entry(local)
            .and_modify(|existing| *existing = (*existing).min(max_level))
            .or_insert(max_level);
    }

    fn merge_param_level_constraints(&mut self, other: HashMap<LocalId, OpLevel>) {
        for (local, max_level) in other {
            self.record_param_level_constraint(local, max_level);
        }
    }

    fn new_level_dummy_hir(level: NewLevelAst, span: Span) -> HirExpr {
        match level {
            NewLevelAst::Constant => HirExpr::Bool(true),
            NewLevelAst::State => HirExpr::Enabled(Box::new(HirExpr::Bool(true)), span),
            NewLevelAst::Action => HirExpr::Prime(Box::new(HirExpr::Bool(true)), span),
            NewLevelAst::Temporal => HirExpr::Always(Box::new(HirExpr::Bool(true)), span),
        }
    }

    fn validate_assume_prove(&mut self, stmt: &TheoremStmtAst) -> Result<Vec<HirExpr>, SemaError> {
        match stmt {
            TheoremStmtAst::Expr(e) => Ok(vec![self.lower_expr(e)?]),
            TheoremStmtAst::AssumeProve {
                assumes,
                prove,
                span,
            } => {
                self.push_scope();
                let mut items = Vec::new();
                let mut new_defs = Vec::new();
                let res = (|| -> Result<Vec<HirExpr>, SemaError> {
                    for a in assumes {
                        match a {
                            AssumableAst::New {
                                name,
                                arity,
                                level,
                                set,
                                span: nspan,
                            } => {
                                if let Some(s) = set {
                                    items.push(self.lower_expr(s)?);
                                }
                                let dummy = Self::new_level_dummy_hir(*level, *nspan);
                                if *level != NewLevelAst::Constant {
                                    items.push(dummy.clone());
                                }
                                self.check_local_binding(name, *nspan)?;
                                let lid = self.alloc_local();
                                self.push_local(name.clone(), lid, *arity);
                                let params: Vec<OpParam> = (0..*arity)
                                    .map(|i| OpParam {
                                        local: self.alloc_local(),
                                        name: format!("{name}_p{i}"),
                                        arity: 0,
                                    })
                                    .collect();
                                new_defs.push(LocalOpDef {
                                    local: lid,
                                    name: name.clone(),
                                    params,
                                    body: dummy,
                                    span: *nspan,
                                });
                            }
                            AssumableAst::Expr { expr, .. } => {
                                items.push(self.lower_expr(expr)?);
                            }
                            AssumableAst::Sequent(inner) => {
                                items.extend(self.validate_assume_prove(inner)?);
                            }
                        }
                    }
                    items.extend(self.validate_assume_prove(prove)?);
                    Ok(wrap_with_let_defs(new_defs, items, *span))
                })();
                self.pop_scope();
                res
            }
        }
    }

    fn bind_assume_news(&mut self, assumes: &[AssumableAst]) -> Result<Vec<LocalOpDef>, SemaError> {
        let mut new_defs = Vec::new();
        for a in assumes {
            if let AssumableAst::New {
                name,
                arity,
                level,
                span: nspan,
                ..
            } = a
            {
                self.check_local_binding(name, *nspan)?;
                let lid = self.alloc_local();
                self.push_local(name.clone(), lid, *arity);
                let params: Vec<OpParam> = (0..*arity)
                    .map(|i| OpParam {
                        local: self.alloc_local(),
                        name: format!("{name}_p{i}"),
                        arity: 0,
                    })
                    .collect();
                new_defs.push(LocalOpDef {
                    local: lid,
                    name: name.clone(),
                    params,
                    body: Self::new_level_dummy_hir(*level, *nspan),
                    span: *nspan,
                });
            }
        }
        Ok(new_defs)
    }

    fn bind_proof_pattern(
        &mut self,
        pat: &BinderPatAst,
        span: Span,
        seen: &mut HashSet<String>,
        out_defs: &mut Vec<LocalOpDef>,
    ) -> Result<(), SemaError> {
        match pat {
            BinderPatAst::Single(name) => {
                if !seen.insert(name.clone()) {
                    return Err(SemaError::new(
                        format!("Duplicate binder variable '{name}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                self.check_local_binding(name, span)?;
                let lid = self.alloc_local();
                self.push_local(name.clone(), lid, 0);
                out_defs.push(LocalOpDef {
                    local: lid,
                    name: name.clone(),
                    params: Vec::new(),
                    body: HirExpr::Bool(true),
                    span,
                });
                Ok(())
            }
            BinderPatAst::Tuple(elems) => {
                for elem in elems {
                    self.bind_proof_pattern(elem, span, seen, out_defs)?;
                }
                Ok(())
            }
        }
    }

    fn bind_proof_binders(
        &mut self,
        binders: &[BinderAst],
        out_defs: &mut Vec<LocalOpDef>,
    ) -> Result<(), SemaError> {
        let mut seen = HashSet::new();
        for b in binders {
            self.bind_proof_pattern(&b.pattern, b.span, &mut seen, out_defs)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn try_lower_proof_fact_qualified(
        &mut self,
        expr: &Expr,
    ) -> Result<Option<HirExpr>, SemaError> {
        let Some(segments) = decompose_qualified_segments(expr) else {
            return Ok(None);
        };
        if segments.len() < 2 {
            return Ok(None);
        }
        let span = expr.span();
        let (root_name, root_args) = segments[0];
        let is_instance = self.lookup_let_instance(root_name).is_some()
            || self.scope.let_instances.contains_key(root_name)
            || self.scope.instances.contains_key(root_name);

        if !is_instance {
            if self.lookup_local(root_name).is_none()
                && let Some(stmt) = self.scope.theorem_stmts.get(root_name).cloned()
            {
                if !root_args.is_empty() {
                    return Err(SemaError::new(
                        format!("Theorem '{root_name}' does not take arguments"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                let mut selectors = Vec::with_capacity(segments.len() - 1);
                for &(s_name, s_args) in &segments[1..] {
                    if !s_args.is_empty() {
                        return Err(SemaError::new(
                            format!("Selector '{s_name}' must not have argument(s)"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    selectors.push((s_name.to_owned(), span));
                }
                let allow_internal = self.current_theorem.as_deref() == Some(root_name);
                resolve_subexpr_selectors(
                    SubexprNode::Stmt(&stmt),
                    &selectors,
                    allow_internal,
                    &self.scope.mod_name,
                    span,
                )?;
                return Ok(Some(HirExpr::Bool(true)));
            }
            if let Some((lid, arity)) = self.lookup_local(root_name) {
                if let Some((_, op_ast)) = self.local_op_ast_exprs.get(&lid).cloned() {
                    if root_args.len() != arity {
                        return Err(SemaError::new(
                            format!(
                                "Local operator '{root_name}' expects {arity} argument(s), got {}",
                                root_args.len()
                            ),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    let _ = self.lower_slice(root_args)?;
                    let mut selectors = Vec::with_capacity(segments.len() - 1);
                    for &(s_name, s_args) in &segments[1..] {
                        if !s_args.is_empty() {
                            return Err(SemaError::new(
                                format!("Selector '{s_name}' must not have argument(s)"),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        selectors.push((s_name.to_owned(), span));
                    }
                    resolve_subexpr_selectors(
                        SubexprNode::Expr(&op_ast),
                        &selectors,
                        false,
                        &self.scope.mod_name,
                        span,
                    )?;
                    return Ok(Some(HirExpr::Bool(true)));
                }
                return Ok(None);
            }
            if let Some(sym) = self.scope.symbols.get(root_name).cloned() {
                let (op_id, expected_arity) = match sym {
                    Sym::Op(op, a) | Sym::SubstOp(op, a, _) => (op, a),
                    Sym::InstOp {
                        op, declared_arity, ..
                    } => (op, declared_arity),
                    _ => return Ok(None),
                };
                if root_args.len() != expected_arity {
                    return Err(SemaError::new(
                        format!(
                            "Operator '{root_name}' expects {expected_arity} argument(s), got {}",
                            root_args.len()
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                let _ = self.lower_slice(root_args)?;
                let mut selectors = Vec::with_capacity(segments.len() - 1);
                for &(s_name, s_args) in &segments[1..] {
                    if !s_args.is_empty() {
                        return Err(SemaError::new(
                            format!("Selector '{s_name}' must not have argument(s)"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    selectors.push((s_name.to_owned(), span));
                }
                if let Some(op_ast) = self.compiler.op_ast_exprs.get(&op_id).cloned() {
                    resolve_subexpr_selectors(
                        SubexprNode::Expr(&op_ast),
                        &selectors,
                        false,
                        &self.scope.mod_name,
                        span,
                    )?;
                    return Ok(Some(HirExpr::Bool(true)));
                }
                if selectors.len() == 1 && selectors[0].0 == ":" {
                    return Ok(Some(HirExpr::Bool(true)));
                }
            }
            return Ok(None);
        }

        let (root_inst, mut all_args) = if let Some((let_inst, captured_lids)) =
            self.lookup_let_instance(root_name)
        {
            let mut args = Vec::with_capacity(captured_lids.len() + root_args.len());
            for (lid, _) in captured_lids {
                args.push(HirExpr::LocalVar { local: lid, span });
            }
            (let_inst, args)
        } else if let Some((snap_inst, captured_indices)) =
            self.scope.let_instances.get(root_name).cloned()
        {
            let mut args = Vec::with_capacity(captured_indices.len() + root_args.len());
            for idx in captured_indices {
                let Some(&(_, local, _)) = self.instance_param_locals.get(idx) else {
                    return Ok(None);
                };
                args.push(HirExpr::LocalVar { local, span });
            }
            (snap_inst, args)
        } else if let Some(mod_inst) = self.scope.instances.get(root_name).cloned() {
            let mut args = Vec::with_capacity(mod_inst.outer_implicit_params + root_args.len());
            if mod_inst.outer_implicit_params > 0 {
                if self.instance_param_locals.len() < mod_inst.outer_implicit_params {
                    return Ok(None);
                }
                for &(_, local, _) in &self.instance_param_locals[..mod_inst.outer_implicit_params]
                {
                    args.push(HirExpr::LocalVar { local, span });
                }
            }
            (mod_inst, args)
        } else {
            return Ok(None);
        };

        if root_args.len() != root_inst.inst_params_len {
            return Ok(None);
        }
        all_args.extend(self.lower_slice(root_args)?);

        let mut cur_inst = root_inst;
        for idx in 1..segments.len() {
            let (seg_name, seg_args) = segments[idx];
            let is_last = idx + 1 == segments.len();
            if !is_last && let Some(next_inst) = cur_inst.sub_instances.get(seg_name).cloned() {
                if seg_args.len() != next_inst.inst_params_len {
                    return Ok(None);
                }
                all_args.extend(self.lower_slice(seg_args)?);
                cur_inst = next_inst;
                continue;
            }
            let trailing = &segments[idx + 1..];
            if trailing.is_empty() {
                if cur_inst.ops.contains_key(seg_name) {
                    return Ok(None);
                }
                if cur_inst.theorems.contains_key(seg_name)
                    || cur_inst.unrunnable_theorems.contains(seg_name)
                {
                    if !seg_args.is_empty() {
                        return Err(SemaError::new(
                            format!("Theorem '{seg_name}' does not take arguments"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    return Ok(Some(if all_args.is_empty() {
                        HirExpr::Bool(true)
                    } else {
                        HirExpr::Tuple(all_args, span)
                    }));
                }
                return Ok(None);
            }
            let mut selectors = Vec::with_capacity(trailing.len());
            for &(s_name, s_args) in trailing {
                if !s_args.is_empty() {
                    return Err(SemaError::new(
                        format!("Selector '{s_name}' must not have argument(s)"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                selectors.push((s_name.to_owned(), span));
            }
            if let Some(stmt) = cur_inst.theorems.get(seg_name).cloned() {
                if !seg_args.is_empty() {
                    return Err(SemaError::new(
                        format!("Theorem '{seg_name}' does not take arguments"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                resolve_subexpr_selectors(
                    SubexprNode::Stmt(&stmt),
                    &selectors,
                    false,
                    &self.scope.mod_name,
                    span,
                )?;
                return Ok(Some(if all_args.is_empty() {
                    HirExpr::Bool(true)
                } else {
                    HirExpr::Tuple(all_args, span)
                }));
            }
            if let Some(&(op_id, total_arity)) = cur_inst.ops.get(seg_name) {
                let lowered_seg = self.lower_slice(seg_args)?;
                all_args.extend(lowered_seg);
                if all_args.len() != total_arity {
                    return Err(SemaError::new(
                        format!(
                            "Qualified operator '{root_name}!{seg_name}' expects {total_arity} argument(s), got {}",
                            all_args.len()
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                if let Some(op_ast) = self.compiler.op_ast_exprs.get(&op_id).cloned() {
                    resolve_subexpr_selectors(
                        SubexprNode::Expr(&op_ast),
                        &selectors,
                        false,
                        &self.scope.mod_name,
                        span,
                    )?;
                    return Ok(Some(if all_args.is_empty() {
                        HirExpr::Bool(true)
                    } else {
                        HirExpr::Tuple(all_args, span)
                    }));
                }
                if selectors.iter().all(|(s, _)| s == ":") {
                    return Ok(Some(if all_args.is_empty() {
                        HirExpr::Bool(true)
                    } else {
                        HirExpr::Tuple(all_args, span)
                    }));
                }
            }
            return Ok(None);
        }
        Ok(None)
    }

    #[allow(clippy::too_many_lines)]
    fn validate_hide_fact(&mut self, fact: &ProofFactAst) -> Result<HirExpr, SemaError> {
        let hide_err = |span: Span| {
            SemaError::new(
                "The only expression allowed as a fact in a HIDE is the name of a theorem, assumption, or step.",
                Some(span),
                Some(self.scope.mod_name.clone()),
            )
        };
        match fact {
            ProofFactAst::StepRef {
                kind,
                name,
                selectors,
                span,
            } => {
                if !selectors.is_empty() {
                    return Err(hide_err(*span));
                }
                if let (ProofStepKind::Level(lvl), Some(step_name)) = (kind, name)
                    && self.active_steps.contains_key(&(*lvl, step_name.clone()))
                {
                    return Ok(HirExpr::Bool(true));
                }
                Err(SemaError::new(
                    "Unknown proof step reference",
                    Some(*span),
                    Some(self.scope.mod_name.clone()),
                ))
            }
            ProofFactAst::Expr(e) => match e {
                Expr::Ident(name, span) => {
                    if self.lookup_local(name).is_none() && self.scope.fact_symbols.contains(name) {
                        if matches!(
                            self.scope.symbols.get(name),
                            Some(Sym::UnrunnableTheorem(_))
                        ) {
                            return Ok(HirExpr::Bool(true));
                        }
                        return self.lower_expr(e);
                    }
                    if self.lookup_local(name).is_none()
                        && !self.scope.symbols.contains_key(name)
                        && !self.scope.instances.contains_key(name)
                        && !self.scope.is_imported_std_op(name)
                    {
                        return Err(SemaError::new(
                            format!(
                                "Unknown identifier '{name}' in module {}",
                                self.scope.mod_name
                            ),
                            Some(*span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    Err(hide_err(*span))
                }
                Expr::Qualified { .. } => {
                    let span = e.span();
                    let Some(segments) = decompose_qualified_segments(e) else {
                        return Err(hide_err(span));
                    };
                    let (root_name, root_args) = segments[0];
                    let (root_inst, mut all_args) = if let Some((let_inst, captured_lids)) =
                        self.lookup_let_instance(root_name)
                    {
                        let mut args = Vec::with_capacity(captured_lids.len() + root_args.len());
                        for (lid, _) in captured_lids {
                            args.push(HirExpr::LocalVar { local: lid, span });
                        }
                        (let_inst, args)
                    } else if let Some((snap_inst, captured_indices)) =
                        self.scope.let_instances.get(root_name).cloned()
                    {
                        let mut args = Vec::with_capacity(captured_indices.len() + root_args.len());
                        for idx in captured_indices {
                            let Some(&(_, local, _)) = self.instance_param_locals.get(idx) else {
                                return Err(hide_err(span));
                            };
                            args.push(HirExpr::LocalVar { local, span });
                        }
                        (snap_inst, args)
                    } else if let Some(mod_inst) = self.scope.instances.get(root_name).cloned() {
                        let mut args =
                            Vec::with_capacity(mod_inst.outer_implicit_params + root_args.len());
                        if mod_inst.outer_implicit_params > 0 {
                            if self.instance_param_locals.len() < mod_inst.outer_implicit_params {
                                return Err(hide_err(span));
                            }
                            for &(_, local, _) in
                                &self.instance_param_locals[..mod_inst.outer_implicit_params]
                            {
                                args.push(HirExpr::LocalVar { local, span });
                            }
                        }
                        (mod_inst, args)
                    } else {
                        return Err(hide_err(span));
                    };
                    if root_args.len() != root_inst.inst_params_len {
                        return Err(SemaError::new(
                            format!(
                                "Instance '{root_name}' expects {} parameter(s), got {}",
                                root_inst.inst_params_len,
                                root_args.len()
                            ),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    all_args.extend(self.lower_slice(root_args)?);
                    let mut cur_inst = root_inst;
                    for &(seg_name, seg_args) in &segments[1..segments.len() - 1] {
                        let Some(next_inst) = cur_inst.sub_instances.get(seg_name).cloned() else {
                            return Err(hide_err(span));
                        };
                        if seg_args.len() != next_inst.inst_params_len {
                            return Err(SemaError::new(
                                format!(
                                    "Instance '{seg_name}' expects {} parameter(s), got {}",
                                    next_inst.inst_params_len,
                                    seg_args.len()
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        all_args.extend(self.lower_slice(seg_args)?);
                        cur_inst = next_inst;
                    }
                    let (last_name, last_args) = *segments.last().expect("segments non-empty");
                    if last_args.is_empty() && cur_inst.fact_symbols.contains(last_name) {
                        Ok(if all_args.is_empty() {
                            HirExpr::Bool(true)
                        } else {
                            HirExpr::Tuple(all_args, span)
                        })
                    } else {
                        Err(hide_err(span))
                    }
                }
                Expr::Let { .. } => self.lower_expr(e),
                _ => Err(hide_err(e.span())),
            },
        }
    }

    fn validate_proof_fact(&mut self, fact: &ProofFactAst) -> Result<HirExpr, SemaError> {
        match fact {
            ProofFactAst::StepRef {
                kind,
                name,
                selectors,
                span,
            } => {
                if let (ProofStepKind::Level(lvl), Some(step_name)) = (kind, name)
                    && let Some(info) = self.active_steps.get(&(*lvl, step_name.clone()))
                {
                    if !selectors.is_empty() {
                        resolve_subexpr_selectors(
                            info.body.as_subexpr_node(),
                            selectors,
                            info.allow_internal_new,
                            &self.scope.mod_name,
                            *span,
                        )?;
                    }
                    return Ok(HirExpr::Bool(true));
                }
                Err(SemaError::new(
                    "Unknown proof step reference",
                    Some(*span),
                    Some(self.scope.mod_name.clone()),
                ))
            }
            ProofFactAst::Expr(e) => {
                if let Expr::Ident(name, _) = e
                    && self.lookup_local(name).is_none()
                    && matches!(
                        self.scope.symbols.get(name),
                        Some(Sym::UnrunnableTheorem(_))
                    )
                {
                    return Ok(HirExpr::Bool(true));
                }
                if matches!(e, Expr::Qualified { .. })
                    && let Some(hir) = self.try_lower_proof_fact_qualified(e)?
                {
                    return Ok(hir);
                }
                self.lower_expr(e)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn validate_proof_def_ref(&mut self, def_ref: &ProofDefRefAst) -> Result<HirExpr, SemaError> {
        match def_ref {
            ProofDefRefAst::Symbol(sym_name, span) => {
                let builtin_always = matches!(
                    sym_name.as_str(),
                    "~" | "SUBSET"
                        | "UNION"
                        | "DOMAIN"
                        | "="
                        | "/="
                        | "=>"
                        | "<=>"
                        | "~>"
                        | "/\\"
                        | "\\/"
                        | "\\in"
                        | "\\notin"
                        | "\\subseteq"
                        | "\\cup"
                        | "\\cap"
                        | "\\"
                );
                if builtin_always
                    || self.lookup_local(sym_name).is_some()
                    || self.scope.symbols.contains_key(sym_name)
                    || self.scope.is_imported_std_op(sym_name)
                {
                    Ok(HirExpr::Bool(true))
                } else {
                    Err(SemaError::new(
                        format!(
                            "Unknown operator '{sym_name}' in module {}",
                            self.scope.mod_name
                        ),
                        Some(*span),
                        Some(self.scope.mod_name.clone()),
                    ))
                }
            }
            ProofDefRefAst::Expr(e) => match e {
                Expr::Ident(name, span) => {
                    if self.lookup_local(name).is_some() {
                        return Ok(HirExpr::Bool(true));
                    }
                    if let Some(sym) = self.scope.symbols.get(name) {
                        if matches!(
                            sym,
                            Sym::Var(_)
                                | Sym::InstVar { .. }
                                | Sym::Const(..)
                                | Sym::BoolLiteral(_)
                                | Sym::BooleanSet
                        ) {
                            return Err(SemaError::new(
                                "DEF clause entry should describe a defined operator",
                                Some(*span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        return Ok(HirExpr::Bool(true));
                    }
                    if self.scope.instances.contains_key(name)
                        || self.scope.is_imported_std_op(name)
                        || !self.scope.extern_indices.is_empty()
                    {
                        Ok(HirExpr::Bool(true))
                    } else {
                        Err(SemaError::new(
                            format!(
                                "Unknown identifier '{name}' in module {}",
                                self.scope.mod_name
                            ),
                            Some(*span),
                            Some(self.scope.mod_name.clone()),
                        ))
                    }
                }
                Expr::Qualified { .. } => {
                    let span = e.span();
                    let Some(segments) = decompose_qualified_segments(e) else {
                        return Err(SemaError::new(
                            "Invalid qualified operator reference in DEF",
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    };
                    for &(seg_name, seg_args) in &segments {
                        if !seg_args.is_empty() {
                            return Err(SemaError::new(
                                format!("Selector '{seg_name}' in DEF must not have argument(s)"),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                    let root_name = segments[0].0;
                    let mut inst = if let Some((let_inst, _)) = self.lookup_let_instance(root_name)
                    {
                        let_inst
                    } else if let Some((snap_inst, _)) = self.scope.let_instances.get(root_name) {
                        snap_inst.clone()
                    } else if let Some(mod_inst) = self.scope.instances.get(root_name) {
                        mod_inst.clone()
                    } else {
                        return Err(SemaError::new(
                            format!(
                                "Unknown module instance '{root_name}' in module {}",
                                self.scope.mod_name
                            ),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    };
                    for &(seg_name, _) in &segments[1..segments.len() - 1] {
                        let Some(next_inst) = inst.sub_instances.get(seg_name).cloned() else {
                            return Err(SemaError::new(
                                format!("Unknown nested instance '{seg_name}'"),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        };
                        inst = next_inst;
                    }
                    let target_name = segments.last().expect("segments non-empty").0;
                    if inst.ops.contains_key(target_name)
                        || inst.unrunnable_theorems.contains(target_name)
                        || inst.theorems.contains_key(target_name)
                        || inst.fact_symbols.contains(target_name)
                    {
                        Ok(HirExpr::Bool(true))
                    } else {
                        Err(SemaError::new(
                            format!("Operator '{target_name}' not found in instance '{root_name}'"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ))
                    }
                }
                _ => Err(SemaError::new(
                    "DEF clause entry should describe a defined operator",
                    Some(e.span()),
                    Some(self.scope.mod_name.clone()),
                )),
            },
        }
    }

    fn validate_use_hide_facts(
        &mut self,
        is_hide: bool,
        facts: &[ProofFactAst],
        defs: &[ProofDefRefAst],
    ) -> Result<Vec<HirExpr>, SemaError> {
        let mut items = Vec::with_capacity(facts.len() + defs.len());
        for f in facts {
            if is_hide {
                items.push(self.validate_hide_fact(f)?);
            } else {
                items.push(self.validate_proof_fact(f)?);
            }
        }
        for d in defs {
            items.push(self.validate_proof_def_ref(d)?);
        }
        Ok(items)
    }

    #[allow(clippy::too_many_lines)]
    fn validate_proof(
        &mut self,
        proof: &ProofAst,
        goal_exprs: &[HirExpr],
    ) -> Result<(Vec<HirExpr>, Vec<ProofLevelCheck>), SemaError> {
        match proof {
            ProofAst::Obvious(_) | ProofAst::Omitted(_) => Ok((Vec::new(), Vec::new())),
            ProofAst::By { facts, defs, .. } => Ok((
                self.validate_use_hide_facts(false, facts, defs)?,
                Vec::new(),
            )),
            ProofAst::Steps { steps, span } => {
                self.push_scope();
                let saved_steps = self.active_steps.clone();
                let res = (|| -> Result<(Vec<HirExpr>, Vec<ProofLevelCheck>), SemaError> {
                    let mut items = Vec::new();
                    let mut checks = Vec::new();
                    let mut scope_defs = Vec::new();

                    for step in steps {
                        let mut sub_goal_exprs: Option<Vec<HirExpr>> = None;
                        match &step.body {
                            ProofStepBodyAst::Qed => {
                                if step.subproof.is_some() {
                                    sub_goal_exprs = Some(goal_exprs.to_vec());
                                }
                            }
                            ProofStepBodyAst::Stmt(stmt) | ProofStepBodyAst::Suffices(stmt) => {
                                let st_exprs = self.validate_assume_prove(stmt)?;
                                items.extend(st_exprs.iter().cloned());
                                if step.subproof.is_some() {
                                    sub_goal_exprs = Some(st_exprs);
                                }
                            }
                            ProofStepBodyAst::Take(binders) => {
                                let mut set_exprs = Vec::new();
                                for b in binders {
                                    if let Some(s) = &b.set {
                                        let se = self.lower_expr(s)?;
                                        items.push(se.clone());
                                        set_exprs.push(se);
                                    }
                                }
                                if !set_exprs.is_empty() {
                                    checks.push(ProofLevelCheck {
                                        params: Vec::new(),
                                        goal_exprs: goal_exprs.to_vec(),
                                        step_exprs: set_exprs,
                                        kind: ProofCheckKind::Take,
                                        span: step.span,
                                    });
                                }
                                self.bind_proof_binders(binders, &mut scope_defs)?;
                            }
                            ProofStepBodyAst::Pick { binders, body } => {
                                let mut set_exprs = Vec::new();
                                for b in binders {
                                    if let Some(s) = &b.set {
                                        let se = self.lower_expr(s)?;
                                        items.push(se.clone());
                                        set_exprs.push(se);
                                    }
                                }
                                self.push_scope();
                                let body_res = (|| -> Result<HirExpr, SemaError> {
                                    let mut pick_defs = Vec::new();
                                    self.bind_proof_binders(binders, &mut pick_defs)?;
                                    let body_hir = self.lower_expr(body)?;
                                    Ok(if pick_defs.is_empty() {
                                        body_hir
                                    } else {
                                        HirExpr::Let {
                                            defs: pick_defs,
                                            body: Box::new(body_hir),
                                            inst_seqs: Vec::new(),
                                            span: body.span(),
                                        }
                                    })
                                })();
                                self.pop_scope();
                                let body_hir = body_res?;
                                items.push(body_hir.clone());
                                if !set_exprs.is_empty() {
                                    checks.push(ProofLevelCheck {
                                        params: Vec::new(),
                                        goal_exprs: vec![body_hir.clone()],
                                        step_exprs: set_exprs,
                                        kind: ProofCheckKind::PickBound,
                                        span: step.span,
                                    });
                                }
                                if step.subproof.is_some() {
                                    sub_goal_exprs = Some(vec![body_hir]);
                                }
                            }
                            ProofStepBodyAst::Case(e) => {
                                let ce = self.lower_expr(e)?;
                                items.push(ce.clone());
                                checks.push(ProofLevelCheck {
                                    params: Vec::new(),
                                    goal_exprs: goal_exprs.to_vec(),
                                    step_exprs: vec![ce.clone()],
                                    kind: ProofCheckKind::Case,
                                    span: e.span(),
                                });
                                if step.subproof.is_some() {
                                    let mut g = goal_exprs.to_vec();
                                    g.push(ce);
                                    sub_goal_exprs = Some(g);
                                }
                            }
                            ProofStepBodyAst::Have(e) => {
                                let he = self.lower_expr(e)?;
                                items.push(he.clone());
                                checks.push(ProofLevelCheck {
                                    params: Vec::new(),
                                    goal_exprs: goal_exprs.to_vec(),
                                    step_exprs: vec![he],
                                    kind: ProofCheckKind::Have,
                                    span: e.span(),
                                });
                            }
                            ProofStepBodyAst::Witness(exprs) => {
                                let mut w_exprs = Vec::with_capacity(exprs.len());
                                for e in exprs {
                                    let we = self.lower_expr(e)?;
                                    items.push(we.clone());
                                    w_exprs.push(we);
                                }
                                if !w_exprs.is_empty() {
                                    checks.push(ProofLevelCheck {
                                        params: Vec::new(),
                                        goal_exprs: goal_exprs.to_vec(),
                                        step_exprs: w_exprs,
                                        kind: ProofCheckKind::Witness,
                                        span: step.span,
                                    });
                                }
                            }
                            ProofStepBodyAst::Define(defs) => {
                                for def_item in defs {
                                    match def_item {
                                        ProofDefineItemAst::OpDef(op) => {
                                            self.check_local_binding(&op.name, op.span)?;
                                            check_unique_names(
                                                op.params.iter().map(|p| (p.name.as_str(), p.span)),
                                                "parameter",
                                                &self.scope.mod_name,
                                            )?;
                                            for p in &op.params {
                                                self.check_local_binding(&p.name, op.span)?;
                                            }
                                            self.push_scope();
                                            let def_body_res = (|| -> Result<(Vec<OpParam>, HirExpr), SemaError> {
                                                let mut params =
                                                    Vec::with_capacity(op.params.len());
                                                for p in &op.params {
                                                    let plid = self.alloc_local();
                                                    self.push_local(p.name.clone(), plid, p.arity);
                                                    params.push(OpParam {
                                                        local: plid,
                                                        name: p.name.clone(),
                                                        arity: p.arity,
                                                    });
                                                }
                                                let body = self.lower_expr(&op.body)?;
                                                Ok((params, body))
                                            })();
                                            self.pop_scope();
                                            let (params, def_body) = def_body_res?;
                                            if self.compiler.collect_proof_defines {
                                                self.compiler
                                                    .proof_define_exprs
                                                    .push(def_body.clone());
                                            }
                                            let lid = self.alloc_local();
                                            if self.hir_has_temporal(&def_body) {
                                                self.temporal_locals.insert(lid);
                                            }
                                            self.push_local(op.name.clone(), lid, op.params.len());
                                            self.local_op_ast_exprs.insert(
                                                lid,
                                                (
                                                    op.params
                                                        .iter()
                                                        .map(|p| (p.name.clone(), p.arity))
                                                        .collect(),
                                                    op.body.clone(),
                                                ),
                                            );
                                            scope_defs.push(LocalOpDef {
                                                local: lid,
                                                name: op.name.clone(),
                                                params,
                                                body: def_body,
                                                span: op.span,
                                            });
                                        }
                                        ProofDefineItemAst::FuncDef(fdef) => {
                                            self.check_local_binding(&fdef.name, fdef.span)?;
                                            let def_body = self.lower_func_def_body(
                                                &fdef.name,
                                                &fdef.binders,
                                                &fdef.body,
                                                fdef.span,
                                                true,
                                            )?;
                                            if self.compiler.collect_proof_defines {
                                                self.compiler
                                                    .proof_define_exprs
                                                    .push(def_body.clone());
                                            }
                                            let lid = self.alloc_local();
                                            if self.hir_has_temporal(&def_body) {
                                                self.temporal_locals.insert(lid);
                                            }
                                            self.push_local(fdef.name.clone(), lid, 0);
                                            self.local_func_def_arity
                                                .insert(lid, fdef.binders.len());
                                            scope_defs.push(LocalOpDef {
                                                local: lid,
                                                name: fdef.name.clone(),
                                                params: Vec::new(),
                                                body: def_body,
                                                span: fdef.span,
                                            });
                                        }
                                    }
                                }
                            }
                            ProofStepBodyAst::Use(uh) | ProofStepBodyAst::Hide(uh) => {
                                let is_hide = matches!(step.body, ProofStepBodyAst::Hide(_));
                                items.extend(
                                    self.validate_use_hide_facts(is_hide, &uh.facts, &uh.defs)?,
                                );
                            }
                        }

                        let inserted_key = if !matches!(
                            step.body,
                            ProofStepBodyAst::Define(_)
                                | ProofStepBodyAst::Use(_)
                                | ProofStepBodyAst::Hide(_)
                        ) && let ProofStepKind::Level(lvl) = step.kind
                            && let Some(name) = &step.name
                        {
                            let step_body = match &step.body {
                                ProofStepBodyAst::Stmt(s) => StepBodyFact::Stmt(s.clone()),
                                ProofStepBodyAst::Suffices(s) => StepBodyFact::Suffices(s.clone()),
                                ProofStepBodyAst::Case(e) | ProofStepBodyAst::Have(e) => {
                                    StepBodyFact::SingleExpr(e.clone())
                                }
                                ProofStepBodyAst::Take(bs)
                                | ProofStepBodyAst::Pick { binders: bs, .. } => {
                                    StepBodyFact::ExprList(collect_dedup_binder_sets(bs))
                                }
                                ProofStepBodyAst::Witness(es) => StepBodyFact::ExprList(es.clone()),
                                ProofStepBodyAst::Qed => StepBodyFact::Empty,
                                ProofStepBodyAst::Define(_)
                                | ProofStepBodyAst::Use(_)
                                | ProofStepBodyAst::Hide(_) => unreachable!("filtered above"),
                            };
                            let key = (lvl, name.clone());
                            self.active_steps.insert(
                                key.clone(),
                                StepFactInfo {
                                    body: step_body,
                                    allow_internal_new: true,
                                },
                            );
                            Some(key)
                        } else {
                            None
                        };

                        if let Some(sub) = &step.subproof {
                            let sub_goal = sub_goal_exprs.as_deref().unwrap_or(goal_exprs);
                            if let ProofStepBodyAst::Stmt(TheoremStmtAst::AssumeProve {
                                assumes,
                                ..
                            }) = &step.body
                            {
                                self.push_scope();
                                let sub_res = (|| -> Result<
                                    (Vec<HirExpr>, Vec<ProofLevelCheck>),
                                    SemaError,
                                > {
                                    let new_defs = self.bind_assume_news(assumes)?;
                                    let (inner, inner_checks) =
                                        self.validate_proof(sub, sub_goal)?;
                                    let sp = sub.span();
                                    Ok((
                                        wrap_with_let_defs(new_defs.clone(), inner, sp),
                                        wrap_proof_checks_with_let_defs(
                                            &new_defs,
                                            inner_checks,
                                            sp,
                                        ),
                                    ))
                                })();
                                self.pop_scope();
                                let (sub_items, sub_checks) = sub_res?;
                                items.extend(sub_items);
                                checks.extend(sub_checks);
                            } else {
                                let (sub_items, sub_checks) = self.validate_proof(sub, sub_goal)?;
                                items.extend(sub_items);
                                checks.extend(sub_checks);
                            }
                        }

                        if let Some(key) = inserted_key
                            && let Some(info) = self.active_steps.get_mut(&key)
                        {
                            info.allow_internal_new = false;
                        }

                        match &step.body {
                            ProofStepBodyAst::Suffices(TheoremStmtAst::AssumeProve {
                                assumes,
                                ..
                            }) => {
                                let new_defs = self.bind_assume_news(assumes)?;
                                scope_defs.extend(new_defs);
                            }
                            ProofStepBodyAst::Pick { binders, .. } => {
                                self.bind_proof_binders(binders, &mut scope_defs)?;
                            }
                            _ => {}
                        }
                    }

                    Ok((
                        wrap_with_let_defs(scope_defs.clone(), items, *span),
                        wrap_proof_checks_with_let_defs(&scope_defs, checks, *span),
                    ))
                })();
                self.active_steps = saved_steps;
                self.pop_scope();
                res
            }
        }
    }

    fn alloc_local(&mut self) -> LocalId {
        let id = LocalId(self.next_local);
        self.next_local = self.next_local.checked_add(1).expect("local id overflow");
        id
    }

    fn push_scope(&mut self) {
        self.locals.push(HashMap::new());
        self.let_instances.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.locals.pop();
        self.let_instances.pop();
    }

    fn check_local_binding(&self, name: &str, span: Span) -> Result<(), SemaError> {
        if name.starts_with('$') || name.starts_with("__inst_") {
            return Ok(());
        }
        if self.scope.symbols.contains_key(name)
            || self.scope.instances.contains_key(name)
            || self.scope.is_imported_std_op(name)
            || self.locals.iter().any(|frame| frame.contains_key(name))
            || self
                .let_instances
                .iter()
                .any(|frame| frame.contains_key(name))
        {
            return Err(SemaError::new(
                format!("Multiply-defined symbol '{name}'"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        Ok(())
    }

    fn push_local(&mut self, name: String, id: LocalId, arity: usize) {
        if let Some(top) = self.locals.last_mut() {
            top.insert(name, (id, arity));
        }
    }

    fn lookup_local(&self, name: &str) -> Option<(LocalId, usize)> {
        for frame in self.locals.iter().rev() {
            if let Some(&entry) = frame.get(name) {
                return Some(entry);
            }
        }
        None
    }

    fn push_let_instance(&mut self, name: String, info: InstInfo, captured: Vec<(LocalId, usize)>) {
        if let Some(top) = self.let_instances.last_mut() {
            top.insert(name, (info, captured));
        }
    }

    fn lookup_let_instance(&self, name: &str) -> Option<(InstInfo, Vec<(LocalId, usize)>)> {
        for frame in self.let_instances.iter().rev() {
            if let Some(entry) = frame.get(name) {
                return Some(entry.clone());
            }
        }
        None
    }

    fn lower_local_call_expr(
        &self,
        name: &str,
        local: LocalId,
        expected: usize,
        args: Vec<HirExpr>,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        if expected != args.len() {
            return Err(SemaError::new(
                format!(
                    "Local operator '{name}' expects {expected} argument(s), got {}",
                    args.len()
                ),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        Ok(HirExpr::LocalCall { local, args, span })
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<HirExpr, SemaError> {
        match expr {
            Expr::Bool(b, _) => Ok(HirExpr::Bool(*b)),
            Expr::Int(n, _) => Ok(HirExpr::Int(*n)),
            Expr::Real(s, sp) => Ok(HirExpr::Real(self.compiler.intern.intern_str(s), *sp)),
            Expr::Str(s, _) => Ok(HirExpr::Str(self.compiler.intern.intern_str(s))),
            Expr::At(sp) => {
                if let Some(local) = self.at_stack.last().copied() {
                    Ok(HirExpr::LocalVar { local, span: *sp })
                } else if self.in_proof {
                    Ok(HirExpr::Bool(true))
                } else {
                    Err(SemaError::new(
                        "'@' is only valid inside the RHS of an EXCEPT update",
                        Some(*sp),
                        Some(self.scope.mod_name.clone()),
                    ))
                }
            }
            Expr::Paren(inner, _) | Expr::Labeled { expr: inner, .. } => self.lower_expr(inner),
            Expr::Ident(name, sp) => self.lower_ident(name, *sp),
            Expr::Call { callee, args, span } => self.lower_call(callee, args, *span),
            Expr::Qualified { .. } => self.lower_qualified_expr(expr, &[]),
            Expr::Tuple(items, sp) => Ok(HirExpr::Tuple(self.lower_slice(items)?, *sp)),
            Expr::SetEnum(items, sp) => Ok(HirExpr::SetEnum(self.lower_slice(items)?, *sp)),
            Expr::Cross(items, sp) => Ok(HirExpr::Cross(self.lower_slice(items)?, *sp)),
            Expr::Prime(e, sp) => Ok(HirExpr::Prime(Box::new(self.lower_expr(e)?), *sp)),
            Expr::Unary { op, expr: e, span } => self.lower_unary(*op, e, *span),
            Expr::UserPostfix { op, expr: e, span } => {
                let inner = self.lower_expr(e)?;
                if let Some((local, arity)) = self.lookup_local(op) {
                    return self.lower_local_call_expr(op, local, arity, vec![inner], *span);
                }
                if let Some(sym) = self.scope.symbols.get(*op).cloned() {
                    return self.lower_sym_call(&sym, op, vec![inner], *span);
                }
                Err(SemaError::new(
                    format!("Undefined postfix operator '{op}'"),
                    Some(*span),
                    Some(self.scope.mod_name.clone()),
                ))
            }
            Expr::BinOp { op, lhs, rhs, span } => self.lower_binop(*op, lhs, rhs, *span),
            Expr::Junction { is_or, items, span } => self.lower_junction(*is_or, items, *span),
            Expr::Except {
                base,
                updates,
                span,
            } => self.lower_except(base, updates, *span),
            Expr::Let { defs, body, span } => self.lower_let(defs, body, *span),
            Expr::StepRef {
                level,
                name,
                selectors,
                span,
            } => self.lower_step_ref(*level, name, selectors, *span),
            _ => self.lower_expr_composite(expr),
        }
    }

    fn lower_step_ref(
        &mut self,
        level: u32,
        name: &str,
        selectors: &[(String, Span)],
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        if !self.in_proof {
            return Err(SemaError::new(
                "Step number used outside proof",
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        let Some(info) = self.active_steps.get(&(level, name.to_owned())).cloned() else {
            return Err(SemaError::new(
                format!("Unknown proof step '<{level}>{name}'"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        let resolved = resolve_subexpr_selectors(
            info.body.as_subexpr_node(),
            selectors,
            info.allow_internal_new,
            &self.scope.mod_name,
            span,
        )?;
        let has_colon = selectors.iter().any(|(s, _)| s == ":");
        match resolved {
            SubexprNode::Expr(e) | SubexprNode::Stmt(TheoremStmtAst::Expr(e)) => {
                let expr_owned = e.clone();
                let lowered = self.lower_expr(&expr_owned).unwrap_or(HirExpr::Bool(true));
                Ok(lowered)
            }
            SubexprNode::Stmt(TheoremStmtAst::AssumeProve { .. }) => Err(SemaError::new(
                "ASSUME/PROVE used where an expression is required.",
                Some(span),
                Some(self.scope.mod_name.clone()),
            )),
            SubexprNode::NewDecl => Err(SemaError::new(
                "Selected a NEW declaration as an expression or operator.",
                Some(span),
                Some(self.scope.mod_name.clone()),
            )),
            SubexprNode::Suffices(stmt) => {
                if has_colon && !matches!(stmt, TheoremStmtAst::AssumeProve { .. }) {
                    Ok(HirExpr::Bool(true))
                } else {
                    Err(SemaError::new(
                        "Non-expression proof step selected instead of expression.",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ))
                }
            }
            SubexprNode::SingleExpr(_) | SubexprNode::ExprList(_) | SubexprNode::Empty => {
                if has_colon {
                    Ok(HirExpr::Bool(true))
                } else {
                    Err(SemaError::new(
                        "Non-expression proof step selected instead of expression.",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ))
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_expr_composite(&mut self, expr: &Expr) -> Result<HirExpr, SemaError> {
        match expr {
            Expr::SetFilter { binder, pred, span } => {
                self.push_scope();
                let b = self.lower_and_bind(binder, false)?;
                let p = self.lower_expr(pred)?;
                self.pop_scope();
                Ok(HirExpr::SetFilter {
                    binder: b,
                    pred: Box::new(p),
                    span: *span,
                })
            }
            Expr::SetMap {
                expr: map_expr,
                binders,
                span,
            } => {
                let (b, e) = self.lower_independent_binder_expr(binders, map_expr, false)?;
                Ok(HirExpr::SetMap {
                    expr: Box::new(e),
                    binders: b,
                    span: *span,
                })
            }
            Expr::FuncCtor {
                binders,
                body,
                span,
            } => {
                let (b, e) = self.lower_independent_binder_expr(binders, body, false)?;
                Ok(HirExpr::FuncCtor {
                    binders: b,
                    body: Box::new(e),
                    span: *span,
                })
            }
            Expr::FuncSet {
                domain,
                codomain,
                span,
            } => Ok(HirExpr::FuncSet {
                domain: Box::new(self.lower_expr(domain)?),
                codomain: Box::new(self.lower_expr(codomain)?),
                span: *span,
            }),
            Expr::RecordCtor(fields, sp) => Ok(HirExpr::RecordCtor(
                self.lower_record_fields(fields, *sp, "record constructor")?,
                *sp,
            )),
            Expr::RecordSet(fields, sp) => Ok(HirExpr::RecordSet(
                self.lower_record_fields(fields, *sp, "record set")?,
                *sp,
            )),
            Expr::FieldAccess {
                record,
                field,
                span,
            } => {
                let sid = self.compiler.intern.intern_str(field);
                Ok(HirExpr::FieldAccess {
                    record: Box::new(self.lower_expr(record)?),
                    field: sid,
                    span: *span,
                })
            }
            Expr::FuncApp { func, args, span } => {
                let hir_func = self.lower_expr(func)?;
                let hir_args = self.lower_slice(args)?;
                let declared_params = match &hir_func {
                    HirExpr::OpCall { op, .. } => self.compiler.func_def_arity.get(op).copied(),
                    HirExpr::LocalVar { local, .. } => {
                        self.local_func_def_arity.get(local).copied()
                    }
                    _ => None,
                };
                if let Some(expected_params) = declared_params
                    && hir_args.len() != 1
                    && hir_args.len() != expected_params
                {
                    return Err(SemaError::new(
                        format!(
                            "Function is defined with {expected_params} parameters, but is applied to {} arguments.",
                            hir_args.len()
                        ),
                        Some(*span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                Ok(HirExpr::FuncApp {
                    func: Box::new(hir_func),
                    args: hir_args,
                    span: *span,
                })
            }
            Expr::If {
                cond,
                then_br,
                else_br,
                span,
            } => Ok(HirExpr::If {
                cond: Box::new(self.lower_expr(cond)?),
                then_br: Box::new(self.lower_expr(then_br)?),
                else_br: Box::new(self.lower_expr(else_br)?),
                span: *span,
            }),
            Expr::Case { arms, other, span } => self.lower_case_expr(arms, other.as_deref(), *span),
            _ => self.lower_expr_binders_and_temporal(expr),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_expr_binders_and_temporal(&mut self, expr: &Expr) -> Result<HirExpr, SemaError> {
        match expr {
            Expr::Forall {
                binders,
                body,
                span,
            } => {
                let (b, e) = self.lower_independent_binder_expr(binders, body, true)?;
                Ok(HirExpr::Forall {
                    binders: b,
                    body: Box::new(e),
                    span: *span,
                })
            }
            Expr::Exists {
                binders,
                body,
                span,
            } => {
                let (b, e) = self.lower_independent_binder_expr(binders, body, true)?;
                Ok(HirExpr::Exists {
                    binders: b,
                    body: Box::new(e),
                    span: *span,
                })
            }
            Expr::Choose { binder, body, span } => {
                self.push_scope();
                let b = self.lower_and_bind(binder, true)?;
                let e = self.lower_expr(body)?;
                self.pop_scope();
                Ok(HirExpr::Choose {
                    binder: b,
                    body: Box::new(e),
                    span: *span,
                })
            }
            Expr::Lambda { params, body, span } => self.lower_lambda_expr(params, body, *span),
            Expr::BoxAction { action, vars, span } => Ok(HirExpr::Or(
                vec![
                    self.lower_expr(action)?,
                    HirExpr::Unchanged(Box::new(self.lower_expr(vars)?), *span),
                ],
                *span,
            )),
            Expr::AngleAction { action, vars, span } => Ok(HirExpr::And(
                vec![
                    self.lower_expr(action)?,
                    HirExpr::Not(
                        Box::new(HirExpr::Unchanged(Box::new(self.lower_expr(vars)?), *span)),
                        *span,
                    ),
                ],
                *span,
            )),
            Expr::WeakFairness { vars, action, span } => {
                let wf = HirExpr::WeakFairness {
                    vars: Box::new(self.lower_expr(vars)?),
                    action: Box::new(self.lower_expr(action)?),
                    span: *span,
                };
                if let Some((scope_id, num_vars)) = self.scope.enabled_scope {
                    Ok(HirExpr::EnabledScope {
                        scope_id,
                        body: Box::new(wf),
                        num_vars,
                        span: *span,
                    })
                } else {
                    Ok(wf)
                }
            }
            Expr::StrongFairness { vars, action, span } => {
                let sf = HirExpr::StrongFairness {
                    vars: Box::new(self.lower_expr(vars)?),
                    action: Box::new(self.lower_expr(action)?),
                    span: *span,
                };
                if let Some((scope_id, num_vars)) = self.scope.enabled_scope {
                    Ok(HirExpr::EnabledScope {
                        scope_id,
                        body: Box::new(sf),
                        num_vars,
                        span: *span,
                    })
                } else {
                    Ok(sf)
                }
            }
            Expr::ActionCompose(lhs, rhs, span) => Ok(HirExpr::ActionCompose(
                Box::new(self.lower_expr(lhs)?),
                Box::new(self.lower_expr(rhs)?),
                *span,
            )),
            Expr::WhilePlus(lhs, rhs, span) => Ok(HirExpr::WhilePlus(
                Box::new(self.lower_expr(lhs)?),
                Box::new(self.lower_expr(rhs)?),
                *span,
            )),
            Expr::TempForall { vars, body, span } | Expr::TempExists { vars, body, span } => {
                let is_exists = matches!(expr, Expr::TempExists { .. });
                self.push_scope();
                let mut bound_vars = Vec::with_capacity(vars.len());
                let res = (|| -> Result<HirExpr, SemaError> {
                    for v in vars {
                        self.check_local_binding(v, *span)?;
                        let lid = self.alloc_local();
                        self.push_local(v.clone(), lid, 0);
                        bound_vars.push(lid);
                    }
                    self.lower_expr(body)
                })();
                self.pop_scope();
                let hir_body = res?;
                if is_exists {
                    Ok(HirExpr::TempExists {
                        vars: bound_vars,
                        body: Box::new(hir_body),
                        span: *span,
                    })
                } else {
                    Ok(HirExpr::TempForall {
                        vars: bound_vars,
                        body: Box::new(hir_body),
                        span: *span,
                    })
                }
            }
            _ => unreachable!("handled in lower_expr"),
        }
    }

    fn lower_independent_binder_expr(
        &mut self,
        binders: &[BinderAst],
        body: &Expr,
        allow_lazy_unbounded: bool,
    ) -> Result<(Vec<Binder>, HirExpr), SemaError> {
        let mut lowered_sets = Vec::with_capacity(binders.len());
        for b in binders {
            let set_hir = match &b.set {
                Some(set_ast) => self.lower_expr(set_ast)?,
                None if allow_lazy_unbounded => HirExpr::Unbounded(b.span),
                None if self.allow_unbounded_binders => HirExpr::Bool(true),
                None => {
                    return Err(SemaError::new(
                        "Unbounded quantifier/comprehension is not supported",
                        Some(b.span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
            };
            lowered_sets.push(set_hir);
        }
        self.push_scope();
        let mut out = Vec::with_capacity(binders.len());
        let res = (|| -> Result<HirExpr, SemaError> {
            for (b, set_hir) in binders.iter().zip(lowered_sets) {
                let pattern = self.bind_binder_pattern(&b.pattern, b.span)?;
                out.push(Binder {
                    pattern,
                    set: Box::new(set_hir),
                    span: b.span,
                });
            }
            self.lower_expr(body)
        })();
        self.pop_scope();
        Ok((out, res?))
    }

    fn lower_record_fields(
        &mut self,
        fields: &[(String, Expr)],
        span: Span,
        ctx_label: &str,
    ) -> Result<Vec<(eistla_ir::StrId, HirExpr)>, SemaError> {
        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(fields.len());
        for (name, val) in fields {
            if !seen.insert(name.as_str()) {
                return Err(SemaError::new(
                    format!("Duplicate field '{name}' in {ctx_label}"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            let sid = self.compiler.intern.intern_str(name);
            out.push((sid, self.lower_expr(val)?));
        }
        Ok(out)
    }

    fn lower_case_expr(
        &mut self,
        arms: &[(Expr, Expr)],
        other: Option<&Expr>,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let mut hir_arms = Vec::with_capacity(arms.len());
        for (c, v) in arms {
            hir_arms.push((self.lower_expr(c)?, self.lower_expr(v)?));
        }
        let hir_other = other.map(|o| self.lower_expr(o)).transpose()?.map(Box::new);
        Ok(HirExpr::Case {
            arms: hir_arms,
            other: hir_other,
            span,
        })
    }

    fn lower_lambda_expr(
        &mut self,
        params: &[String],
        body: &Expr,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        check_unique_names(
            params.iter().map(|p| (p.as_str(), span)),
            "parameter",
            &self.scope.mod_name,
        )?;
        for p in params {
            self.check_local_binding(p, span)?;
        }
        self.push_scope();
        let mut param_ids = Vec::with_capacity(params.len());
        for p in params {
            let lid = self.alloc_local();
            self.push_local(p.clone(), lid, 0);
            param_ids.push(lid);
        }
        let e = self.lower_expr(body)?;
        self.pop_scope();
        Ok(HirExpr::Lambda {
            params: param_ids,
            body: Box::new(e),
            span,
        })
    }

    fn lower_ident(&mut self, name: &str, span: Span) -> Result<HirExpr, SemaError> {
        if let Some((local, _)) = self.lookup_local(name) {
            return Ok(HirExpr::LocalVar { local, span });
        }
        if let Some(sym) = self.scope.symbols.get(name).cloned() {
            return self.lower_sym_zero_ary(&sym, name, span);
        }
        if let Some(&extern_idx) = self.scope.extern_indices.first() {
            let op_id =
                self.compiler
                    .get_or_create_extern(extern_idx, name, self.scope.mod_id, span)?;
            return Ok(HirExpr::OpCall {
                op: op_id,
                args: Vec::new(),
                span,
            });
        }
        Err(SemaError::new(
            format!(
                "Unknown identifier '{name}' in module {}",
                self.scope.mod_name
            ),
            Some(span),
            Some(self.scope.mod_name.clone()),
        ))
    }

    fn mark_sym_used(&mut self, sym: &Sym) {
        if self.suppress_mark_used || self.compiler.checking_const_depth > 0 {
            return;
        }
        match sym {
            Sym::InstVar { inner, .. } => self.mark_sym_used(inner),
            Sym::SubstExpr(boxed) => {
                if let Some(idx) = boxed.with_check_idx
                    && let Some(check) = self.compiler.with_rhs_checks.get_mut(idx)
                {
                    check.used_in_instance = true;
                }
            }
            Sym::SubstOp(_, _, Some(idx)) => {
                if let Some(check) = self.compiler.with_rhs_checks.get_mut(*idx) {
                    check.used_in_instance = true;
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_sym_zero_ary(
        &mut self,
        sym: &Sym,
        name: &str,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        self.mark_sym_used(sym);
        match sym {
            Sym::Var(var) => Ok(HirExpr::StateVar { var: *var, span }),
            Sym::InstVar {
                scope_id,
                slot,
                inner,
            } => {
                let unprimed = self.lower_sym_zero_ary(inner, name, span)?;
                Ok(HirExpr::EnabledVar {
                    scope_id: *scope_id,
                    slot: *slot,
                    unprimed: Box::new(unprimed),
                    span,
                })
            }
            Sym::Const(cid, op, arity) => {
                if *arity == 0 {
                    Ok(HirExpr::Const {
                        cid: *cid,
                        op: *op,
                        span,
                    })
                } else {
                    Ok(HirExpr::OpRef { op: *op, span })
                }
            }
            Sym::Op(op, arity) | Sym::SubstOp(op, arity, _) => {
                if *arity == 0 {
                    Ok(HirExpr::OpCall {
                        op: *op,
                        args: Vec::new(),
                        span,
                    })
                } else {
                    Ok(HirExpr::OpRef { op: *op, span })
                }
            }
            Sym::InstOp {
                op,
                declared_arity,
                implicit_params,
            } => {
                if self.instance_param_locals.len() < *implicit_params {
                    return Err(SemaError::new(
                        format!("Missing instance parameter context for '{name}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                let mut call_args = Vec::with_capacity(*implicit_params + *declared_arity);
                for &(_, local, _) in &self.instance_param_locals[..*implicit_params] {
                    call_args.push(HirExpr::LocalVar { local, span });
                }
                if *declared_arity == 0 {
                    Ok(HirExpr::OpCall {
                        op: *op,
                        args: call_args,
                        span,
                    })
                } else {
                    let mut lambda_params = Vec::with_capacity(*declared_arity);
                    for _ in 0..*declared_arity {
                        let lid = self.alloc_local();
                        lambda_params.push(lid);
                        call_args.push(HirExpr::LocalVar { local: lid, span });
                    }
                    Ok(HirExpr::Lambda {
                        params: lambda_params,
                        body: Box::new(HirExpr::OpCall {
                            op: *op,
                            args: call_args,
                            span,
                        }),
                        span,
                    })
                }
            }
            Sym::SubstExpr(boxed) => {
                let SubstExprInfo {
                    rhs: rhs_ast,
                    snap: rhs_snap,
                    own_start,
                    visible,
                    max_level,
                    ..
                } = boxed.as_ref();
                let vis = (*visible).min(self.instance_param_locals.len());
                let vis_params = self.instance_param_locals[..vis].to_vec();
                let sub_scope = ModuleScope::from_snapshot(
                    &self.scope.mod_name,
                    self.scope.mod_id,
                    rhs_snap.clone(),
                );
                let mut sub_lowerer = ExprLowerer::new(self.compiler, &sub_scope);
                // Preserve only the lexically visible INSTANCE parameter prefix.
                sub_lowerer.next_local = self.next_local;
                sub_lowerer.allow_unbounded_binders = self.allow_unbounded_binders;
                sub_lowerer.suppress_mark_used = self.suppress_mark_used;
                push_instance_param_slice(&vis_params, *own_start, &mut sub_lowerer);
                let res = sub_lowerer.lower_expr(rhs_ast)?;
                self.next_local = sub_lowerer.next_local;
                let sub_constraints = sub_lowerer.param_level_constraints;
                self.merge_param_level_constraints(sub_constraints);
                if *max_level < OpLevel::Temporal {
                    for &(_, lid, _) in &vis_params {
                        if res.uses_local(lid) {
                            self.record_param_level_constraint(lid, *max_level);
                        }
                    }
                }
                Ok(res)
            }
            Sym::CapturedLocal(idx, arity) => {
                let Some(&(_, local, _)) = self.instance_param_locals.get(*idx) else {
                    return Err(SemaError::new(
                        format!("Missing captured LET local context for '{name}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                if *arity == 0 {
                    Ok(HirExpr::LocalVar { local, span })
                } else {
                    let mut lambda_params = Vec::with_capacity(*arity);
                    let mut call_args = Vec::with_capacity(*arity);
                    for _ in 0..*arity {
                        let lid = self.alloc_local();
                        lambda_params.push(lid);
                        call_args.push(HirExpr::LocalVar { local: lid, span });
                    }
                    Ok(HirExpr::Lambda {
                        params: lambda_params,
                        body: Box::new(HirExpr::LocalCall {
                            local,
                            args: call_args,
                            span,
                        }),
                        span,
                    })
                }
            }
            Sym::UnrunnableTheorem(msg) => Err(SemaError::new(
                msg.clone(),
                Some(span),
                Some(self.scope.mod_name.clone()),
            )),
            Sym::Builtin(op, arity) => {
                if *arity == 0 {
                    Ok(HirExpr::Builtin {
                        op: *op,
                        args: Vec::new(),
                        span,
                    })
                } else {
                    let mut lambda_params = Vec::with_capacity(*arity);
                    let mut call_args = Vec::with_capacity(*arity);
                    for _ in 0..*arity {
                        let lid = self.alloc_local();
                        lambda_params.push(lid);
                        call_args.push(HirExpr::LocalVar { local: lid, span });
                    }
                    Ok(HirExpr::Lambda {
                        params: lambda_params,
                        body: Box::new(HirExpr::Builtin {
                            op: *op,
                            args: call_args,
                            span,
                        }),
                        span,
                    })
                }
            }
            Sym::BuiltinSet(bs) => Ok(HirExpr::BuiltinSet(*bs)),
            Sym::BooleanSet => Ok(HirExpr::SetEnum(
                vec![HirExpr::Bool(false), HirExpr::Bool(true)],
                span,
            )),
            Sym::BoolLiteral(b) => Ok(HirExpr::Bool(*b)),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        if let Expr::Qualified { .. } = callee {
            let hir_args = self.lower_slice(args)?;
            return self.lower_qualified_expr(callee, &hir_args);
        }
        let Expr::Ident(name, _) = callee else {
            return Err(SemaError::new(
                "Callee must be an operator or qualified module operator",
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        let hir_args = self.lower_slice(args)?;
        if let Some((local, arity)) = self.lookup_local(name) {
            return self.lower_local_call_expr(name, local, arity, hir_args, span);
        }
        if let Some(sym) = self.scope.symbols.get(name.as_str()).cloned() {
            return self.lower_sym_call(&sym, name, hir_args, span);
        }
        Err(SemaError::new(
            format!(
                "Unknown operator '{name}' in module {}",
                self.scope.mod_name
            ),
            Some(span),
            Some(self.scope.mod_name.clone()),
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_sym_call(
        &mut self,
        sym: &Sym,
        name: &str,
        hir_args: Vec<HirExpr>,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        self.mark_sym_used(sym);
        match sym {
            Sym::Op(op, arity) | Sym::SubstOp(op, arity, _) | Sym::Const(_, op, arity) => {
                if *arity != hir_args.len() {
                    return Err(SemaError::new(
                        format!(
                            "Operator '{name}' expects {arity} argument(s), got {}",
                            hir_args.len()
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                Ok(HirExpr::OpCall {
                    op: *op,
                    args: hir_args,
                    span,
                })
            }
            Sym::InstOp {
                op,
                declared_arity,
                implicit_params,
            } => {
                if *declared_arity != hir_args.len() {
                    return Err(SemaError::new(
                        format!(
                            "Operator '{name}' expects {declared_arity} argument(s), got {}",
                            hir_args.len()
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                if self.instance_param_locals.len() < *implicit_params {
                    return Err(SemaError::new(
                        format!("Missing instance parameter context for '{name}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                let mut full_args = Vec::with_capacity(*implicit_params + hir_args.len());
                for &(_, local, _) in &self.instance_param_locals[..*implicit_params] {
                    full_args.push(HirExpr::LocalVar { local, span });
                }
                full_args.extend(hir_args);
                Ok(HirExpr::OpCall {
                    op: *op,
                    args: full_args,
                    span,
                })
            }
            Sym::SubstExpr(boxed) => {
                let SubstExprInfo {
                    rhs: rhs_ast,
                    snap: rhs_snap,
                    own_start,
                    visible,
                    max_level,
                    ..
                } = boxed.as_ref();
                self.lower_subst_expr_call(
                    rhs_ast, rhs_snap, *own_start, *visible, *max_level, name, hir_args, span,
                )
            }
            Sym::CapturedLocal(idx, arity) => {
                let Some(&(_, local, _)) = self.instance_param_locals.get(*idx) else {
                    return Err(SemaError::new(
                        format!("Missing captured LET local context for '{name}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                self.lower_local_call_expr(name, local, *arity, hir_args, span)
            }
            Sym::UnrunnableTheorem(msg) => Err(SemaError::new(
                msg.clone(),
                Some(span),
                Some(self.scope.mod_name.clone()),
            )),
            Sym::Builtin(op, arity) => {
                if *arity != hir_args.len() {
                    return Err(SemaError::new(
                        format!(
                            "Built-in operator '{name}' expects {arity} argument(s), got {}",
                            hir_args.len()
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                Ok(HirExpr::Builtin {
                    op: *op,
                    args: hir_args,
                    span,
                })
            }
            _ => Err(SemaError::new(
                format!("'{name}' cannot be called with arguments"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            )),
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_subst_expr_call(
        &mut self,
        rhs_ast: &Expr,
        rhs_snap: &ModuleScopeSnapshot,
        own_start: usize,
        visible: usize,
        max_level: OpLevel,
        name: &str,
        hir_args: Vec<HirExpr>,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let arg_is_temporal: Vec<bool> =
            hir_args.iter().map(|a| self.hir_has_temporal(a)).collect();
        let vis = visible.min(self.instance_param_locals.len());
        let vis_params = self.instance_param_locals[..vis].to_vec();
        let sub_scope =
            ModuleScope::from_snapshot(&self.scope.mod_name, self.scope.mod_id, rhs_snap.clone());
        let mut sub_lowerer = ExprLowerer::new(self.compiler, &sub_scope);
        sub_lowerer.next_local = self.next_local;
        sub_lowerer.allow_unbounded_binders = self.allow_unbounded_binders;
        sub_lowerer.suppress_mark_used = self.suppress_mark_used;
        push_instance_param_slice(&vis_params, own_start, &mut sub_lowerer);

        let res = match rhs_ast {
            Expr::Ident(target_name, _) => {
                if let Some((local, arity)) = sub_lowerer.lookup_local(target_name) {
                    sub_lowerer.lower_local_call_expr(target_name, local, arity, hir_args, span)?
                } else if let Some(target_sym) =
                    sub_lowerer.scope.symbols.get(target_name.as_str()).cloned()
                {
                    sub_lowerer.lower_sym_call(&target_sym, target_name, hir_args, span)?
                } else {
                    return Err(SemaError::new(
                        format!(
                            "Unknown operator '{target_name}' in module {}",
                            sub_lowerer.scope.mod_name
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
            }
            Expr::Qualified { .. } => {
                let lowered_qual = sub_lowerer.lower_qualified_expr(rhs_ast, &[])?;
                let got_arity = match &lowered_qual {
                    HirExpr::Lambda { params, .. } => Some(params.len()),
                    HirExpr::OpRef { op, .. } => {
                        Some(sub_lowerer.compiler.ops[usize::from(op.0)].params.len())
                    }
                    _ => None,
                };
                if let Some(a) = got_arity {
                    if a != hir_args.len() {
                        return Err(SemaError::new(
                            format!(
                                "Operator '{name}' expects {a} argument(s), got {}",
                                hir_args.len()
                            ),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    Self::apply_hir_callable(lowered_qual, hir_args, span)
                } else {
                    return Err(SemaError::new(
                        format!("'{name}' cannot be called with arguments"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
            }
            Expr::Lambda { params, body, .. } => {
                if params.len() != hir_args.len() {
                    return Err(SemaError::new(
                        format!(
                            "Operator '{name}' expects {} argument(s), got {}",
                            params.len(),
                            hir_args.len()
                        ),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                sub_lowerer.push_scope();
                let mut lam_defs = Vec::with_capacity(params.len());
                for ((pname, arg), is_temp) in params.iter().zip(hir_args).zip(arg_is_temporal) {
                    let lid = sub_lowerer.alloc_local();
                    sub_lowerer.push_local(pname.clone(), lid, 0);
                    if is_temp {
                        sub_lowerer.temporal_locals.insert(lid);
                    }
                    lam_defs.push(LocalOpDef {
                        local: lid,
                        name: pname.clone(),
                        params: Vec::new(),
                        body: arg,
                        span,
                    });
                }
                let lowered_body = sub_lowerer.lower_expr(body)?;
                sub_lowerer.pop_scope();
                HirExpr::Let {
                    defs: lam_defs,
                    body: Box::new(lowered_body),
                    inst_seqs: Vec::new(),
                    span,
                }
            }
            _ => {
                return Err(SemaError::new(
                    format!("'{name}' cannot be called with arguments"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
        };
        self.next_local = sub_lowerer.next_local;
        let sub_constraints = sub_lowerer.param_level_constraints;
        self.merge_param_level_constraints(sub_constraints);
        if max_level < OpLevel::Temporal {
            for &(_, lid, _) in &vis_params {
                if res.uses_local(lid) {
                    self.record_param_level_constraint(lid, max_level);
                }
            }
        }
        Ok(res)
    }

    fn wrap_callable_arg(
        &mut self,
        arg_hir: HirExpr,
        arity: usize,
        span: Span,
    ) -> (Vec<OpParam>, HirExpr) {
        let mut params = Vec::with_capacity(arity);
        let mut arg_vars = Vec::with_capacity(arity);
        for i in 0..arity {
            let plid = self.alloc_local();
            params.push(OpParam {
                local: plid,
                name: format!("$sub_p{i}"),
                arity: 0,
            });
            arg_vars.push(HirExpr::LocalVar { local: plid, span });
        }
        let body = Self::apply_hir_callable(arg_hir, arg_vars, span);
        (params, body)
    }

    fn apply_hir_callable(callee: HirExpr, args: Vec<HirExpr>, span: Span) -> HirExpr {
        match callee {
            HirExpr::OpRef { op, .. } => HirExpr::OpCall { op, args, span },
            HirExpr::LocalVar { local, .. } => HirExpr::LocalCall { local, args, span },
            HirExpr::Lambda { params, body, .. } if params.len() == args.len() => {
                let mut lam_defs = Vec::with_capacity(params.len());
                for (lid, arg) in params.into_iter().zip(args) {
                    lam_defs.push(LocalOpDef {
                        local: lid,
                        name: format!("$lam_p{}", lid.0),
                        params: Vec::new(),
                        body: arg,
                        span,
                    });
                }
                HirExpr::Let {
                    defs: lam_defs,
                    body,
                    inst_seqs: Vec::new(),
                    span,
                }
            }
            HirExpr::Let {
                defs,
                body,
                inst_seqs,
                ..
            } => HirExpr::Let {
                defs,
                body: Box::new(Self::apply_hir_callable(*body, args, span)),
                inst_seqs,
                span,
            },
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_subexpr_param_arg(
        &mut self,
        pname: &str,
        parity: usize,
        arg: Option<HirExpr>,
        is_inst_param: bool,
        span: Span,
        let_defs: &mut Vec<LocalOpDef>,
        deferred_params: &mut Vec<LocalId>,
    ) -> Result<(), SemaError> {
        let lid = self.alloc_local();
        if is_inst_param {
            self.instance_param_locals
                .push((pname.to_owned(), lid, parity));
        } else {
            self.push_local(pname.to_owned(), lid, parity);
        }
        if let Some(arg_hir) = arg {
            if parity == 0 {
                let_defs.push(LocalOpDef {
                    local: lid,
                    name: pname.to_owned(),
                    params: Vec::new(),
                    body: arg_hir,
                    span,
                });
            } else {
                let (params, body) = self.wrap_callable_arg(arg_hir, parity, span);
                let_defs.push(LocalOpDef {
                    local: lid,
                    name: pname.to_owned(),
                    params,
                    body,
                    span,
                });
            }
        } else if parity == 0 {
            deferred_params.push(lid);
        } else {
            return Err(SemaError::new(
                format!(
                    "Higher-order parameter '{pname}' cannot be abstracted with subexpression selector"
                ),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        Ok(())
    }

    fn bind_subexpr_param_list(
        &mut self,
        params: &[(String, usize)],
        args_opt: Option<Vec<HirExpr>>,
        ctx_label: &str,
        span: Span,
        let_defs: &mut Vec<LocalOpDef>,
        deferred_params: &mut Vec<LocalId>,
    ) -> Result<(), SemaError> {
        if let Some(args) = args_opt {
            if args.len() != params.len() {
                return Err(SemaError::new(
                    format!(
                        "{ctx_label} expects {} argument(s), got {}",
                        params.len(),
                        args.len()
                    ),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            for ((pname, parity), arg) in params.iter().zip(args) {
                self.bind_subexpr_param_arg(
                    pname,
                    *parity,
                    Some(arg),
                    false,
                    span,
                    let_defs,
                    deferred_params,
                )?;
            }
        } else {
            for (pname, parity) in params {
                self.bind_subexpr_param_arg(
                    pname,
                    *parity,
                    None,
                    false,
                    span,
                    let_defs,
                    deferred_params,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_subexpr_chain(
        &mut self,
        mut cursor: SubexprCursor,
        selectors: &[(&str, Option<Vec<HirExpr>>)],
        allow_internal_new: bool,
        span: Span,
        let_defs: &mut Vec<LocalOpDef>,
        inst_seqs: &mut Vec<u32>,
        deferred_params: &mut Vec<LocalId>,
    ) -> Result<HirExpr, SemaError> {
        for (sel_ref, args_opt) in selectors {
            let sel = *sel_ref;
            if sel == ":" {
                if args_opt.is_some() {
                    return Err(SemaError::new(
                        "Selector ':' must not have argument(s)",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                if let SubexprCursor::Stmt(TheoremStmtAst::Expr(e)) = cursor {
                    cursor = SubexprCursor::Expr(e);
                } else if let SubexprCursor::Suffices(s) = cursor {
                    cursor = SubexprCursor::Stmt(s);
                }
                continue;
            }
            if sel == "@" {
                if args_opt.is_some() {
                    return Err(SemaError::new(
                        "Selector '@' must not have argument(s)",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                if let SubexprCursor::Stmt(TheoremStmtAst::Expr(e)) = cursor {
                    cursor = SubexprCursor::Expr(e);
                }
                let SubexprCursor::Expr(e) = cursor else {
                    return Err(SemaError::new(
                        "Nonexistent operand specified by 'argument selector @'",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                let Some((binder_names, body)) = collect_expr_binder_param_names(&e) else {
                    return Err(SemaError::new(
                        "Selector '@' requires a binder expression",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                let params: Vec<(String, usize)> =
                    binder_names.into_iter().map(|n| (n, 0)).collect();
                let next_expr = body.clone();
                self.bind_subexpr_param_list(
                    &params,
                    None,
                    "Binder selector '@'",
                    span,
                    let_defs,
                    deferred_params,
                )?;
                cursor = SubexprCursor::Expr(next_expr);
                continue;
            }
            if sel == "()" {
                let Some(args) = args_opt.clone() else {
                    return Err(SemaError::new(
                        "Empty selector argument list",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                if let SubexprCursor::Stmt(TheoremStmtAst::Expr(e)) = cursor {
                    cursor = SubexprCursor::Expr(e);
                }
                let SubexprCursor::Expr(e) = cursor else {
                    return Err(SemaError::new(
                        "Selector '!(...)' requires a binder expression",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                let Some((binder_names, body)) = collect_expr_binder_param_names(&e) else {
                    return Err(SemaError::new(
                        "Selector '!(...)' requires a binder expression",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                };
                let params: Vec<(String, usize)> =
                    binder_names.into_iter().map(|n| (n, 0)).collect();
                let next_expr = body.clone();
                self.bind_subexpr_param_list(
                    &params,
                    Some(args),
                    "Binder selector",
                    span,
                    let_defs,
                    deferred_params,
                )?;
                cursor = SubexprCursor::Expr(next_expr);
                continue;
            }
            if let SubexprCursor::Stmt(TheoremStmtAst::Expr(e)) = cursor {
                cursor = SubexprCursor::Expr(e);
            }
            let is_positional = sel == "<<" || sel == ">>" || sel.parse::<usize>().is_ok();
            if is_positional {
                if args_opt.is_some() {
                    return Err(SemaError::new(
                        format!("Positional selector '{sel}' must not have argument(s)"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                cursor = match cursor {
                    SubexprCursor::Stmt(TheoremStmtAst::AssumeProve { assumes, prove, .. }) => {
                        let total = assumes.len() + 1;
                        let idx = if sel == "<<" {
                            1
                        } else if sel == ">>" {
                            total
                        } else {
                            sel.parse::<usize>().unwrap_or(0)
                        };
                        if idx == 0 || idx > total {
                            return Err(SemaError::new(
                                format!(
                                    "Nonexistent operand specified by 'argument selector {sel}'"
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        if idx <= assumes.len() {
                            let seen_new = assumes[..idx - 1]
                                .iter()
                                .any(|a| matches!(a, AssumableAst::New { .. }));
                            if !allow_internal_new && seen_new {
                                return Err(SemaError::new(
                                    "Accessing ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope.",
                                    Some(span),
                                    Some(self.scope.mod_name.clone()),
                                ));
                            }
                            match &assumes[idx - 1] {
                                AssumableAst::New { .. } => SubexprCursor::NewDecl,
                                AssumableAst::Expr { expr, .. } => {
                                    SubexprCursor::Expr(expr.clone())
                                }
                                AssumableAst::Sequent(inner) => {
                                    SubexprCursor::Stmt((**inner).clone())
                                }
                            }
                        } else {
                            let any_new = assumes
                                .iter()
                                .any(|a| matches!(a, AssumableAst::New { .. }));
                            if !allow_internal_new && any_new {
                                return Err(SemaError::new(
                                    "Accessing ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope.",
                                    Some(span),
                                    Some(self.scope.mod_name.clone()),
                                ));
                            }
                            SubexprCursor::Stmt((*prove).clone())
                        }
                    }
                    SubexprCursor::Stmt(TheoremStmtAst::Expr(_)) => unreachable!(),
                    SubexprCursor::Suffices(s) => {
                        if sel == "1" {
                            SubexprCursor::Stmt(s)
                        } else {
                            return Err(SemaError::new(
                                format!(
                                    "Nonexistent operand specified by 'argument selector {sel}'"
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                    SubexprCursor::CaseArm(c, v) => {
                        if sel == "1" || sel == "<<" {
                            SubexprCursor::Expr(c)
                        } else if sel == "2" || sel == ">>" {
                            SubexprCursor::Expr(v)
                        } else {
                            return Err(SemaError::new(
                                format!(
                                    "Nonexistent operand specified by 'argument selector {sel}'"
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                    SubexprCursor::CaseOther(v) => {
                        if sel == "2" || sel == ">>" {
                            SubexprCursor::Expr(v)
                        } else {
                            return Err(SemaError::new(
                                format!(
                                    "Nonexistent operand specified by 'argument selector {sel}'"
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                    SubexprCursor::NewDecl => {
                        return Err(SemaError::new(
                            "Selected a subexpression of a NEW clause of an ASSUME.",
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    SubexprCursor::Expr(e) => {
                        let unwrapped = unwrap_expr_parens_and_labels(&e).clone();
                        match &unwrapped {
                            Expr::Case { arms, other, .. } => {
                                let total = arms.len() + usize::from(other.is_some());
                                let idx = if sel == "<<" {
                                    1
                                } else if sel == ">>" {
                                    total
                                } else {
                                    sel.parse::<usize>().unwrap_or(0)
                                };
                                if idx >= 1 && idx <= arms.len() {
                                    SubexprCursor::CaseArm(
                                        arms[idx - 1].0.clone(),
                                        arms[idx - 1].1.clone(),
                                    )
                                } else if let Some(o) = other
                                    && idx == arms.len() + 1
                                {
                                    SubexprCursor::CaseOther((**o).clone())
                                } else {
                                    return Err(SemaError::new(
                                        format!(
                                            "Nonexistent operand specified by 'argument selector {sel}'"
                                        ),
                                        Some(span),
                                        Some(self.scope.mod_name.clone()),
                                    ));
                                }
                            }
                            Expr::Let { defs, body, .. } => {
                                if sel != "1" && sel != "<<" && sel != ">>" {
                                    return Err(SemaError::new(
                                        format!(
                                            "Nonexistent operand specified by 'argument selector {sel}'"
                                        ),
                                        Some(span),
                                        Some(self.scope.mod_name.clone()),
                                    ));
                                }
                                let _ = self
                                    .lower_let_defs_into(defs, let_defs, inst_seqs, true, span)?;
                                SubexprCursor::Expr((**body).clone())
                            }
                            _ => {
                                let operands = subexpr_direct_operands(&unwrapped);
                                let idx = if sel == "<<" {
                                    1
                                } else if sel == ">>" {
                                    operands.len()
                                } else {
                                    sel.parse::<usize>().unwrap_or(0)
                                };
                                if idx == 0 || idx > operands.len() {
                                    return Err(SemaError::new(
                                        format!(
                                            "Nonexistent operand specified by 'argument selector {sel}'"
                                        ),
                                        Some(span),
                                        Some(self.scope.mod_name.clone()),
                                    ));
                                }
                                SubexprCursor::Expr(operands[idx - 1].clone())
                            }
                        }
                    }
                };
                continue;
            }

            // Named selector (label or LET definition).
            cursor = match cursor {
                SubexprCursor::Stmt(TheoremStmtAst::AssumeProve { assumes, prove, .. }) => {
                    let mut seen_new = false;
                    let mut matched = None;
                    for a in &assumes {
                        match a {
                            AssumableAst::Expr {
                                label: Some(lbl),
                                expr,
                                ..
                            } if lbl == sel => {
                                if !allow_internal_new && seen_new {
                                    return Err(SemaError::new(
                                        format!(
                                            "Accessing subexpression labeled '{sel}' of ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope."
                                        ),
                                        Some(span),
                                        Some(self.scope.mod_name.clone()),
                                    ));
                                }
                                matched = Some(SubexprCursor::Expr(expr.clone()));
                                break;
                            }
                            AssumableAst::New { .. } => seen_new = true,
                            _ => {}
                        }
                    }
                    if let Some(matched_cursor) = matched {
                        if args_opt.is_some() {
                            return Err(SemaError::new(
                                format!("Label '{sel}' does not take arguments"),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        matched_cursor
                    } else if let TheoremStmtAst::Expr(pe) = prove.as_ref()
                        && let Expr::Labeled {
                            label,
                            params,
                            expr: inner,
                            ..
                        } = unwrap_expr_parens_keep_labels(pe)
                        && label == sel
                    {
                        if !allow_internal_new && seen_new {
                            return Err(SemaError::new(
                                format!(
                                    "Accessing subexpression labeled '{sel}' of ASSUME/PROVE clause within the scope of a declaration from outside that declaration's scope."
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        let p_list: Vec<(String, usize)> =
                            params.iter().map(|p| (p.clone(), 0)).collect();
                        let next_e = (**inner).clone();
                        self.bind_subexpr_param_list(
                            &p_list,
                            args_opt.clone(),
                            &format!("Label '{sel}'"),
                            span,
                            let_defs,
                            deferred_params,
                        )?;
                        SubexprCursor::Expr(next_e)
                    } else {
                        return Err(SemaError::new(
                            format!("Nonexistent operand specified by 'argument selector {sel}'"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                }
                SubexprCursor::Stmt(TheoremStmtAst::Expr(_)) => unreachable!(),
                SubexprCursor::CaseArm(..)
                | SubexprCursor::CaseOther(..)
                | SubexprCursor::Suffices(..) => {
                    return Err(SemaError::new(
                        format!("Nonexistent operand specified by 'argument selector {sel}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                SubexprCursor::NewDecl => {
                    return Err(SemaError::new(
                        "Selected a subexpression of a NEW clause of an ASSUME.",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                SubexprCursor::Expr(e) => {
                    let keep_top_lbl = unwrap_expr_parens_keep_labels(&e).clone();
                    if let Expr::Labeled {
                        label,
                        params,
                        expr: inner,
                        ..
                    } = &keep_top_lbl
                        && label == sel
                    {
                        let p_list: Vec<(String, usize)> =
                            params.iter().map(|p| (p.clone(), 0)).collect();
                        let next_e = (**inner).clone();
                        self.bind_subexpr_param_list(
                            &p_list,
                            args_opt.clone(),
                            &format!("Label '{sel}'"),
                            span,
                            let_defs,
                            deferred_params,
                        )?;
                        SubexprCursor::Expr(next_e)
                    } else {
                        let unwrapped = unwrap_expr_parens_and_labels(&e).clone();
                        if let Expr::Let { defs, body, .. } = &unwrapped {
                            if let Some((match_idx, matched_def)) =
                                defs.iter().enumerate().find(|(_, d)| match d {
                                    LetDefAst::Op(op) => op.name == sel,
                                    LetDefAst::FuncDef(fdef) => fdef.name == sel,
                                    _ => false,
                                })
                            {
                                let _ = self.lower_let_defs_into(
                                    &defs[..match_idx],
                                    let_defs,
                                    inst_seqs,
                                    false,
                                    span,
                                )?;
                                match matched_def {
                                    LetDefAst::Op(op) => {
                                        let p_list: Vec<(String, usize)> = op
                                            .params
                                            .iter()
                                            .map(|p| (p.name.clone(), p.arity))
                                            .collect();
                                        let next_e = op.body.clone();
                                        self.bind_subexpr_param_list(
                                            &p_list,
                                            args_opt.clone(),
                                            &format!("Local operator '{sel}'"),
                                            span,
                                            let_defs,
                                            deferred_params,
                                        )?;
                                        SubexprCursor::Expr(next_e)
                                    }
                                    LetDefAst::FuncDef(fdef) => {
                                        let mut bnames = Vec::new();
                                        for b in &fdef.binders {
                                            flatten_binder_pat_names(&b.pattern, &mut bnames);
                                        }
                                        let p_list: Vec<(String, usize)> =
                                            bnames.into_iter().map(|n| (n, 0)).collect();
                                        let next_e = fdef.body.clone();
                                        self.bind_subexpr_param_list(
                                            &p_list,
                                            args_opt.clone(),
                                            &format!("Local function '{sel}'"),
                                            span,
                                            let_defs,
                                            deferred_params,
                                        )?;
                                        SubexprCursor::Expr(next_e)
                                    }
                                    _ => unreachable!(),
                                }
                            } else {
                                let _ = self
                                    .lower_let_defs_into(defs, let_defs, inst_seqs, true, span)?;
                                let Some((nested_lets, lparams, linner)) =
                                    find_labeled_path(body, sel)
                                else {
                                    return Err(SemaError::new(
                                        format!(
                                            "Nonexistent operand specified by 'argument selector {sel}'"
                                        ),
                                        Some(span),
                                        Some(self.scope.mod_name.clone()),
                                    ));
                                };
                                for ldefs in nested_lets {
                                    let _ = self.lower_let_defs_into(
                                        ldefs, let_defs, inst_seqs, true, span,
                                    )?;
                                }
                                let p_list: Vec<(String, usize)> =
                                    lparams.iter().map(|p| (p.clone(), 0)).collect();
                                let next_e = linner.clone();
                                self.bind_subexpr_param_list(
                                    &p_list,
                                    args_opt.clone(),
                                    &format!("Label '{sel}'"),
                                    span,
                                    let_defs,
                                    deferred_params,
                                )?;
                                SubexprCursor::Expr(next_e)
                            }
                        } else if let Some((nested_lets, lparams, linner)) =
                            find_labeled_path(&unwrapped, sel)
                        {
                            for ldefs in nested_lets {
                                let _ = self
                                    .lower_let_defs_into(ldefs, let_defs, inst_seqs, true, span)?;
                            }
                            let p_list: Vec<(String, usize)> =
                                lparams.iter().map(|p| (p.clone(), 0)).collect();
                            let next_e = linner.clone();
                            self.bind_subexpr_param_list(
                                &p_list,
                                args_opt.clone(),
                                &format!("Label '{sel}'"),
                                span,
                                let_defs,
                                deferred_params,
                            )?;
                            SubexprCursor::Expr(next_e)
                        } else {
                            return Err(SemaError::new(
                                format!(
                                    "Nonexistent operand specified by 'argument selector {sel}'"
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                }
            };
        }

        let target_expr = match cursor {
            SubexprCursor::Expr(e) | SubexprCursor::Stmt(TheoremStmtAst::Expr(e)) => e,
            SubexprCursor::Stmt(TheoremStmtAst::AssumeProve { .. })
            | SubexprCursor::Suffices(..) => {
                return Err(SemaError::new(
                    "ASSUME/PROVE used where an expression is required.",
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            SubexprCursor::CaseArm(..) | SubexprCursor::CaseOther(..) | SubexprCursor::NewDecl => {
                return Err(SemaError::new(
                    "Selected subexpression is not an expression.",
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
        };

        let mut res = self.lower_expr(&target_expr)?;
        if !let_defs.is_empty() || !inst_seqs.is_empty() {
            res = HirExpr::Let {
                defs: std::mem::take(let_defs),
                body: Box::new(res),
                inst_seqs: std::mem::take(inst_seqs),
                span,
            };
        }
        if !deferred_params.is_empty() {
            res = HirExpr::Lambda {
                params: std::mem::take(deferred_params),
                body: Box::new(res),
                span,
            };
        }
        Ok(res)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_op_subexpr_in_scope(
        &mut self,
        extra_params: &[(String, usize)],
        extra_args: Vec<HirExpr>,
        op_params: &[(String, usize)],
        root_args: Option<Vec<HirExpr>>,
        cursor: SubexprCursor,
        selectors: &[(&str, Option<Vec<HirExpr>>)],
        target_scope: &ModuleScope,
        allow_internal_new: bool,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let mut sub_lowerer = ExprLowerer::new(self.compiler, target_scope);
        sub_lowerer.next_local = self.next_local;
        sub_lowerer.allow_unbounded_binders = self.allow_unbounded_binders;
        sub_lowerer.suppress_mark_used = self.suppress_mark_used;
        sub_lowerer.owner_op = self.owner_op;
        let mut let_defs = Vec::new();
        let mut inst_seqs = Vec::new();
        let mut deferred_params = Vec::new();

        for ((ename, earity), earg) in extra_params.iter().zip(extra_args) {
            sub_lowerer.bind_subexpr_param_arg(
                ename,
                *earity,
                Some(earg),
                true,
                span,
                &mut let_defs,
                &mut deferred_params,
            )?;
        }
        sub_lowerer.bind_subexpr_param_list(
            op_params,
            root_args,
            "Operator",
            span,
            &mut let_defs,
            &mut deferred_params,
        )?;
        let res = sub_lowerer.lower_subexpr_chain(
            cursor,
            selectors,
            allow_internal_new,
            span,
            &mut let_defs,
            &mut inst_seqs,
            &mut deferred_params,
        );
        self.next_local = sub_lowerer.next_local;
        let sub_constraints = sub_lowerer.param_level_constraints;
        self.merge_param_level_constraints(sub_constraints);
        res
    }

    #[allow(clippy::too_many_lines)]
    fn lower_qualified_expr(
        &mut self,
        expr: &Expr,
        trailing_args: &[HirExpr],
    ) -> Result<HirExpr, SemaError> {
        let span = expr.span();
        if let Some((level, name, raw_sels)) = decompose_step_ref_qualified_chain(expr) {
            if !self.in_proof {
                return Err(SemaError::new(
                    "Step number used outside proof",
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            let Some(info) = self.active_steps.get(&(level, name.to_owned())).cloned() else {
                return Err(SemaError::new(
                    format!("Unknown proof step '<{level}>{name}'"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            };
            let mut step_selectors: Vec<(&str, Option<Vec<HirExpr>>)> =
                Vec::with_capacity(raw_sels.len() + 1);
            for (sel, args_opt) in raw_sels {
                let hir_args = match args_opt {
                    Some(args) => Some(self.lower_slice(args)?),
                    None => None,
                };
                step_selectors.push((sel, hir_args));
            }
            if !trailing_args.is_empty() {
                if let Some((last_sel, opt)) = step_selectors.last_mut()
                    && *last_sel == "()"
                    && opt.is_none()
                {
                    *opt = Some(trailing_args.to_vec());
                } else {
                    step_selectors.push(("()", Some(trailing_args.to_vec())));
                }
            }
            let cursor = match info.body {
                StepBodyFact::Stmt(s) => Some(SubexprCursor::Stmt(s)),
                StepBodyFact::Suffices(s) => Some(SubexprCursor::Suffices(s)),
                StepBodyFact::SingleExpr(e) => Some(SubexprCursor::Expr(e)),
                StepBodyFact::ExprList(_) | StepBodyFact::Empty => None,
            };
            if let Some(c) = cursor {
                self.push_scope();
                let mut let_defs = Vec::new();
                let mut inst_seqs = Vec::new();
                let mut deferred_params = Vec::new();
                let res = self.lower_subexpr_chain(
                    c,
                    &step_selectors,
                    info.allow_internal_new,
                    span,
                    &mut let_defs,
                    &mut inst_seqs,
                    &mut deferred_params,
                );
                self.pop_scope();
                res?;
            }
            return Ok(HirExpr::Bool(true));
        }
        let Some(segments) = decompose_qualified_segments(expr) else {
            return Err(SemaError::new(
                "Invalid qualified module expression",
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        let (root_name, root_args_ast) = segments[0];

        let is_inst_root = self.lookup_let_instance(root_name).is_some()
            || self.scope.let_instances.contains_key(root_name)
            || self.scope.instances.contains_key(root_name);

        if is_inst_root {
            let (mut inst, mut all_inst_args) = if let Some((let_inst, captured_lids)) =
                self.lookup_let_instance(root_name)
            {
                let args = captured_lids
                    .into_iter()
                    .map(|(lid, _)| HirExpr::LocalVar { local: lid, span })
                    .collect();
                (let_inst, args)
            } else if let Some((snap_inst, captured_indices)) =
                self.scope.let_instances.get(root_name).cloned()
            {
                let mut args = Vec::with_capacity(captured_indices.len() + root_args_ast.len());
                for idx in captured_indices {
                    let Some(&(_, local, _)) = self.instance_param_locals.get(idx) else {
                        return Err(SemaError::new(
                            format!("Missing outer LET instance context for '{root_name}'"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    };
                    args.push(HirExpr::LocalVar { local, span });
                }
                (snap_inst, args)
            } else {
                let mod_inst = self
                    .scope
                    .instances
                    .get(root_name)
                    .cloned()
                    .expect("checked is_inst_root");
                let mut args =
                    Vec::with_capacity(mod_inst.outer_implicit_params + root_args_ast.len());
                if mod_inst.outer_implicit_params > 0 {
                    if self.instance_param_locals.len() < mod_inst.outer_implicit_params {
                        return Err(SemaError::new(
                            format!("Missing outer instance parameter context for '{root_name}'"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    for &(_, local, _) in
                        &self.instance_param_locals[..mod_inst.outer_implicit_params]
                    {
                        args.push(HirExpr::LocalVar { local, span });
                    }
                }
                (mod_inst, args)
            };

            let explicit_inst_args = self.lower_slice(root_args_ast)?;
            if explicit_inst_args.len() != inst.inst_params_len {
                return Err(SemaError::new(
                    format!(
                        "Instance '{root_name}' expects {} parameter(s), got {}",
                        inst.inst_params_len,
                        explicit_inst_args.len()
                    ),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            all_inst_args.extend(explicit_inst_args);

            for idx in 1..segments.len() {
                let (seg_name, seg_args_ast) = segments[idx];
                let is_last = idx + 1 == segments.len();
                if !is_last && let Some(next_inst) = inst.sub_instances.get(seg_name).cloned() {
                    let seg_args = self.lower_slice(seg_args_ast)?;
                    if seg_args.len() != next_inst.inst_params_len {
                        return Err(SemaError::new(
                            format!(
                                "Instance '{seg_name}' expects {} parameter(s), got {}",
                                next_inst.inst_params_len,
                                seg_args.len()
                            ),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    all_inst_args.extend(seg_args);
                    inst = next_inst;
                    continue;
                }

                // Reached target op or theorem inside `inst` at segment `idx`.
                if is_last && let Some(&(op_id, arity)) = inst.ops.get(seg_name) {
                    if !seg_args_ast.is_empty() {
                        // unreachable since last segment in Call goes to trailing_args
                    }
                    all_inst_args.extend_from_slice(trailing_args);
                    if trailing_args.is_empty() && arity > all_inst_args.len() {
                        if all_inst_args.is_empty() {
                            return Ok(HirExpr::OpRef { op: op_id, span });
                        }
                        let rem = arity - all_inst_args.len();
                        let mut lambda_params = Vec::with_capacity(rem);
                        for _ in 0..rem {
                            let lid = self.alloc_local();
                            lambda_params.push(lid);
                            all_inst_args.push(HirExpr::LocalVar { local: lid, span });
                        }
                        return Ok(HirExpr::Lambda {
                            params: lambda_params,
                            body: Box::new(HirExpr::OpCall {
                                op: op_id,
                                args: all_inst_args,
                                span,
                            }),
                            span,
                        });
                    }
                    if all_inst_args.len() != arity {
                        return Err(SemaError::new(
                            format!(
                                "Qualified operator '{root_name}!{seg_name}' expects {arity} argument(s), got {}",
                                all_inst_args.len()
                            ),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    return Ok(HirExpr::OpCall {
                        op: op_id,
                        args: all_inst_args,
                        span,
                    });
                }

                // Lower remaining selector arguments in caller scope before switching scopes.
                let seg_args_hir = if is_last {
                    (!trailing_args.is_empty()).then(|| trailing_args.to_vec())
                } else {
                    (!seg_args_ast.is_empty())
                        .then(|| self.lower_slice(seg_args_ast))
                        .transpose()?
                };
                let rem_selectors =
                    self.lower_selector_list(&segments[idx + 1..], trailing_args)?;

                if let Some(&(op_id, _)) = inst.ops.get(seg_name)
                    && let Some(op_info) = self.compiler.op_ast_defs.get(&op_id).cloned()
                {
                    let target_scope = ModuleScope::from_snapshot(
                        &op_info.mod_name,
                        op_info.mod_id,
                        op_info.scope.as_ref().clone(),
                    );
                    return self.lower_op_subexpr_in_scope(
                        &op_info.extra_params,
                        all_inst_args,
                        &op_info.params,
                        seg_args_hir,
                        SubexprCursor::Expr(op_info.body),
                        &rem_selectors,
                        &target_scope,
                        false,
                        span,
                    );
                }

                if let Some(stmt) = inst.theorems.get(seg_name).cloned() {
                    if seg_args_hir.is_some() {
                        return Err(SemaError::new(
                            format!("Theorem '{seg_name}' does not take arguments"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    let (target_scope, extra_params) = if let Some((snap, mid, mname, eparams)) =
                        inst.theorem_scopes.get(seg_name).cloned()
                    {
                        (
                            ModuleScope::from_snapshot(&mname, mid, snap.as_ref().clone()),
                            eparams,
                        )
                    } else {
                        (self.scope.clone(), Vec::new())
                    };
                    return self.lower_op_subexpr_in_scope(
                        &extra_params,
                        all_inst_args,
                        &[],
                        None,
                        SubexprCursor::Stmt(stmt),
                        &rem_selectors,
                        &target_scope,
                        false,
                        span,
                    );
                }

                return Err(SemaError::new(
                    format!("Operator '{seg_name}' not found in instance '{root_name}'"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            return Err(SemaError::new(
                format!("Invalid qualified expression on instance '{root_name}'"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }

        // Non-instance root: local operator, module op/theorem, or ASSUME/PROVE theorem.
        let root_args_hir = if root_args_ast.is_empty() {
            None
        } else {
            Some(self.lower_slice(root_args_ast)?)
        };
        let selectors = self.lower_selector_list(&segments[1..], trailing_args)?;

        if let Some((lid, _)) = self.lookup_local(root_name)
            && let Some((local_params, local_body)) = self.local_op_ast_exprs.get(&lid).cloned()
        {
            self.push_scope();
            let mut let_defs = Vec::new();
            let mut inst_seqs = Vec::new();
            let mut deferred_params = Vec::new();
            let res = (|| -> Result<HirExpr, SemaError> {
                self.bind_subexpr_param_list(
                    &local_params,
                    root_args_hir,
                    &format!("Local operator '{root_name}'"),
                    span,
                    &mut let_defs,
                    &mut deferred_params,
                )?;
                self.lower_subexpr_chain(
                    SubexprCursor::Expr(local_body),
                    &selectors,
                    false,
                    span,
                    &mut let_defs,
                    &mut inst_seqs,
                    &mut deferred_params,
                )
            })();
            self.pop_scope();
            return res;
        }

        if self.lookup_local(root_name).is_none()
            && let Some(sym) = self.scope.symbols.get(root_name).cloned()
        {
            match sym {
                Sym::Op(op_id, _) | Sym::SubstOp(op_id, _, _) | Sym::InstOp { op: op_id, .. } => {
                    if let Some(op_info) = self.compiler.op_ast_defs.get(&op_id).cloned() {
                        let implicit_count = match sym {
                            Sym::InstOp {
                                implicit_params, ..
                            } => implicit_params,
                            _ => 0,
                        };
                        if self.instance_param_locals.len() < implicit_count {
                            return Err(SemaError::new(
                                format!("Missing instance parameter context for '{root_name}'"),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        let extra_args: Vec<HirExpr> = self.instance_param_locals[..implicit_count]
                            .iter()
                            .map(|&(_, lid, _)| HirExpr::LocalVar { local: lid, span })
                            .collect();
                        let target_scope = ModuleScope::from_snapshot(
                            &op_info.mod_name,
                            op_info.mod_id,
                            op_info.scope.as_ref().clone(),
                        );
                        return self.lower_op_subexpr_in_scope(
                            &op_info.extra_params,
                            extra_args,
                            &op_info.params,
                            root_args_hir,
                            SubexprCursor::Expr(op_info.body),
                            &selectors,
                            &target_scope,
                            false,
                            span,
                        );
                    }
                }
                Sym::SubstExpr(boxed) => {
                    let target_scope = ModuleScope::from_snapshot(
                        &self.scope.mod_name,
                        self.scope.mod_id,
                        boxed.snap.clone(),
                    );
                    let extra_args: Vec<HirExpr> = self
                        .instance_param_locals
                        .iter()
                        .take(boxed.visible)
                        .map(|&(_, lid, _)| HirExpr::LocalVar { local: lid, span })
                        .collect();
                    let extra_params: Vec<(String, usize)> = self
                        .instance_param_locals
                        .iter()
                        .take(boxed.visible)
                        .map(|(n, _, a)| (n.clone(), *a))
                        .collect();
                    let (op_params, cursor) = match &boxed.rhs {
                        Expr::Lambda { params, body, .. } => (
                            params.iter().map(|p| (p.clone(), 0)).collect(),
                            SubexprCursor::Expr((**body).clone()),
                        ),
                        other => (Vec::new(), SubexprCursor::Expr(other.clone())),
                    };
                    return self.lower_op_subexpr_in_scope(
                        &extra_params,
                        extra_args,
                        &op_params,
                        root_args_hir,
                        cursor,
                        &selectors,
                        &target_scope,
                        false,
                        span,
                    );
                }
                _ => {}
            }
        }

        if self.lookup_local(root_name).is_none()
            && let Some(stmt) = self.scope.theorem_stmts.get(root_name).cloned()
        {
            if root_args_hir.is_some() {
                return Err(SemaError::new(
                    format!("Theorem '{root_name}' does not take arguments"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            let allow_internal = self.current_theorem.as_deref() == Some(root_name);
            if allow_internal {
                self.push_scope();
                let mut let_defs = Vec::new();
                let mut inst_seqs = Vec::new();
                let mut deferred_params = Vec::new();
                let res = self.lower_subexpr_chain(
                    SubexprCursor::Stmt(stmt),
                    &selectors,
                    true,
                    span,
                    &mut let_defs,
                    &mut inst_seqs,
                    &mut deferred_params,
                );
                self.pop_scope();
                return res;
            }
            let (target_scope, extra_params, extra_args) =
                if let Some((snap, mid, mname, eparams)) =
                    self.scope.theorem_scopes.get(root_name).cloned()
                {
                    let eargs: Vec<HirExpr> = self
                        .instance_param_locals
                        .iter()
                        .take(eparams.len())
                        .map(|&(_, lid, _)| HirExpr::LocalVar { local: lid, span })
                        .collect();
                    (
                        ModuleScope::from_snapshot(&mname, mid, snap.as_ref().clone()),
                        eparams,
                        eargs,
                    )
                } else {
                    (self.scope.clone(), Vec::new(), Vec::new())
                };
            return self.lower_op_subexpr_in_scope(
                &extra_params,
                extra_args,
                &[],
                None,
                SubexprCursor::Stmt(stmt),
                &selectors,
                &target_scope,
                false,
                span,
            );
        }

        Err(SemaError::new(
            format!(
                "Unknown module instance '{root_name}' in module {}",
                self.scope.mod_name
            ),
            Some(span),
            Some(self.scope.mod_name.clone()),
        ))
    }

    fn lower_selector_list<'s>(
        &mut self,
        segs: &[(&'s str, &[Expr])],
        trailing_args: &[HirExpr],
    ) -> Result<HirSelectorList<'s>, SemaError> {
        let mut out = Vec::with_capacity(segs.len());
        for (i, &(sname, sargs)) in segs.iter().enumerate() {
            let is_last = i + 1 == segs.len();
            let args = if is_last {
                (!trailing_args.is_empty()).then(|| trailing_args.to_vec())
            } else {
                (!sargs.is_empty())
                    .then(|| self.lower_slice(sargs))
                    .transpose()?
            };
            out.push((sname, args));
        }
        Ok(out)
    }

    fn lower_except(
        &mut self,
        base: &Expr,
        updates: &[eistla_syntax::ast::ExceptUpdateAst],
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let base_hir = self.lower_expr(base)?;
        let mut out_updates = Vec::with_capacity(updates.len());
        for u in updates {
            let mut path = Vec::with_capacity(u.path.len());
            for step in &u.path {
                match step {
                    ExceptStepAst::Field(f, _) => {
                        path.push(ExceptStep::Field(self.compiler.intern.intern_str(f)));
                    }
                    ExceptStepAst::Index(args, _) => {
                        path.push(ExceptStep::Index(self.lower_slice(args)?));
                    }
                }
            }
            let at_local = self.alloc_local();
            self.at_stack.push(at_local);
            let val_res = self.lower_expr(&u.value);
            self.at_stack.pop();
            out_updates.push(ExceptUpdate {
                path,
                at_local,
                value: val_res?,
                span: u.span,
            });
        }
        Ok(HirExpr::Except {
            base: Box::new(base_hir),
            updates: out_updates,
            span,
        })
    }

    fn lower_unary(&mut self, op: UnaryOpAst, e: &Expr, span: Span) -> Result<HirExpr, SemaError> {
        let unwrapped = unwrap_expr_parens(e);
        match (op, unwrapped) {
            (UnaryOpAst::Always, Expr::BoxAction { action, vars, .. }) => {
                return Ok(HirExpr::BoxAction {
                    action: Box::new(self.lower_expr(action)?),
                    vars: Box::new(self.lower_expr(vars)?),
                    span,
                });
            }
            (UnaryOpAst::Eventually, Expr::AngleAction { action, vars, .. }) => {
                return Ok(HirExpr::AngleAction {
                    action: Box::new(self.lower_expr(action)?),
                    vars: Box::new(self.lower_expr(vars)?),
                    span,
                });
            }
            _ => {}
        }

        let inner = Box::new(self.lower_expr(e)?);
        Ok(match op {
            UnaryOpAst::Not => HirExpr::Not(inner, span),
            UnaryOpAst::Neg => {
                if let Some((local, arity)) = self.lookup_local("-.") {
                    return self.lower_local_call_expr("-.", local, arity, vec![*inner], span);
                }
                if let Some(sym) = self.scope.symbols.get("-.").cloned() {
                    return self.lower_sym_call(&sym, "-.", vec![*inner], span);
                }
                if !self.scope.std_mods.contains("Integers")
                    && !self.scope.std_mods.contains("Reals")
                {
                    return Err(SemaError::new(
                        "Unary '-' requires EXTENDS Integers",
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                HirExpr::UnaryOp {
                    op: UnaryOp::Neg,
                    expr: inner,
                    span,
                }
            }
            UnaryOpAst::Subset => HirExpr::Subset(inner, span),
            UnaryOpAst::Union => HirExpr::BigUnion(inner, span),
            UnaryOpAst::Domain => HirExpr::Domain(inner, span),
            UnaryOpAst::Enabled => {
                let body = if let Some((scope_id, num_vars)) = self.scope.enabled_scope {
                    Box::new(HirExpr::EnabledScope {
                        scope_id,
                        body: inner,
                        num_vars,
                        span,
                    })
                } else {
                    inner
                };
                HirExpr::Enabled(body, span)
            }
            UnaryOpAst::Unchanged => HirExpr::Unchanged(inner, span),
            UnaryOpAst::Always => HirExpr::Always(inner, span),
            UnaryOpAst::Eventually => HirExpr::Eventually(inner, span),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn lower_binop(
        &mut self,
        op: BinOpAst,
        lhs: &Expr,
        rhs: &Expr,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let l = self.lower_expr(lhs)?;
        let r = self.lower_expr(rhs)?;
        let sym_name = op.sym_name();
        if let Some((local, arity)) = self.lookup_local(sym_name) {
            return self.lower_local_call_expr(sym_name, local, arity, vec![l, r], span);
        }
        if let Some(sym) = self.scope.symbols.get(sym_name).cloned() {
            return self.lower_sym_call(&sym, sym_name, vec![l, r], span);
        }
        Ok(match op {
            BinOpAst::Implies => HirExpr::Implies(Box::new(l), Box::new(r), span),
            BinOpAst::Iff => HirExpr::Iff(Box::new(l), Box::new(r), span),
            BinOpAst::LeadsTo => HirExpr::LeadsTo(Box::new(l), Box::new(r), span),
            BinOpAst::And => {
                let mut items = Vec::new();
                if self.hir_has_temporal(&l) == self.hir_has_temporal(&r) {
                    push_flat_and(&mut items, l);
                    push_flat_and(&mut items, r);
                } else {
                    items.push(l);
                    items.push(r);
                }
                HirExpr::And(items, span)
            }
            BinOpAst::Or => {
                let mut items = Vec::new();
                if self.hir_has_temporal(&l) == self.hir_has_temporal(&r) {
                    push_flat_or(&mut items, l);
                    push_flat_or(&mut items, r);
                } else {
                    items.push(l);
                    items.push(r);
                }
                HirExpr::Or(items, span)
            }
            other => {
                let bop = match other {
                    BinOpAst::Eq => BinOp::Eq,
                    BinOpAst::Neq => BinOp::Neq,
                    BinOpAst::Lt => BinOp::Lt,
                    BinOpAst::Le => BinOp::Le,
                    BinOpAst::Gt => BinOp::Gt,
                    BinOpAst::Ge => BinOp::Ge,
                    BinOpAst::In => BinOp::In,
                    BinOpAst::NotIn => BinOp::NotIn,
                    BinOpAst::Subseteq => BinOp::Subseteq,
                    BinOpAst::Union => BinOp::Union,
                    BinOpAst::Intersect => BinOp::Intersect,
                    BinOpAst::SetDiff => BinOp::SetDiff,
                    BinOpAst::Concat => BinOp::Concat,
                    BinOpAst::Range => BinOp::Range,
                    BinOpAst::Add => BinOp::Add,
                    BinOpAst::Sub => BinOp::Sub,
                    BinOpAst::Mul => BinOp::Mul,
                    BinOpAst::IntDiv => BinOp::IntDiv,
                    BinOpAst::Mod => BinOp::Mod,
                    BinOpAst::Pow => BinOp::Pow,
                    BinOpAst::MapTo => BinOp::MapTo,
                    BinOpAst::FuncCombine => BinOp::FuncCombine,
                    BinOpAst::UserInfix("\\oplus") if self.scope.std_mods.contains("Bags") => {
                        return Ok(HirExpr::Builtin {
                            op: BuiltinOp::BagAdd,
                            args: vec![l, r],
                            span,
                        });
                    }
                    BinOpAst::UserInfix("\\ominus") if self.scope.std_mods.contains("Bags") => {
                        return Ok(HirExpr::Builtin {
                            op: BuiltinOp::BagSub,
                            args: vec![l, r],
                            span,
                        });
                    }
                    BinOpAst::UserInfix("\\sqsubseteq") if self.scope.std_mods.contains("Bags") => {
                        return Ok(HirExpr::Builtin {
                            op: BuiltinOp::BagLeq,
                            args: vec![l, r],
                            span,
                        });
                    }
                    BinOpAst::UserInfix("/") if self.scope.std_mods.contains("Reals") => {
                        BinOp::RealDiv
                    }
                    BinOpAst::UserInfix("&") if self.scope.std_mods.contains("Bitwise") => {
                        return Ok(HirExpr::Builtin {
                            op: BuiltinOp::BitwiseAnd,
                            args: vec![l, r],
                            span,
                        });
                    }
                    BinOpAst::UserInfix("|") if self.scope.std_mods.contains("Bitwise") => {
                        return Ok(HirExpr::Builtin {
                            op: BuiltinOp::BitwiseOr,
                            args: vec![l, r],
                            span,
                        });
                    }
                    BinOpAst::UserInfix("^^") if self.scope.std_mods.contains("Bitwise") => {
                        return Ok(HirExpr::Builtin {
                            op: BuiltinOp::BitwiseXor,
                            args: vec![l, r],
                            span,
                        });
                    }
                    BinOpAst::UserInfix(s) => {
                        return Err(SemaError::new(
                            format!("Undefined infix operator '{s}'"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    BinOpAst::Implies
                    | BinOpAst::Iff
                    | BinOpAst::LeadsTo
                    | BinOpAst::And
                    | BinOpAst::Or => {
                        unreachable!()
                    }
                };
                match bop {
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::IntDiv
                    | BinOp::Mod
                    | BinOp::Pow
                    | BinOp::Range
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge => {
                        if !self.scope.std_mods.contains("Naturals")
                            && !self.scope.std_mods.contains("Integers")
                            && !self.scope.std_mods.contains("Reals")
                        {
                            return Err(SemaError::new(
                                format!(
                                    "Operator '{sym_name}' requires EXTENDS Naturals, Integers, or Reals"
                                ),
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                    BinOp::Concat => {
                        if !self.scope.std_mods.contains("Sequences")
                            && !self.scope.std_mods.contains("Strings")
                        {
                            return Err(SemaError::new(
                                "Operator '\\o' requires EXTENDS Sequences or Strings",
                                Some(span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                    }
                    BinOp::MapTo | BinOp::FuncCombine if !self.scope.std_mods.contains("TLC") => {
                        return Err(SemaError::new(
                            format!("Operator '{sym_name}' requires EXTENDS TLC"),
                            Some(span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    }
                    _ => {}
                }
                HirExpr::BinOp {
                    op: bop,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    span,
                }
            }
        })
    }

    fn hir_has_temporal(&self, expr: &HirExpr) -> bool {
        fn check(
            ops: &[OpDef],
            expr: &HirExpr,
            temporal_locals: Option<&HashSet<LocalId>>,
            visited: &mut Vec<OpId>,
        ) -> bool {
            match expr {
                HirExpr::Always(..)
                | HirExpr::Eventually(..)
                | HirExpr::LeadsTo(..)
                | HirExpr::WhilePlus(..)
                | HirExpr::TempForall { .. }
                | HirExpr::TempExists { .. }
                | HirExpr::BoxAction { .. }
                | HirExpr::AngleAction { .. }
                | HirExpr::WeakFairness { .. }
                | HirExpr::StrongFairness { .. }
                | HirExpr::Builtin {
                    op: BuiltinOp::RTBound | BuiltinOp::RTnow,
                    ..
                } => true,
                HirExpr::LocalVar { local, .. } => {
                    temporal_locals.is_some_and(|locals| locals.contains(local))
                }
                HirExpr::LocalCall { local, args, .. } => {
                    temporal_locals.is_some_and(|locals| locals.contains(local))
                        || args.iter().any(|a| check(ops, a, temporal_locals, visited))
                }
                HirExpr::Let { defs, body, .. } => {
                    let mut scoped = temporal_locals.cloned().unwrap_or_default();
                    loop {
                        let mut changed = false;
                        for d in defs {
                            if !scoped.contains(&d.local)
                                && check(ops, &d.body, Some(&scoped), visited)
                            {
                                scoped.insert(d.local);
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    check(ops, body, Some(&scoped), visited)
                }
                HirExpr::OpCall { op, args, .. } => {
                    if args.iter().any(|a| check(ops, a, temporal_locals, visited)) {
                        return true;
                    }
                    let idx = usize::from(op.0);
                    if idx < ops.len() && !visited.contains(op) {
                        if ops[idx].level == OpLevel::Temporal {
                            return true;
                        }
                        if let OpBody::Expr(b) = &ops[idx].body {
                            visited.push(*op);
                            let res = check(ops, b, None, visited);
                            visited.pop();
                            return res;
                        }
                    }
                    false
                }
                HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => {
                    let idx = usize::from(op.0);
                    if idx < ops.len() && !visited.contains(op) {
                        if ops[idx].level == OpLevel::Temporal {
                            return true;
                        }
                        if let OpBody::Expr(b) = &ops[idx].body {
                            visited.push(*op);
                            let res = check(ops, b, None, visited);
                            visited.pop();
                            return res;
                        }
                    }
                    false
                }
                _ => {
                    let mut found = false;
                    expr.visit_children(&mut |c| {
                        if !found && check(ops, c, temporal_locals, visited) {
                            found = true;
                        }
                    });
                    found
                }
            }
        }
        check(
            &self.compiler.ops,
            expr,
            Some(&self.temporal_locals),
            &mut Vec::new(),
        )
    }

    fn lower_junction(
        &mut self,
        is_or: bool,
        items: &[Expr],
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let mut lowered_items = Vec::with_capacity(items.len());
        let mut any_temporal = false;
        for item in items {
            let lowered = self.lower_expr(item)?;
            if self.hir_has_temporal(&lowered) {
                any_temporal = true;
            }
            lowered_items.push(lowered);
        }
        let mut flat = Vec::new();
        for lowered in lowered_items {
            let matches_polarity = if is_or {
                matches!(lowered, HirExpr::Or(..))
            } else {
                matches!(lowered, HirExpr::And(..))
            };
            if matches_polarity && any_temporal && !self.hir_has_temporal(&lowered) {
                flat.push(lowered);
            } else if is_or {
                push_flat_or(&mut flat, lowered);
            } else {
                push_flat_and(&mut flat, lowered);
            }
        }
        if flat.len() == 1 {
            return Ok(flat.remove(0));
        }
        if is_or {
            Ok(HirExpr::Or(flat, span))
        } else {
            Ok(HirExpr::And(flat, span))
        }
    }

    fn check_let_name(
        &mut self,
        name: &str,
        span: Span,
        seen_let_names: &mut HashSet<String>,
    ) -> Result<(), SemaError> {
        if self.scope.symbols.contains_key(name)
            || self.scope.instances.contains_key(name)
            || self.scope.is_imported_std_op(name)
            || self.locals.iter().any(|frame| frame.contains_key(name))
            || self
                .let_instances
                .iter()
                .any(|frame| frame.contains_key(name))
            || !seen_let_names.insert(name.to_owned())
        {
            self.pop_scope();
            return Err(SemaError::new(
                format!("Multiply-defined symbol '{name}' in LET"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn collect_ast_referenced_names(expr: &Expr, out: &mut HashSet<String>) {
        match expr {
            Expr::Bool(..)
            | Expr::Int(..)
            | Expr::Real(..)
            | Expr::Str(..)
            | Expr::At(..)
            | Expr::StepRef { .. } => {}
            Expr::Ident(name, _) => {
                out.insert(name.clone());
            }
            Expr::Paren(inner, _)
            | Expr::Prime(inner, _)
            | Expr::Labeled { expr: inner, .. }
            | Expr::FieldAccess { record: inner, .. }
            | Expr::TempForall { body: inner, .. }
            | Expr::TempExists { body: inner, .. }
            | Expr::Lambda { body: inner, .. } => {
                Self::collect_ast_referenced_names(inner, out);
            }
            Expr::Unary {
                op, expr: inner, ..
            } => {
                if matches!(op, UnaryOpAst::Neg) {
                    out.insert("-.".to_owned());
                }
                Self::collect_ast_referenced_names(inner, out);
            }
            Expr::UserPostfix {
                op, expr: inner, ..
            } => {
                out.insert((*op).to_owned());
                Self::collect_ast_referenced_names(inner, out);
            }
            Expr::BinOp { op, lhs, rhs, .. } => {
                out.insert(op.sym_name().to_owned());
                Self::collect_ast_referenced_names(lhs, out);
                Self::collect_ast_referenced_names(rhs, out);
            }
            Expr::Tuple(xs, _)
            | Expr::SetEnum(xs, _)
            | Expr::Cross(xs, _)
            | Expr::Junction { items: xs, .. } => {
                for x in xs {
                    Self::collect_ast_referenced_names(x, out);
                }
            }
            Expr::SetFilter { binder, pred, .. } => {
                if let Some(set) = &binder.set {
                    Self::collect_ast_referenced_names(set, out);
                }
                Self::collect_ast_referenced_names(pred, out);
            }
            Expr::SetMap { expr, binders, .. }
            | Expr::FuncCtor {
                binders,
                body: expr,
                ..
            }
            | Expr::Forall {
                binders,
                body: expr,
                ..
            }
            | Expr::Exists {
                binders,
                body: expr,
                ..
            } => {
                for b in binders {
                    if let Some(set) = &b.set {
                        Self::collect_ast_referenced_names(set, out);
                    }
                }
                Self::collect_ast_referenced_names(expr, out);
            }
            Expr::Choose { binder, body, .. } => {
                if let Some(set) = &binder.set {
                    Self::collect_ast_referenced_names(set, out);
                }
                Self::collect_ast_referenced_names(body, out);
            }
            Expr::FuncSet {
                domain: a,
                codomain: b,
                ..
            }
            | Expr::BoxAction {
                action: a, vars: b, ..
            }
            | Expr::AngleAction {
                action: a, vars: b, ..
            }
            | Expr::WeakFairness {
                vars: a, action: b, ..
            }
            | Expr::StrongFairness {
                vars: a, action: b, ..
            }
            | Expr::ActionCompose(a, b, _)
            | Expr::WhilePlus(a, b, _) => {
                Self::collect_ast_referenced_names(a, out);
                Self::collect_ast_referenced_names(b, out);
            }
            Expr::RecordCtor(fields, _) | Expr::RecordSet(fields, _) => {
                for (_, e) in fields {
                    Self::collect_ast_referenced_names(e, out);
                }
            }
            Expr::Except { base, updates, .. } => {
                Self::collect_ast_referenced_names(base, out);
                for u in updates {
                    for step in &u.path {
                        if let ExceptStepAst::Index(args, _) = step {
                            for a in args {
                                Self::collect_ast_referenced_names(a, out);
                            }
                        }
                    }
                    Self::collect_ast_referenced_names(&u.value, out);
                }
            }
            Expr::FuncApp {
                func: callee, args, ..
            }
            | Expr::Call { callee, args, .. } => {
                Self::collect_ast_referenced_names(callee, out);
                for a in args {
                    Self::collect_ast_referenced_names(a, out);
                }
            }
            Expr::Qualified { module, .. } => {
                Self::collect_ast_referenced_names(module, out);
            }
            Expr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                Self::collect_ast_referenced_names(cond, out);
                Self::collect_ast_referenced_names(then_br, out);
                Self::collect_ast_referenced_names(else_br, out);
            }
            Expr::Case { arms, other, .. } => {
                for (c, b) in arms {
                    Self::collect_ast_referenced_names(c, out);
                    Self::collect_ast_referenced_names(b, out);
                }
                if let Some(o) = other {
                    Self::collect_ast_referenced_names(o, out);
                }
            }
            Expr::Let { defs, body, .. } => {
                for d in defs {
                    match d {
                        LetDefAst::Op(op) => Self::collect_ast_referenced_names(&op.body, out),
                        LetDefAst::FuncDef(fdef) => {
                            for b in &fdef.binders {
                                if let Some(set) = &b.set {
                                    Self::collect_ast_referenced_names(set, out);
                                }
                            }
                            Self::collect_ast_referenced_names(&fdef.body, out);
                        }
                        LetDefAst::Instance(sub_inst) => {
                            for (_, rhs, _) in &sub_inst.substitutions {
                                Self::collect_ast_referenced_names(rhs, out);
                            }
                        }
                        LetDefAst::Recursive(..) => {}
                    }
                }
                Self::collect_ast_referenced_names(body, out);
            }
        }
    }

    fn collect_instance_needed_names(&self, inst: &InstanceDeclAst) -> HashSet<String> {
        let mut needed = HashSet::new();
        for (_, rhs, _) in &inst.substitutions {
            Self::collect_ast_referenced_names(rhs, &mut needed);
        }
        let mut target_chain = Vec::new();
        let mut visited = HashSet::new();
        self.compiler.collect_target_extends(
            &inst.target_module,
            &self.scope.submodules,
            &mut visited,
            &mut target_chain,
        );
        for m_name in &target_chain {
            let items = if let Some(entry) = self.scope.submodules.get(m_name) {
                &entry.ast.items
            } else if let Some((_, ast)) = self.compiler.graph.modules.get(m_name) {
                &ast.items
            } else {
                continue;
            };
            for item in items {
                match item {
                    ModuleItem::Constants(decls, _) => {
                        for c in decls {
                            needed.insert(c.name.clone());
                        }
                    }
                    ModuleItem::Variables(decls, _) => {
                        for v in decls {
                            needed.insert(v.name.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        needed
    }

    fn capture_let_instance_env(
        &mut self,
        inst: &InstanceDeclAst,
    ) -> (ModuleScope, Vec<OpParamAst>, Vec<(LocalId, usize)>) {
        let span = inst.span;
        let needed_names = self.collect_instance_needed_names(inst);
        let mut rhs_scope = self.scope.clone();
        let mut captured_lids: Vec<(LocalId, usize)> =
            Vec::with_capacity(self.instance_param_locals.len());
        let mut captured_params: Vec<OpParamAst> =
            Vec::with_capacity(self.instance_param_locals.len());
        for (idx, &(_, lid, arity)) in self.instance_param_locals.iter().enumerate() {
            captured_lids.push((lid, arity));
            captured_params.push(OpParamAst {
                name: format!("$outer_inst_{idx}"),
                arity,
                span,
            });
        }
        let mut seen_local_names: HashSet<String> = HashSet::new();
        for frame in self.locals.iter().rev() {
            let mut entries: Vec<(&String, &(LocalId, usize))> = frame.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            for (lname, &(lid, larity)) in entries {
                if !seen_local_names.insert(lname.clone()) {
                    continue;
                }
                if !needed_names.contains(lname.as_str()) && self.temporal_locals.contains(&lid) {
                    continue;
                }
                let idx = if let Some(pos) = captured_lids
                    .iter()
                    .position(|&(existing, _)| existing == lid)
                {
                    pos
                } else {
                    let pos = captured_lids.len();
                    captured_lids.push((lid, larity));
                    captured_params.push(OpParamAst {
                        name: lname.clone(),
                        arity: larity,
                        span,
                    });
                    pos
                };
                rhs_scope
                    .symbols
                    .insert(lname.clone(), Sym::CapturedLocal(idx, larity));
            }
        }
        for frame in &self.let_instances {
            for (inst_name, (info, l_lids)) in frame {
                let mut indices = Vec::with_capacity(l_lids.len());
                for &(lid, larity) in l_lids {
                    let idx = if let Some(pos) = captured_lids
                        .iter()
                        .position(|&(existing, _)| existing == lid)
                    {
                        pos
                    } else {
                        let pos = captured_lids.len();
                        captured_lids.push((lid, larity));
                        captured_params.push(OpParamAst {
                            name: format!("$let_cap_{pos}"),
                            arity: larity,
                            span,
                        });
                        pos
                    };
                    indices.push(idx);
                }
                rhs_scope
                    .let_instances
                    .insert(inst_name.clone(), (info.clone(), indices));
            }
        }
        (rhs_scope, captured_params, captured_lids)
    }

    fn lower_func_def_body(
        &mut self,
        name: &str,
        binders: &[BinderAst],
        body: &Expr,
        span: Span,
        is_rec_declared: bool,
    ) -> Result<HirExpr, SemaError> {
        let mut lowered_sets = Vec::with_capacity(binders.len());
        for b in binders {
            let Some(set_ast) = &b.set else {
                return Err(SemaError::new(
                    "Unbounded function definition binder is not supported",
                    Some(b.span),
                    Some(self.scope.mod_name.clone()),
                ));
            };
            lowered_sets.push(self.lower_expr(set_ast)?);
        }
        self.push_scope();
        let mut hir_binders = Vec::with_capacity(binders.len());
        let mut bound_names: HashSet<String> = HashSet::new();
        for (b, set_hir) in binders.iter().zip(lowered_sets) {
            let pattern =
                match self.bind_func_binder_pattern(&b.pattern, name, &mut bound_names, b.span) {
                    Ok(pat) => pat,
                    Err(err) => {
                        self.pop_scope();
                        return Err(err);
                    }
                };
            hir_binders.push(Binder {
                pattern,
                set: Box::new(set_hir),
                span: b.span,
            });
        }
        let self_local = self.alloc_local();
        self.push_scope();
        self.push_local(name.to_owned(), self_local, 0);
        let prev_func_arity = if is_rec_declared {
            self.local_func_def_arity.insert(self_local, binders.len())
        } else {
            None
        };
        let hir_body = self.lower_expr(body);
        if is_rec_declared {
            if let Some(pa) = prev_func_arity {
                self.local_func_def_arity.insert(self_local, pa);
            } else {
                self.local_func_def_arity.remove(&self_local);
            }
        }
        self.pop_scope();
        self.pop_scope();
        let hir_body = hir_body?;
        if is_rec_declared || hir_body.uses_local(self_local) {
            Ok(HirExpr::RecFunc {
                self_local,
                binders: hir_binders,
                body: Box::new(hir_body),
                span,
            })
        } else {
            Ok(HirExpr::FuncCtor {
                binders: hir_binders,
                body: Box::new(hir_body),
                span,
            })
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_let_defs_into(
        &mut self,
        defs: &[LetDefAst],
        hir_defs: &mut Vec<LocalOpDef>,
        inst_seqs: &mut Vec<u32>,
        check_recursive: bool,
        span: Span,
    ) -> Result<bool, SemaError> {
        let mut rec_pending: HashMap<String, (LocalId, usize)> = HashMap::new();
        let mut has_recursive = false;
        let mut seen_let_names = HashSet::new();
        for d in defs {
            match d {
                LetDefAst::Recursive(decls, _) => {
                    has_recursive = true;
                    for r in decls {
                        self.check_let_name(&r.name, r.span, &mut seen_let_names)?;
                        let lid = self.alloc_local();
                        self.push_local(r.name.clone(), lid, r.arity);
                        rec_pending.insert(r.name.clone(), (lid, r.arity));
                    }
                }
                LetDefAst::Op(op) => {
                    let lid = if let Some((existing_id, arity)) = rec_pending.remove(&op.name) {
                        if arity != op.params.len() {
                            return Err(SemaError::new(
                                format!("RECURSIVE arity mismatch in LET for '{}'", op.name),
                                Some(op.span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        self.compiler.recursive_locals.insert(existing_id);
                        existing_id
                    } else {
                        self.check_let_name(&op.name, op.span, &mut seen_let_names)?;
                        self.alloc_local()
                    };

                    check_unique_names(
                        op.params.iter().map(|p| (p.name.as_str(), p.span)),
                        "parameter",
                        &self.scope.mod_name,
                    )?;
                    for p in &op.params {
                        if p.name == op.name
                            && !self.locals.last().is_some_and(|f| f.contains_key(&p.name))
                        {
                            return Err(SemaError::new(
                                format!("Multiply-defined symbol '{}'", p.name),
                                Some(op.span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        self.check_local_binding(&p.name, op.span)?;
                    }
                    self.push_scope();
                    let def_body_res = (|| -> Result<(Vec<OpParam>, HirExpr), SemaError> {
                        let mut params = Vec::with_capacity(op.params.len());
                        for p in &op.params {
                            let plid = self.alloc_local();
                            self.push_local(p.name.clone(), plid, p.arity);
                            params.push(OpParam {
                                local: plid,
                                name: p.name.clone(),
                                arity: p.arity,
                            });
                        }
                        let body = self.lower_expr(&op.body)?;
                        Ok((params, body))
                    })();
                    self.pop_scope();
                    let (params, def_body) = def_body_res?;

                    if self.hir_has_temporal(&def_body) {
                        self.temporal_locals.insert(lid);
                    }
                    self.push_local(op.name.clone(), lid, op.params.len());
                    self.local_op_ast_exprs.insert(
                        lid,
                        (
                            op.params
                                .iter()
                                .map(|p| (p.name.clone(), p.arity))
                                .collect(),
                            op.body.clone(),
                        ),
                    );
                    hir_defs.push(LocalOpDef {
                        local: lid,
                        name: op.name.clone(),
                        params,
                        body: def_body,
                        span: op.span,
                    });
                }
                LetDefAst::FuncDef(fdef) => {
                    let (lid, is_rec) =
                        if let Some((existing_id, arity)) = rec_pending.remove(&fdef.name) {
                            if arity != 0 {
                                return Err(SemaError::new(
                                    format!("RECURSIVE arity mismatch in LET for '{}'", fdef.name),
                                    Some(fdef.span),
                                    Some(self.scope.mod_name.clone()),
                                ));
                            }
                            (existing_id, true)
                        } else {
                            self.check_let_name(&fdef.name, fdef.span, &mut seen_let_names)?;
                            (self.alloc_local(), false)
                        };
                    let def_body = self.lower_func_def_body(
                        &fdef.name,
                        &fdef.binders,
                        &fdef.body,
                        fdef.span,
                        is_rec,
                    )?;
                    if self.hir_has_temporal(&def_body) {
                        self.temporal_locals.insert(lid);
                    }
                    self.push_local(fdef.name.clone(), lid, 0);
                    self.local_func_def_arity.insert(lid, fdef.binders.len());
                    hir_defs.push(LocalOpDef {
                        local: lid,
                        name: fdef.name.clone(),
                        params: Vec::new(),
                        body: def_body,
                        span: fdef.span,
                    });
                }
                LetDefAst::Instance(inst) => {
                    let Some(alias) = &inst.alias else {
                        return Err(SemaError::new(
                            "Unnamed INSTANCE in LET is not supported",
                            Some(inst.span),
                            Some(self.scope.mod_name.clone()),
                        ));
                    };
                    self.check_let_name(alias, inst.span, &mut seen_let_names)?;
                    let (mut rhs_scope, captured_params, captured_lids) =
                        if is_standard_module(&inst.target_module)
                            && !self
                                .compiler
                                .graph
                                .modules
                                .contains_key(inst.target_module.as_str())
                        {
                            (self.scope.clone(), Vec::new(), Vec::new())
                        } else {
                            self.capture_let_instance_env(inst)
                        };
                    let seq = self.compiler.next_unnamed_inst_id;
                    self.compiler.next_unnamed_inst_id += 1;
                    let seq_u32 = u32::try_from(seq).map_err(|_| {
                        SemaError::new(
                            "LET instance sequence overflow",
                            Some(inst.span),
                            Some(self.scope.mod_name.clone()),
                        )
                    })?;
                    inst_seqs.push(seq_u32);
                    let let_prefix = format!("$let_inst{seq}");
                    let check_start = self.compiler.with_rhs_checks.len();
                    self.compiler.lower_instance_decl(
                        inst,
                        &mut rhs_scope,
                        Some(&let_prefix),
                        &captured_params,
                        InstanceLowerOptions {
                            hidden_local: false,
                            capture_outer_params: true,
                            parent_isolated: true,
                            in_let: true,
                            unnamed_local_wrap: false,
                        },
                    )?;
                    let outer_locals_vec: Vec<LocalId> =
                        captured_lids.iter().map(|&(lid, _)| lid).collect();
                    for check in &mut self.compiler.with_rhs_checks[check_start..] {
                        if check.owner_op.is_none() && check.params.len() >= outer_locals_vec.len()
                        {
                            check.owner_op = self.owner_op;
                            check.let_span = Some(span);
                            check.outer_locals.clone_from(&outer_locals_vec);
                        }
                    }
                    let info = rhs_scope.instances.remove(alias).ok_or_else(|| {
                        SemaError::new(
                            format!("Failed to bind LET instance '{alias}'"),
                            Some(inst.span),
                            Some(self.scope.mod_name.clone()),
                        )
                    })?;
                    self.push_let_instance(alias.clone(), info, captured_lids);
                }
            }
        }

        if check_recursive && let Some((missing, _)) = rec_pending.into_iter().next() {
            return Err(SemaError::new(
                format!("RECURSIVE local operator '{missing}' in LET has no definition"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }

        if has_recursive {
            loop {
                let mut changed = false;
                for d in &*hir_defs {
                    if !self.temporal_locals.contains(&d.local) && self.hir_has_temporal(&d.body) {
                        self.temporal_locals.insert(d.local);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        Ok(has_recursive)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_let(
        &mut self,
        defs: &[LetDefAst],
        body: &Expr,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        self.push_scope();
        let mut hir_defs = Vec::new();
        let mut inst_seqs = Vec::new();
        let has_recursive =
            match self.lower_let_defs_into(defs, &mut hir_defs, &mut inst_seqs, true, span) {
                Ok(hr) => hr,
                Err(e) => {
                    self.pop_scope();
                    return Err(e);
                }
            };

        let hir_body = self.lower_expr(body);
        self.pop_scope();
        let hir_body = hir_body?;
        let ordered_defs = if has_recursive {
            order_let_recursive_defs(hir_defs)
        } else {
            hir_defs
        };
        Ok(HirExpr::Let {
            defs: ordered_defs,
            body: Box::new(hir_body),
            inst_seqs,
            span,
        })
    }

    fn bind_func_binder_pattern(
        &mut self,
        pat: &BinderPatAst,
        func_name: &str,
        bound_names: &mut HashSet<String>,
        span: Span,
    ) -> Result<BinderPattern, SemaError> {
        match pat {
            BinderPatAst::Single(bname) => {
                if bname == func_name || !bound_names.insert(bname.clone()) {
                    return Err(SemaError::new(
                        format!("Multiply-defined symbol '{bname}'"),
                        Some(span),
                        Some(self.scope.mod_name.clone()),
                    ));
                }
                self.check_local_binding(bname, span)?;
                let lid = self.alloc_local();
                self.push_local(bname.clone(), lid, 0);
                Ok(BinderPattern::Single(lid))
            }
            BinderPatAst::Tuple(pats) => {
                let mut sub_pats = Vec::with_capacity(pats.len());
                let mut flat_ids = Vec::with_capacity(pats.len());
                let mut all_single = true;
                for sub in pats {
                    let lowered =
                        self.bind_func_binder_pattern(sub, func_name, bound_names, span)?;
                    if let BinderPattern::Single(lid) = lowered {
                        flat_ids.push(lid);
                    } else {
                        all_single = false;
                    }
                    sub_pats.push(lowered);
                }
                if all_single {
                    Ok(BinderPattern::Tuple(flat_ids))
                } else {
                    Ok(BinderPattern::NestedTuple(sub_pats))
                }
            }
        }
    }

    fn bind_binder_pattern(
        &mut self,
        pat: &BinderPatAst,
        span: Span,
    ) -> Result<BinderPattern, SemaError> {
        match pat {
            BinderPatAst::Single(name) => {
                self.check_local_binding(name, span)?;
                let lid = self.alloc_local();
                self.push_local(name.clone(), lid, 0);
                Ok(BinderPattern::Single(lid))
            }
            BinderPatAst::Tuple(pats) => {
                let mut sub_pats = Vec::with_capacity(pats.len());
                let mut flat_ids = Vec::with_capacity(pats.len());
                let mut all_single = true;
                for sub in pats {
                    let lowered = self.bind_binder_pattern(sub, span)?;
                    if let BinderPattern::Single(lid) = lowered {
                        flat_ids.push(lid);
                    } else {
                        all_single = false;
                    }
                    sub_pats.push(lowered);
                }
                if all_single {
                    Ok(BinderPattern::Tuple(flat_ids))
                } else {
                    Ok(BinderPattern::NestedTuple(sub_pats))
                }
            }
        }
    }

    fn lower_and_bind(
        &mut self,
        binder: &BinderAst,
        allow_lazy_unbounded: bool,
    ) -> Result<Binder, SemaError> {
        let set_hir = match &binder.set {
            Some(set_ast) => self.lower_expr(set_ast)?,
            None if allow_lazy_unbounded => HirExpr::Unbounded(binder.span),
            None if self.allow_unbounded_binders => HirExpr::Bool(true),
            None => {
                return Err(SemaError::new(
                    "Unbounded quantifier/comprehension is not supported",
                    Some(binder.span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
        };
        let pattern = self.bind_binder_pattern(&binder.pattern, binder.span)?;
        Ok(Binder {
            pattern,
            set: Box::new(set_hir),
            span: binder.span,
        })
    }

    fn lower_slice(&mut self, exprs: &[Expr]) -> Result<Vec<HirExpr>, SemaError> {
        exprs.iter().map(|e| self.lower_expr(e)).collect()
    }
}

fn push_flat_and(out: &mut Vec<HirExpr>, expr: HirExpr) {
    match expr {
        HirExpr::And(items, _) => out.extend(items),
        other => out.push(other),
    }
}

fn push_flat_or(out: &mut Vec<HirExpr>, expr: HirExpr) {
    match expr {
        HirExpr::Or(items, _) => out.extend(items),
        other => out.push(other),
    }
}

fn compute_fixed_point_levels(spec: &mut CompiledSpec) {
    loop {
        let mut changed = false;
        for idx in 0..spec.ops.len() {
            if let OpBody::Expr(expr) = &spec.ops[idx].body {
                let new_lvl = expr_level(spec, &|id| id, expr);
                if new_lvl > spec.ops[idx].level {
                    spec.ops[idx].level = new_lvl;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OpLevelSig {
    body_level: OpLevel,
    param_weights: Vec<bool>,
    param_max: Vec<OpLevel>,
    ho_arg_max_level: Vec<Vec<OpLevel>>,
    ho_arg_deps: Vec<Vec<HashSet<usize>>>,
}

type CapturedHoSlot = (OpLevel, HashSet<usize>, HashSet<LocalId>);
type CapturedHoMap = HashMap<LocalId, Vec<CapturedHoSlot>>;
type SavedHoSnapshot = Vec<(LocalId, Vec<OpLevel>, Vec<HashSet<LocalId>>)>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct LocalLevelSig {
    level: OpLevel,
    param_weights: Vec<bool>,
    param_max: Vec<OpLevel>,
    outer_deps: HashSet<LocalId>,
    ho_arg_max_level: Vec<Vec<OpLevel>>,
    ho_arg_deps: Vec<Vec<HashSet<usize>>>,
    ho_arg_outer_deps: Vec<Vec<HashSet<LocalId>>>,
    captured_ho_calls: CapturedHoMap,
}

struct EvalLvl {
    level: OpLevel,
    outer_deps: HashSet<LocalId>,
}

type LetWithChecksMap<'a> = HashMap<(Option<OpId>, Span), Vec<&'a WithRhsCheck>>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SemaModalKind {
    None {
        leading_not_odd: bool,
    },
    PendingBox {
        not_parity: u8,
        parent_not_odd: bool,
    },
    PendingEv {
        not_parity: u8,
        parent_not_odd: bool,
    },
    InBoxEv,
    InEvBox,
    LockedOut,
}

impl SemaModalKind {
    const ROOT: Self = Self::None {
        leading_not_odd: false,
    };

    const fn after_not(self) -> Self {
        match self {
            Self::None { leading_not_odd } => Self::None {
                leading_not_odd: !leading_not_odd,
            },
            Self::PendingBox {
                not_parity: 0 | 2,
                parent_not_odd,
            } => Self::PendingBox {
                not_parity: 1,
                parent_not_odd,
            },
            Self::PendingBox { parent_not_odd, .. } => Self::PendingBox {
                not_parity: 2,
                parent_not_odd,
            },
            Self::PendingEv {
                not_parity: 0 | 2,
                parent_not_odd,
            } => Self::PendingEv {
                not_parity: 1,
                parent_not_odd,
            },
            Self::PendingEv { parent_not_odd, .. } => Self::PendingEv {
                not_parity: 2,
                parent_not_odd,
            },
            Self::InBoxEv | Self::InEvBox | Self::LockedOut => Self::LockedOut,
        }
    }

    const fn after_always(self) -> Self {
        match self {
            Self::None { leading_not_odd } => Self::PendingBox {
                not_parity: 0,
                parent_not_odd: leading_not_odd,
            },
            Self::PendingBox {
                not_parity: 0,
                parent_not_odd,
            } => Self::PendingBox {
                not_parity: 0,
                parent_not_odd,
            },
            Self::PendingBox {
                not_parity: 1,
                parent_not_odd: false,
            }
            | Self::PendingEv { not_parity: 0, .. }
            | Self::InEvBox => Self::InEvBox,
            Self::PendingBox { .. } | Self::PendingEv { .. } | Self::InBoxEv | Self::LockedOut => {
                Self::LockedOut
            }
        }
    }

    const fn after_eventually(self) -> Self {
        match self {
            Self::None { leading_not_odd } => Self::PendingEv {
                not_parity: 0,
                parent_not_odd: leading_not_odd,
            },
            Self::PendingEv {
                not_parity: 0,
                parent_not_odd,
            } => Self::PendingEv {
                not_parity: 0,
                parent_not_odd,
            },
            Self::PendingEv {
                not_parity: 1,
                parent_not_odd: false,
            }
            | Self::PendingBox { not_parity: 0, .. }
            | Self::InBoxEv => Self::InBoxEv,
            Self::PendingBox { .. } | Self::PendingEv { .. } | Self::InEvBox | Self::LockedOut => {
                Self::LockedOut
            }
        }
    }

    const fn into_transparent(self) -> Self {
        match self {
            Self::None { leading_not_odd } => Self::None { leading_not_odd },
            Self::PendingBox {
                not_parity: 0,
                parent_not_odd,
            } => Self::PendingBox {
                not_parity: 0,
                parent_not_odd,
            },
            Self::PendingEv {
                not_parity: 0,
                parent_not_odd,
            } => Self::PendingEv {
                not_parity: 0,
                parent_not_odd,
            },
            Self::PendingBox { .. }
            | Self::PendingEv { .. }
            | Self::InBoxEv
            | Self::InEvBox
            | Self::LockedOut => Self::LockedOut,
        }
    }

    const fn into_implies_lhs(self) -> Self {
        match self {
            Self::None { leading_not_odd } => Self::None {
                leading_not_odd: !leading_not_odd,
            },
            Self::PendingBox { .. }
            | Self::PendingEv { .. }
            | Self::InBoxEv
            | Self::InEvBox
            | Self::LockedOut => Self::LockedOut,
        }
    }
}

struct LevelCheckCtx<'a, 'b> {
    spec: &'a CompiledSpec,
    sigs: &'a [OpLevelSig],
    let_sigs: HashMap<LocalId, LocalLevelSig>,
    let_defs: HashMap<LocalId, LocalOpDef>,
    active_param_max: HashMap<LocalId, OpLevel>,
    active_ho_arg_level: HashMap<LocalId, Vec<OpLevel>>,
    active_ho_arg_deps: HashMap<LocalId, Vec<HashSet<LocalId>>>,
    active_local_modals: HashSet<(LocalId, SemaModalKind)>,
    checked_local_modals: HashSet<(LocalId, SemaModalKind)>,
    checked_op_modals: Option<&'b mut HashSet<(OpId, SemaModalKind)>>,
    with_checks_by_let: Option<&'a LetWithChecksMap<'a>>,
    recursive_locals: Option<&'a HashSet<LocalId>>,
    current_op: Option<OpId>,
    check_violation: bool,
    modal: SemaModalKind,
}

impl<'a> LevelCheckCtx<'a, '_> {
    fn new(spec: &'a CompiledSpec, sigs: &'a [OpLevelSig], check_violation: bool) -> Self {
        Self {
            spec,
            sigs,
            let_sigs: HashMap::new(),
            let_defs: HashMap::new(),
            active_param_max: HashMap::new(),
            active_ho_arg_level: HashMap::new(),
            active_ho_arg_deps: HashMap::new(),
            active_local_modals: HashSet::new(),
            checked_local_modals: HashSet::new(),
            checked_op_modals: None,
            with_checks_by_let: None,
            recursive_locals: None,
            current_op: None,
            check_violation,
            modal: SemaModalKind::ROOT,
        }
    }

    fn check_op_under_modal(&mut self, op_id: OpId, modal: SemaModalKind) -> Result<(), SemaError> {
        if !self.check_violation || modal == SemaModalKind::ROOT {
            return Ok(());
        }
        let idx = usize::from(op_id.0);
        if self.sigs[idx].body_level != OpLevel::Temporal {
            return Ok(());
        }
        let Some(cache) = self.checked_op_modals.as_deref_mut() else {
            return Ok(());
        };
        if !cache.insert((op_id, modal)) {
            return Ok(());
        }
        let op = &self.spec.ops[idx];
        let OpBody::Expr(expr) = &op.body else {
            return Ok(());
        };
        let mut sub_ctx = LevelCheckCtx::new(self.spec, self.sigs, true);
        sub_ctx.with_checks_by_let = self.with_checks_by_let;
        sub_ctx.recursive_locals = self.recursive_locals;
        sub_ctx.current_op = Some(op_id);
        sub_ctx.modal = modal;
        sub_ctx.checked_op_modals = Some(cache);
        seed_op_level_ctx(&mut sub_ctx, op, &self.sigs[idx]);
        let _ = sub_ctx.eval(expr)?;
        Ok(())
    }

    fn check_local_def_under_modal(
        &mut self,
        local: LocalId,
        modal: SemaModalKind,
    ) -> Result<(), SemaError> {
        if !self.check_violation || modal == SemaModalKind::ROOT {
            return Ok(());
        }
        let Some(lsig) = self.let_sigs.get(&local).cloned() else {
            return Ok(());
        };
        if lsig.level != OpLevel::Temporal {
            return Ok(());
        }
        let Some(def) = self.let_defs.get(&local).cloned() else {
            return Ok(());
        };
        let key = (local, modal);
        if self.checked_local_modals.contains(&key) || !self.active_local_modals.insert(key) {
            return Ok(());
        }
        let saved_modal = self.modal;
        let mut saved_param = Vec::with_capacity(def.params.len());
        let mut saved_ho_lvl = Vec::new();
        let mut saved_ho_deps = Vec::new();
        for (j, p) in def.params.iter().enumerate() {
            saved_param.push((
                p.local,
                self.active_param_max.insert(p.local, lsig.param_max[j]),
            ));
            if p.arity > 0 {
                saved_ho_lvl.push((
                    p.local,
                    self.active_ho_arg_level
                        .insert(p.local, lsig.ho_arg_max_level[j].clone()),
                ));
                let deps = (0..p.arity)
                    .map(|m| {
                        let mut s: HashSet<LocalId> = lsig.ho_arg_deps[j][m]
                            .iter()
                            .map(|&dp| def.params[dp].local)
                            .collect();
                        s.extend(lsig.ho_arg_outer_deps[j][m].iter().copied());
                        s
                    })
                    .collect();
                saved_ho_deps.push((p.local, self.active_ho_arg_deps.insert(p.local, deps)));
            }
        }
        self.modal = modal;
        let res = self.eval(&def.body);
        self.modal = saved_modal;
        for (lid, prev) in saved_param.into_iter().rev() {
            if let Some(old) = prev {
                self.active_param_max.insert(lid, old);
            } else {
                self.active_param_max.remove(&lid);
            }
        }
        for (lid, prev) in saved_ho_lvl.into_iter().rev() {
            if let Some(old) = prev {
                self.active_ho_arg_level.insert(lid, old);
            } else {
                self.active_ho_arg_level.remove(&lid);
            }
        }
        for (lid, prev) in saved_ho_deps.into_iter().rev() {
            if let Some(old) = prev {
                self.active_ho_arg_deps.insert(lid, old);
            } else {
                self.active_ho_arg_deps.remove(&lid);
            }
        }
        self.active_local_modals.remove(&key);
        let _ = res?;
        self.checked_local_modals.insert(key);
        Ok(())
    }

    fn level_err(&self, span: Span, arg_one_based: usize) -> SemaError {
        let mod_name = self
            .spec
            .module_names
            .get(usize::from(span.module.0))
            .cloned();
        SemaError::new(
            format!(
                "Level of argument {arg_one_based} exceeds the maximum level allowed by the operator"
            ),
            Some(span),
            mod_name,
        )
    }

    fn tighten_max(
        &mut self,
        res: &EvalLvl,
        max_lvl: OpLevel,
        span: Span,
        arg_one_based: usize,
    ) -> Result<(), SemaError> {
        if self.check_violation && res.level > max_lvl {
            return Err(self.level_err(span, arg_one_based));
        }
        for lid in &res.outer_deps {
            if let Some(slot) = self.active_param_max.get_mut(lid)
                && max_lvl < *slot
            {
                *slot = max_lvl;
            }
        }
        Ok(())
    }

    fn eval_children_max_action(
        &mut self,
        expr: &HirExpr,
        span: Span,
    ) -> Result<EvalLvl, SemaError> {
        let mut children = Vec::new();
        expr.visit_children(&mut |c| children.push(c));
        let mut level = OpLevel::Constant;
        let mut outer_deps = HashSet::new();
        for (idx, c) in children.into_iter().enumerate() {
            let r = self.eval(c)?;
            self.tighten_max(&r, OpLevel::Action, span, idx + 1)?;
            level = level.max(r.level);
            outer_deps.extend(r.outer_deps);
        }
        Ok(EvalLvl { level, outer_deps })
    }

    fn eval_quant_level(
        &mut self,
        binders: &[Binder],
        body: &HirExpr,
    ) -> Result<EvalLvl, SemaError> {
        let body_modal = self.modal.into_transparent();
        let mut level = OpLevel::Constant;
        let mut outer_deps = HashSet::new();
        for b in binders {
            self.modal = SemaModalKind::LockedOut;
            let r = self.eval(&b.set)?;
            self.tighten_max(&r, OpLevel::Action, b.span, 1)?;
            level = level.max(r.level);
            outer_deps.extend(r.outer_deps);
        }
        self.modal = body_modal;
        let br = self.eval(body)?;
        level = level.max(br.level);
        outer_deps.extend(br.outer_deps);
        Ok(EvalLvl { level, outer_deps })
    }

    fn eval_bool_comb(&mut self, items: &[&HirExpr], span: Span) -> Result<EvalLvl, SemaError> {
        let mut level = OpLevel::Constant;
        let mut outer_deps = HashSet::new();
        let mut has_action = false;
        let mut has_temporal = false;
        for c in items {
            let r = self.eval(c)?;
            if r.level == OpLevel::Action {
                has_action = true;
            } else if r.level == OpLevel::Temporal {
                has_temporal = true;
            }
            level = level.max(r.level);
            outer_deps.extend(r.outer_deps);
        }
        if self.check_violation && has_action && has_temporal {
            let mod_name = self
                .spec
                .module_names
                .get(usize::from(span.module.0))
                .cloned();
            return Err(SemaError::new(
                "Boolean operator has both temporal formula and action as arguments",
                Some(span),
                mod_name,
            ));
        }
        Ok(EvalLvl { level, outer_deps })
    }

    fn eval_callable_arg_param_max(
        &mut self,
        arg: &HirExpr,
    ) -> Result<Option<Vec<OpLevel>>, SemaError> {
        match arg {
            HirExpr::OpRef { op, .. } => Ok(Some(self.sigs[usize::from(op.0)].param_max.clone())),
            HirExpr::LocalVar { local, .. } => {
                Ok(self.let_sigs.get(local).map(|s| s.param_max.clone()))
            }
            HirExpr::Lambda { params, body, .. } => {
                let prev_check = self.check_violation;
                self.check_violation = false;
                for &p in params {
                    self.active_param_max.insert(p, OpLevel::Temporal);
                }
                let _ = self.eval(body)?;
                let mut pmax = Vec::with_capacity(params.len());
                for &p in params {
                    pmax.push(
                        self.active_param_max
                            .remove(&p)
                            .unwrap_or(OpLevel::Temporal),
                    );
                }
                self.check_violation = prev_check;
                Ok(Some(pmax))
            }
            _ => Ok(None),
        }
    }

    fn reset_outer_ho_entries(&mut self) -> SavedHoSnapshot {
        let outer_keys: Vec<LocalId> = self.active_ho_arg_level.keys().copied().collect();
        let mut saved = Vec::with_capacity(outer_keys.len());
        for outer_f in outer_keys {
            if let (Some(lvls), Some(deps)) = (
                self.active_ho_arg_level.get_mut(&outer_f),
                self.active_ho_arg_deps.get_mut(&outer_f),
            ) {
                let old_lvls = std::mem::replace(lvls, vec![OpLevel::Constant; lvls.len()]);
                let old_deps = std::mem::replace(deps, vec![HashSet::new(); deps.len()]);
                saved.push((outer_f, old_lvls, old_deps));
            }
        }
        saved
    }

    fn finish_outer_ho_capture(
        &mut self,
        saved: SavedHoSnapshot,
        param_idx_by_local: &HashMap<LocalId, usize>,
        new_sig: &mut LocalLevelSig,
    ) {
        for (outer_f, old_lvls, old_deps) in saved {
            let (Some(lvls), Some(deps)) = (
                self.active_ho_arg_level.get_mut(&outer_f),
                self.active_ho_arg_deps.get_mut(&outer_f),
            ) else {
                continue;
            };
            let delta_lvls = std::mem::replace(lvls, old_lvls);
            let delta_deps = std::mem::replace(deps, old_deps);
            let has_call = delta_lvls.iter().any(|&l| l > OpLevel::Constant)
                || delta_deps.iter().any(|s| !s.is_empty());
            if !has_call {
                continue;
            }
            let entry = new_sig.captured_ho_calls.entry(outer_f).or_insert_with(|| {
                vec![(OpLevel::Constant, HashSet::new(), HashSet::new()); delta_lvls.len()]
            });
            for (m, (&dlvl, ddeps)) in delta_lvls.iter().zip(delta_deps.iter()).enumerate() {
                if dlvl > entry[m].0 {
                    entry[m].0 = dlvl;
                }
                if dlvl > lvls[m] {
                    lvls[m] = dlvl;
                }
                for dep_lid in ddeps {
                    if let Some(&dp) = param_idx_by_local.get(dep_lid) {
                        entry[m].1.insert(dp);
                    } else {
                        entry[m].2.insert(*dep_lid);
                        deps[m].insert(*dep_lid);
                    }
                }
            }
        }
    }

    fn propagate_captured_ho_calls(&mut self, captured: &CapturedHoMap, arg_res: &[EvalLvl]) {
        for (outer_f, slots) in captured {
            let (Some(lvls), Some(deps)) = (
                self.active_ho_arg_level.get_mut(outer_f),
                self.active_ho_arg_deps.get_mut(outer_f),
            ) else {
                continue;
            };
            for (m, (req_lvl, local_dps, outer_lids)) in slots.iter().enumerate() {
                if m >= lvls.len() {
                    continue;
                }
                let mut eff_lvl = *req_lvl;
                let mut eff_deps = outer_lids.clone();
                for &dp in local_dps {
                    if let Some(dr) = arg_res.get(dp) {
                        eff_lvl = eff_lvl.max(dr.level);
                        eff_deps.extend(dr.outer_deps.iter().copied());
                    }
                }
                lvls[m] = lvls[m].max(eff_lvl);
                deps[m].extend(eff_deps);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_call(
        &mut self,
        base_level: OpLevel,
        base_deps: Option<HashSet<LocalId>>,
        param_weights: &[bool],
        param_max: &[OpLevel],
        ho_max_lvl: Option<&[Vec<OpLevel>]>,
        ho_deps: Option<&[Vec<HashSet<usize>>]>,
        ho_outer_deps: Option<&[Vec<HashSet<LocalId>>]>,
        captured_ho: Option<&CapturedHoMap>,
        args: &[HirExpr],
        span: Span,
    ) -> Result<EvalLvl, SemaError> {
        let mut level = base_level;
        let mut outer_deps = base_deps.unwrap_or_default();
        let mut arg_res: Vec<EvalLvl> = Vec::with_capacity(args.len());
        for (j, arg) in args.iter().enumerate() {
            let ar = self.eval(arg)?;
            if let Some(&pmax) = param_max.get(j)
                && pmax < OpLevel::Temporal
            {
                self.tighten_max(&ar, pmax, span, j + 1)?;
            }
            if param_weights.get(j).copied().unwrap_or(true) {
                level = level.max(ar.level);
                outer_deps.extend(ar.outer_deps.iter().copied());
            }
            arg_res.push(ar);
        }
        if let (Some(max_tbl), Some(dep_tbl)) = (ho_max_lvl, ho_deps) {
            for (j, slots) in max_tbl.iter().enumerate() {
                if slots.is_empty() || j >= args.len() {
                    continue;
                }
                if let HirExpr::LocalVar { local: q_lid, .. } = &args[j]
                    && self.active_ho_arg_level.contains_key(q_lid)
                {
                    let mut dep_updates: Vec<(usize, OpLevel, HashSet<LocalId>)> =
                        Vec::with_capacity(slots.len());
                    for (m, &req_lvl) in slots.iter().enumerate() {
                        let mut eff_lvl = req_lvl;
                        let mut eff_deps = HashSet::new();
                        for &dp in &dep_tbl[j][m] {
                            if let Some(dr) = arg_res.get(dp) {
                                eff_lvl = eff_lvl.max(dr.level);
                                eff_deps.extend(dr.outer_deps.iter().copied());
                            }
                        }
                        if let Some(outer_tbl) = ho_outer_deps {
                            eff_deps.extend(outer_tbl[j][m].iter().copied());
                        }
                        dep_updates.push((m, eff_lvl, eff_deps));
                    }
                    if let (Some(lvls), Some(deps)) = (
                        self.active_ho_arg_level.get_mut(q_lid),
                        self.active_ho_arg_deps.get_mut(q_lid),
                    ) {
                        for (m, eff_lvl, eff_deps) in dep_updates {
                            if m < lvls.len() {
                                lvls[m] = lvls[m].max(eff_lvl);
                                deps[m].extend(eff_deps);
                            }
                        }
                    }
                    continue;
                }
                if let Some(callee_pmax) = self.eval_callable_arg_param_max(&args[j])? {
                    for (m, &req_lvl) in slots.iter().enumerate() {
                        let Some(&max_allowed) = callee_pmax.get(m) else {
                            continue;
                        };
                        if max_allowed == OpLevel::Temporal {
                            continue;
                        }
                        if self.check_violation && req_lvl > max_allowed {
                            return Err(self.level_err(span, j + 1));
                        }
                        for &dp in &dep_tbl[j][m] {
                            if let Some(dr) = arg_res.get(dp) {
                                self.tighten_max(dr, max_allowed, span, dp + 1)?;
                            }
                        }
                        if let Some(outer_tbl) = ho_outer_deps {
                            for &outer_lid in &outer_tbl[j][m] {
                                if let Some(slot) = self.active_param_max.get_mut(&outer_lid)
                                    && max_allowed < *slot
                                {
                                    *slot = max_allowed;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(captured) = captured_ho {
            self.propagate_captured_ho_calls(captured, &arg_res);
        }
        Ok(EvalLvl { level, outer_deps })
    }

    fn eval(&mut self, expr: &HirExpr) -> Result<EvalLvl, SemaError> {
        let saved_modal = self.modal;
        if !matches!(
            expr,
            HirExpr::Not(_, _)
                | HirExpr::Always(_, _)
                | HirExpr::Eventually(_, _)
                | HirExpr::Let { .. }
                | HirExpr::OpCall { .. }
                | HirExpr::LocalVar { .. }
                | HirExpr::LocalCall { .. }
                | HirExpr::And(_, _)
                | HirExpr::Or(_, _)
                | HirExpr::Implies(_, _, _)
                | HirExpr::Iff(_, _, _)
                | HirExpr::Forall { .. }
                | HirExpr::Exists { .. }
                | HirExpr::TempForall { .. }
                | HirExpr::TempExists { .. }
                | HirExpr::If { .. }
                | HirExpr::Case { .. }
                | HirExpr::LeadsTo(_, _, _)
                | HirExpr::WhilePlus(_, _, _)
        ) {
            self.modal = SemaModalKind::LockedOut;
        }
        let res = self.eval_impl(expr);
        self.modal = saved_modal;
        res
    }

    #[allow(clippy::too_many_lines)]
    fn eval_impl(&mut self, expr: &HirExpr) -> Result<EvalLvl, SemaError> {
        match expr {
            HirExpr::Bool(_)
            | HirExpr::Int(_)
            | HirExpr::Real(_, _)
            | HirExpr::Str(_)
            | HirExpr::BuiltinSet(_)
            | HirExpr::Unbounded(_) => Ok(EvalLvl {
                level: OpLevel::Constant,
                outer_deps: HashSet::new(),
            }),
            HirExpr::StateVar { .. } => Ok(EvalLvl {
                level: OpLevel::State,
                outer_deps: HashSet::new(),
            }),
            HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => {
                let s = &self.sigs[usize::from(op.0)];
                Ok(EvalLvl {
                    level: s.body_level,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::LocalVar { local, .. } => {
                let caller_modal = self.modal;
                self.check_local_def_under_modal(*local, caller_modal)?;
                if let Some(lsig) = self.let_sigs.get(local) {
                    Ok(EvalLvl {
                        level: lsig.level,
                        outer_deps: lsig.outer_deps.clone(),
                    })
                } else if self.active_param_max.contains_key(local) {
                    let mut outer_deps = HashSet::new();
                    outer_deps.insert(*local);
                    Ok(EvalLvl {
                        level: OpLevel::Constant,
                        outer_deps,
                    })
                } else {
                    Ok(EvalLvl {
                        level: OpLevel::Constant,
                        outer_deps: HashSet::new(),
                    })
                }
            }
            HirExpr::OpCall { op, args, span } => {
                let caller_modal = self.modal;
                self.modal = SemaModalKind::LockedOut;
                let sig = &self.sigs[usize::from(op.0)];
                let res = self.combine_call(
                    sig.body_level,
                    None,
                    &sig.param_weights,
                    &sig.param_max,
                    Some(&sig.ho_arg_max_level),
                    Some(&sig.ho_arg_deps),
                    None,
                    None,
                    args,
                    *span,
                )?;
                self.modal = caller_modal;
                self.check_op_under_modal(*op, caller_modal)?;
                Ok(res)
            }
            HirExpr::LocalCall { local, args, span } => {
                let caller_modal = self.modal;
                self.modal = SemaModalKind::LockedOut;
                let res = if let Some(lsig) = self.let_sigs.get(local).cloned() {
                    self.combine_call(
                        lsig.level,
                        Some(lsig.outer_deps),
                        &lsig.param_weights,
                        &lsig.param_max,
                        Some(&lsig.ho_arg_max_level),
                        Some(&lsig.ho_arg_deps),
                        Some(&lsig.ho_arg_outer_deps),
                        Some(&lsig.captured_ho_calls),
                        args,
                        *span,
                    )?
                } else {
                    let mut base_deps = HashSet::new();
                    if self.active_param_max.contains_key(local) {
                        base_deps.insert(*local);
                    }
                    let mut max_res_lvl = OpLevel::Constant;
                    let mut slot_lvls = Vec::with_capacity(args.len());
                    let mut slot_deps = Vec::with_capacity(args.len());
                    let is_active_ho = self.active_ho_arg_level.contains_key(local);
                    for arg in args {
                        let ar = self.eval(arg)?;
                        max_res_lvl = max_res_lvl.max(ar.level);
                        if is_active_ho {
                            slot_lvls.push(ar.level);
                            slot_deps.push(ar.outer_deps.clone());
                        }
                        base_deps.extend(ar.outer_deps);
                    }
                    if let (Some(lvls), Some(deps)) = (
                        self.active_ho_arg_level.get_mut(local),
                        self.active_ho_arg_deps.get_mut(local),
                    ) {
                        for (m, (sl, sd)) in slot_lvls.into_iter().zip(slot_deps).enumerate() {
                            if m < lvls.len() {
                                lvls[m] = lvls[m].max(sl);
                                deps[m].extend(sd);
                            }
                        }
                    }
                    EvalLvl {
                        level: max_res_lvl,
                        outer_deps: base_deps,
                    }
                };
                self.modal = caller_modal;
                self.check_local_def_under_modal(*local, caller_modal)?;
                Ok(res)
            }
            HirExpr::Lambda { params, body, .. } => {
                let mut saved = Vec::with_capacity(params.len());
                for &p in params {
                    saved.push((p, self.active_param_max.insert(p, OpLevel::Temporal)));
                }
                let res = self.eval(body);
                for (p, prev) in saved {
                    if let Some(old) = prev {
                        self.active_param_max.insert(p, old);
                    } else {
                        self.active_param_max.remove(&p);
                    }
                }
                let mut res = res?;
                for p in params {
                    res.outer_deps.remove(p);
                }
                Ok(res)
            }
            HirExpr::Except {
                base,
                updates,
                span,
            } => {
                let base_res = self.eval(base)?;
                self.tighten_max(&base_res, OpLevel::Action, *span, 1)?;
                let mut level = base_res.level;
                let mut outer_deps = base_res.outer_deps.clone();
                for u in updates {
                    for step in &u.path {
                        if let ExceptStep::Index(args) = step {
                            for a in args {
                                let r = self.eval(a)?;
                                self.tighten_max(&r, OpLevel::Action, *span, 2)?;
                                level = level.max(r.level);
                                outer_deps.extend(r.outer_deps);
                            }
                        }
                    }
                    let prev_at = self.let_sigs.insert(
                        u.at_local,
                        LocalLevelSig {
                            level: base_res.level,
                            param_weights: Vec::new(),
                            param_max: Vec::new(),
                            outer_deps: base_res.outer_deps.clone(),
                            ho_arg_max_level: Vec::new(),
                            ho_arg_deps: Vec::new(),
                            ho_arg_outer_deps: Vec::new(),
                            captured_ho_calls: HashMap::new(),
                        },
                    );
                    let vres = self.eval(&u.value);
                    if let Some(old) = prev_at {
                        self.let_sigs.insert(u.at_local, old);
                    } else {
                        self.let_sigs.remove(&u.at_local);
                    }
                    let vres = vres?;
                    self.tighten_max(&vres, OpLevel::Action, *span, 3)?;
                    level = level.max(vres.level);
                    outer_deps.extend(vres.outer_deps);
                }
                Ok(EvalLvl { level, outer_deps })
            }
            HirExpr::EnabledVar { unprimed, .. } => self.eval(unprimed),
            HirExpr::EnabledScope { body, .. } => self.eval(body),
            HirExpr::Enabled(inner, span) => {
                let res = self.eval(inner)?;
                self.tighten_max(&res, OpLevel::Action, *span, 1)?;
                Ok(EvalLvl {
                    level: OpLevel::State,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::Prime(inner, span) | HirExpr::Unchanged(inner, span) => {
                let res = self.eval(inner)?;
                self.tighten_max(&res, OpLevel::State, *span, 1)?;
                Ok(EvalLvl {
                    level: OpLevel::Action,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::BoxAction { action, vars, span }
            | HirExpr::AngleAction { action, vars, span } => {
                let ares = self.eval(action)?;
                self.tighten_max(&ares, OpLevel::Action, *span, 1)?;
                let vres = self.eval(vars)?;
                self.tighten_max(&vres, OpLevel::State, *span, 2)?;
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::WeakFairness { vars, action, span }
            | HirExpr::StrongFairness { vars, action, span } => {
                let vres = self.eval(vars)?;
                self.tighten_max(&vres, OpLevel::State, *span, 1)?;
                let ares = self.eval(action)?;
                self.tighten_max(&ares, OpLevel::Action, *span, 2)?;
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::Always(a, span) => {
                let next_modal = self.modal.after_always();
                self.modal = next_modal;
                let ares = self.eval(a)?;
                if self.check_violation
                    && ares.level == OpLevel::Action
                    && !(matches!(next_modal, SemaModalKind::InEvBox)
                        && matches!(a.as_ref(), HirExpr::Let { .. }))
                {
                    return Err(self.level_err(*span, 1));
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::Eventually(a, span) => {
                let next_modal = self.modal.after_eventually();
                self.modal = next_modal;
                let ares = self.eval(a)?;
                if self.check_violation
                    && ares.level == OpLevel::Action
                    && !(matches!(next_modal, SemaModalKind::InBoxEv)
                        && matches!(a.as_ref(), HirExpr::Let { .. }))
                {
                    return Err(self.level_err(*span, 1));
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::LeadsTo(a, b, span) | HirExpr::WhilePlus(a, b, span) => {
                self.modal = SemaModalKind::ROOT;
                let ares = self.eval(a)?;
                if self.check_violation && ares.level == OpLevel::Action {
                    return Err(self.level_err(*span, 1));
                }
                self.modal = SemaModalKind::ROOT;
                let bres = self.eval(b)?;
                if self.check_violation && bres.level == OpLevel::Action {
                    return Err(self.level_err(*span, 2));
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::ActionCompose(a, b, span) => {
                let ares = self.eval(a)?;
                self.tighten_max(&ares, OpLevel::Action, *span, 1)?;
                let bres = self.eval(b)?;
                self.tighten_max(&bres, OpLevel::Action, *span, 2)?;
                Ok(EvalLvl {
                    level: OpLevel::Action,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::TempForall { vars, body, span } | HirExpr::TempExists { vars, body, span } => {
                self.modal = self.modal.into_transparent();
                let mut saved = Vec::with_capacity(vars.len());
                for &v in vars {
                    let prev = self.let_sigs.insert(
                        v,
                        LocalLevelSig {
                            level: OpLevel::State,
                            param_weights: Vec::new(),
                            param_max: Vec::new(),
                            outer_deps: HashSet::new(),
                            ho_arg_max_level: Vec::new(),
                            ho_arg_deps: Vec::new(),
                            ho_arg_outer_deps: Vec::new(),
                            captured_ho_calls: HashMap::new(),
                        },
                    );
                    saved.push((v, prev));
                }
                let bres = self.eval(body);
                for (v, prev) in saved {
                    if let Some(old) = prev {
                        self.let_sigs.insert(v, old);
                    } else {
                        self.let_sigs.remove(&v);
                    }
                }
                let bres = bres?;
                if self.check_violation && bres.level == OpLevel::Action {
                    return Err(self.level_err(*span, 1));
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::Let {
                defs, body, span, ..
            } => {
                let saved_body_modal = self.modal;
                self.modal = SemaModalKind::ROOT;
                let prev_check = self.check_violation;
                for d in defs {
                    let init_max = if self.recursive_locals.is_some_and(|s| s.contains(&d.local)) {
                        OpLevel::Action
                    } else {
                        OpLevel::Temporal
                    };
                    self.let_sigs.insert(
                        d.local,
                        LocalLevelSig {
                            level: OpLevel::Constant,
                            param_weights: vec![false; d.params.len()],
                            param_max: vec![init_max; d.params.len()],
                            outer_deps: HashSet::new(),
                            ho_arg_max_level: d
                                .params
                                .iter()
                                .map(|p| vec![OpLevel::Constant; p.arity])
                                .collect(),
                            ho_arg_deps: d
                                .params
                                .iter()
                                .map(|p| vec![HashSet::new(); p.arity])
                                .collect(),
                            ho_arg_outer_deps: d
                                .params
                                .iter()
                                .map(|p| vec![HashSet::new(); p.arity])
                                .collect(),
                            captured_ho_calls: HashMap::new(),
                        },
                    );
                }
                self.check_violation = false;
                loop {
                    let mut changed = false;
                    for d in defs {
                        let cur_sig = self.let_sigs[&d.local].clone();
                        let param_idx_by_local: HashMap<LocalId, usize> = d
                            .params
                            .iter()
                            .enumerate()
                            .map(|(j, p)| (p.local, j))
                            .collect();
                        let saved_outer_ho = self.reset_outer_ho_entries();
                        for (j, p) in d.params.iter().enumerate() {
                            self.active_param_max.insert(p.local, cur_sig.param_max[j]);
                            if p.arity > 0 {
                                self.active_ho_arg_level
                                    .insert(p.local, cur_sig.ho_arg_max_level[j].clone());
                                let deps = (0..p.arity)
                                    .map(|m| {
                                        let mut s: HashSet<LocalId> = cur_sig.ho_arg_deps[j][m]
                                            .iter()
                                            .map(|&dp| d.params[dp].local)
                                            .collect();
                                        s.extend(cur_sig.ho_arg_outer_deps[j][m].iter().copied());
                                        s
                                    })
                                    .collect();
                                self.active_ho_arg_deps.insert(p.local, deps);
                            }
                        }
                        let dr = self.eval(&d.body)?;
                        let mut new_sig = cur_sig.clone();
                        let mut deps = dr.outer_deps;
                        for (j, p) in d.params.iter().enumerate() {
                            let used = deps.remove(&p.local);
                            let pmax = self
                                .active_param_max
                                .remove(&p.local)
                                .unwrap_or(OpLevel::Temporal);
                            if used {
                                new_sig.param_weights[j] = true;
                            }
                            if pmax < new_sig.param_max[j] {
                                new_sig.param_max[j] = pmax;
                            }
                            if p.arity > 0
                                && let (Some(lvls), Some(ho_deps)) = (
                                    self.active_ho_arg_level.remove(&p.local),
                                    self.active_ho_arg_deps.remove(&p.local),
                                )
                            {
                                for m in 0..p.arity {
                                    if lvls[m] > new_sig.ho_arg_max_level[j][m] {
                                        new_sig.ho_arg_max_level[j][m] = lvls[m];
                                    }
                                    for dep_lid in &ho_deps[m] {
                                        if let Some(&dp) = param_idx_by_local.get(dep_lid) {
                                            new_sig.ho_arg_deps[j][m].insert(dp);
                                        } else {
                                            new_sig.ho_arg_outer_deps[j][m].insert(*dep_lid);
                                        }
                                    }
                                }
                            }
                        }
                        self.finish_outer_ho_capture(
                            saved_outer_ho,
                            &param_idx_by_local,
                            &mut new_sig,
                        );
                        if dr.level > new_sig.level {
                            new_sig.level = dr.level;
                        }
                        new_sig.outer_deps.extend(deps);
                        if new_sig != cur_sig {
                            self.let_sigs.insert(d.local, new_sig);
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                self.check_violation = prev_check;
                if prev_check {
                    let local_in_cycle = compute_local_defs_in_cycles(defs);
                    for d in defs {
                        self.let_defs.insert(d.local, d.clone());
                    }
                    for (idx, d) in defs.iter().enumerate() {
                        self.modal = if local_in_cycle[idx] {
                            SemaModalKind::LockedOut
                        } else {
                            SemaModalKind::ROOT
                        };
                        let cur_sig = &self.let_sigs[&d.local];
                        for (j, p) in d.params.iter().enumerate() {
                            self.active_param_max.insert(p.local, cur_sig.param_max[j]);
                            if p.arity > 0 {
                                self.active_ho_arg_level
                                    .insert(p.local, cur_sig.ho_arg_max_level[j].clone());
                                let deps = (0..p.arity)
                                    .map(|m| {
                                        let mut s: HashSet<LocalId> = cur_sig.ho_arg_deps[j][m]
                                            .iter()
                                            .map(|&dp| d.params[dp].local)
                                            .collect();
                                        s.extend(cur_sig.ho_arg_outer_deps[j][m].iter().copied());
                                        s
                                    })
                                    .collect();
                                self.active_ho_arg_deps.insert(p.local, deps);
                            }
                        }
                        let dr = self.eval(&d.body);
                        for p in &d.params {
                            self.active_param_max.remove(&p.local);
                            if p.arity > 0 {
                                self.active_ho_arg_level.remove(&p.local);
                                self.active_ho_arg_deps.remove(&p.local);
                            }
                        }
                        dr?;
                    }
                    self.modal = SemaModalKind::ROOT;
                }
                if let Some(checks) = self
                    .with_checks_by_let
                    .and_then(|m| m.get(&(self.current_op, *span)))
                {
                    for &check in checks {
                        let mut saved_let = Vec::new();
                        let mut saved_param = Vec::new();
                        let mut saved_ho_lvl = Vec::new();
                        let mut saved_ho_deps = Vec::new();
                        let orig_let_sigs: Vec<Option<LocalLevelSig>> = check
                            .outer_locals
                            .iter()
                            .map(|ol| self.let_sigs.get(ol).cloned())
                            .collect();
                        for (i, p) in check.params.iter().enumerate() {
                            if let Some(Some(lsig)) = orig_let_sigs.get(i) {
                                let mut remapped_lsig = lsig.clone();
                                remapped_lsig.outer_deps = remapped_lsig
                                    .outer_deps
                                    .into_iter()
                                    .filter_map(|outer_dep| {
                                        check
                                            .outer_locals
                                            .iter()
                                            .position(|&ol| ol == outer_dep)
                                            .map(|pos| check.params[pos].local)
                                    })
                                    .collect();
                                saved_let
                                    .push((p.local, self.let_sigs.insert(p.local, remapped_lsig)));
                            } else {
                                let pmax = if i < check.own_params_start {
                                    OpLevel::Temporal
                                } else {
                                    check.max_level
                                };
                                saved_param
                                    .push((p.local, self.active_param_max.insert(p.local, pmax)));
                                if p.arity > 0 {
                                    saved_ho_lvl.push((
                                        p.local,
                                        self.active_ho_arg_level
                                            .insert(p.local, vec![OpLevel::Constant; p.arity]),
                                    ));
                                    saved_ho_deps.push((
                                        p.local,
                                        self.active_ho_arg_deps
                                            .insert(p.local, vec![HashSet::new(); p.arity]),
                                    ));
                                }
                            }
                        }
                        let check_res = self.eval(&check.expr);
                        for (lid, prev) in saved_let.into_iter().rev() {
                            if let Some(old) = prev {
                                self.let_sigs.insert(lid, old);
                            } else {
                                self.let_sigs.remove(&lid);
                            }
                        }
                        for (lid, prev) in saved_param.into_iter().rev() {
                            if let Some(old) = prev {
                                self.active_param_max.insert(lid, old);
                            } else {
                                self.active_param_max.remove(&lid);
                            }
                        }
                        for (lid, prev) in saved_ho_lvl.into_iter().rev() {
                            if let Some(old) = prev {
                                self.active_ho_arg_level.insert(lid, old);
                            } else {
                                self.active_ho_arg_level.remove(&lid);
                            }
                        }
                        for (lid, prev) in saved_ho_deps.into_iter().rev() {
                            if let Some(old) = prev {
                                self.active_ho_arg_deps.insert(lid, old);
                            } else {
                                self.active_ho_arg_deps.remove(&lid);
                            }
                        }
                        let check_res = check_res?;
                        if check.used_in_instance && check.max_level < OpLevel::Temporal {
                            for (i, &outer_lid) in check.outer_locals.iter().enumerate() {
                                if check_res.outer_deps.contains(&check.params[i].local)
                                    && let Some(slot) = self.active_param_max.get_mut(&outer_lid)
                                    && check.max_level < *slot
                                {
                                    *slot = check.max_level;
                                }
                            }
                        }
                        if self.check_violation && check_res.level > check.max_level {
                            let sp = check.expr.span().unwrap_or(*span);
                            let mod_name = self
                                .spec
                                .module_names
                                .get(usize::from(sp.module.0))
                                .cloned();
                            let msg = if check.max_level == OpLevel::Constant {
                                "Level error in instantiating module: CONSTANT parameter must be Constant level"
                            } else {
                                "Level error in instantiating module: VARIABLE parameter must be at most State level (<= 1)"
                            };
                            return Err(SemaError::new(msg, Some(sp), mod_name));
                        }
                    }
                }
                self.modal = saved_body_modal;
                let res = self.eval(body);
                for d in defs {
                    self.let_sigs.remove(&d.local);
                    self.let_defs.remove(&d.local);
                    self.checked_local_modals.retain(|(lid, _)| *lid != d.local);
                }
                res
            }
            HirExpr::And(items, span) | HirExpr::Or(items, span) => {
                self.modal = self.modal.into_transparent();
                let refs: Vec<&HirExpr> = items.iter().collect();
                self.eval_bool_comb(&refs, *span)
            }
            HirExpr::Implies(a, b, span) => {
                let outer_modal = self.modal;
                self.modal = outer_modal.into_implies_lhs();
                let ar = self.eval(a)?;
                self.modal = outer_modal.into_transparent();
                let br = self.eval(b)?;
                let has_action = ar.level == OpLevel::Action || br.level == OpLevel::Action;
                let has_temporal = ar.level == OpLevel::Temporal || br.level == OpLevel::Temporal;
                if self.check_violation && has_action && has_temporal {
                    let mod_name = self
                        .spec
                        .module_names
                        .get(usize::from(span.module.0))
                        .cloned();
                    return Err(SemaError::new(
                        "Boolean operator has both temporal formula and action as arguments",
                        Some(*span),
                        mod_name,
                    ));
                }
                let mut outer_deps = ar.outer_deps;
                outer_deps.extend(br.outer_deps);
                Ok(EvalLvl {
                    level: ar.level.max(br.level),
                    outer_deps,
                })
            }
            HirExpr::Iff(a, b, span) => {
                self.modal = SemaModalKind::LockedOut;
                self.eval_bool_comb(&[a.as_ref(), b.as_ref()], *span)
            }
            HirExpr::Forall { binders, body, .. } | HirExpr::Exists { binders, body, .. } => {
                self.eval_quant_level(binders, body)
            }
            HirExpr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                let branch_modal = self.modal.into_transparent();
                self.modal = SemaModalKind::LockedOut;
                let cr = self.eval(cond)?;
                self.modal = branch_modal;
                let tr = self.eval(then_br)?;
                self.modal = branch_modal;
                let er = self.eval(else_br)?;
                let mut outer_deps = cr.outer_deps;
                outer_deps.extend(tr.outer_deps);
                outer_deps.extend(er.outer_deps);
                Ok(EvalLvl {
                    level: cr.level.max(tr.level).max(er.level),
                    outer_deps,
                })
            }
            HirExpr::Case { arms, other, .. } => {
                let arm_modal = self.modal.into_transparent();
                let mut level = OpLevel::Constant;
                let mut outer_deps = HashSet::new();
                for (cond, body) in arms {
                    self.modal = SemaModalKind::LockedOut;
                    let cr = self.eval(cond)?;
                    level = level.max(cr.level);
                    outer_deps.extend(cr.outer_deps);
                    self.modal = arm_modal;
                    let br = self.eval(body)?;
                    level = level.max(br.level);
                    outer_deps.extend(br.outer_deps);
                }
                if let Some(o) = other {
                    self.modal = arm_modal;
                    let or = self.eval(o)?;
                    level = level.max(or.level);
                    outer_deps.extend(or.outer_deps);
                }
                Ok(EvalLvl { level, outer_deps })
            }
            HirExpr::Not(inner, _) => {
                self.modal = self.modal.after_not();
                self.eval(inner)
            }
            HirExpr::Builtin { op, args, span }
                if !builtin_ho_slots(*op).is_empty() && args.len() >= 2 =>
            {
                let ho_slots = builtin_ho_slots(*op);
                let mut level = OpLevel::Constant;
                let mut outer_deps = HashSet::new();
                let mut arg_res = Vec::with_capacity(args.len());
                for (idx, arg) in args.iter().enumerate() {
                    let ar = self.eval(arg)?;
                    self.tighten_max(&ar, OpLevel::Action, *span, idx + 1)?;
                    level = level.max(ar.level);
                    outer_deps.extend(ar.outer_deps.iter().copied());
                    arg_res.push(ar);
                }
                let mut data_level = OpLevel::Constant;
                let mut data_deps = HashSet::new();
                for (idx, ar) in arg_res.iter().enumerate() {
                    if !ho_slots.iter().any(|&(slot, _)| slot == idx) {
                        data_level = data_level.max(ar.level);
                        data_deps.extend(ar.outer_deps.iter().copied());
                    }
                }
                for &(cb_idx, cb_arity) in ho_slots {
                    if cb_idx >= args.len() {
                        continue;
                    }
                    if let HirExpr::LocalVar { local: q_lid, .. } = &args[cb_idx]
                        && self.active_ho_arg_level.contains_key(q_lid)
                    {
                        if let (Some(lvls), Some(deps)) = (
                            self.active_ho_arg_level.get_mut(q_lid),
                            self.active_ho_arg_deps.get_mut(q_lid),
                        ) {
                            for m in 0..cb_arity.min(lvls.len()) {
                                lvls[m] = lvls[m].max(data_level);
                                deps[m].extend(data_deps.iter().copied());
                            }
                        }
                    } else if let Some(callee_pmax) =
                        self.eval_callable_arg_param_max(&args[cb_idx])?
                    {
                        for m in 0..cb_arity {
                            if let Some(&max_allowed) = callee_pmax.get(m)
                                && max_allowed < OpLevel::Temporal
                            {
                                for (idx, ar) in arg_res.iter().enumerate() {
                                    if !ho_slots.iter().any(|&(slot, _)| slot == idx) {
                                        self.tighten_max(ar, max_allowed, *span, idx + 1)?;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(EvalLvl { level, outer_deps })
            }
            HirExpr::Builtin {
                op: BuiltinOp::RTBound | BuiltinOp::RTnow,
                args,
                span,
            } => {
                let mut outer_deps = HashSet::new();
                for (idx, arg) in args.iter().enumerate() {
                    let ar = self.eval(arg)?;
                    self.tighten_max(&ar, OpLevel::Action, *span, idx + 1)?;
                    outer_deps.extend(ar.outer_deps);
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps,
                })
            }
            HirExpr::BinOp { .. }
            | HirExpr::UnaryOp { .. }
            | HirExpr::Subset(_, _)
            | HirExpr::BigUnion(_, _)
            | HirExpr::Domain(_, _)
            | HirExpr::FuncCtor { .. }
            | HirExpr::RecFunc { .. }
            | HirExpr::FuncApp { .. }
            | HirExpr::FuncSet { .. }
            | HirExpr::RecordCtor(_, _)
            | HirExpr::RecordSet(_, _)
            | HirExpr::FieldAccess { .. }
            | HirExpr::Tuple(_, _)
            | HirExpr::SetEnum(_, _)
            | HirExpr::SetFilter { .. }
            | HirExpr::SetMap { .. }
            | HirExpr::Cross(_, _)
            | HirExpr::Builtin { .. }
            | HirExpr::Choose { .. } => {
                self.eval_children_max_action(expr, expr.span().unwrap_or_default())
            }
        }
    }
}

struct HoValidator<'a> {
    spec: &'a CompiledSpec,
    local_arities: HashMap<LocalId, usize>,
    local_param_arities: HashMap<LocalId, Vec<usize>>,
}

impl<'a> HoValidator<'a> {
    fn new(spec: &'a CompiledSpec) -> Self {
        Self {
            spec,
            local_arities: HashMap::new(),
            local_param_arities: HashMap::new(),
        }
    }

    fn err(&self, message: String, span: Span) -> SemaError {
        let mod_name = self
            .spec
            .module_names
            .get(usize::from(span.module.0))
            .cloned();
        SemaError::new(message, Some(span), mod_name)
    }

    fn callable_arity(&self, expr: &HirExpr) -> Option<usize> {
        match expr {
            HirExpr::Lambda { params, .. } => Some(params.len()),
            HirExpr::OpRef { op, .. } => {
                self.spec.ops.get(usize::from(op.0)).map(|o| o.params.len())
            }
            HirExpr::LocalVar { local, .. } => {
                self.local_arities.get(local).copied().filter(|&a| a > 0)
            }
            _ => None,
        }
    }

    fn push_zero_locals(
        &mut self,
        locals: impl IntoIterator<Item = LocalId>,
    ) -> Vec<(LocalId, Option<usize>, Option<Vec<usize>>)> {
        let mut saved = Vec::new();
        for lid in locals {
            saved.push((
                lid,
                self.local_arities.insert(lid, 0),
                self.local_param_arities.remove(&lid),
            ));
        }
        saved
    }

    fn restore_locals(&mut self, saved: Vec<(LocalId, Option<usize>, Option<Vec<usize>>)>) {
        for (lid, prev_arity, prev_params) in saved.into_iter().rev() {
            if let Some(a) = prev_arity {
                self.local_arities.insert(lid, a);
            } else {
                self.local_arities.remove(&lid);
            }
            if let Some(p) = prev_params {
                self.local_param_arities.insert(lid, p);
            } else {
                self.local_param_arities.remove(&lid);
            }
        }
    }

    fn binder_locals(pat: &BinderPattern) -> Vec<LocalId> {
        fn collect(pat: &BinderPattern, out: &mut Vec<LocalId>) {
            match pat {
                BinderPattern::Single(lid) => out.push(*lid),
                BinderPattern::Tuple(lids) => out.extend_from_slice(lids),
                BinderPattern::NestedTuple(pats) => {
                    for p in pats {
                        collect(p, out);
                    }
                }
            }
        }
        let mut out = Vec::new();
        collect(pat, &mut out);
        out
    }

    fn validate_callable_slot(
        &mut self,
        op_name: &str,
        arg_one_based: usize,
        req_arity: usize,
        arg: &HirExpr,
        span: Span,
    ) -> Result<(), SemaError> {
        let got = self.callable_arity(arg);
        if got != Some(req_arity) {
            return Err(self.err(
                format!(
                    "Operator argument {arg_one_based} of '{op_name}' requires arity {req_arity}, got {}",
                    got.map_or_else(|| "arity 0".to_owned(), |a| format!("arity {a}"))
                ),
                arg.span().unwrap_or(span),
            ));
        }
        if let HirExpr::Lambda { params, body, .. } = arg {
            let saved = self.push_zero_locals(params.iter().copied());
            let res = self.validate_value(body);
            self.restore_locals(saved);
            res?;
        }
        Ok(())
    }

    fn validate_call_args(
        &mut self,
        callee_name: &str,
        req_arities: &[usize],
        args: &[HirExpr],
        span: Span,
    ) -> Result<(), SemaError> {
        for (j, (arg, &req)) in args.iter().zip(req_arities.iter()).enumerate() {
            if req > 0 {
                self.validate_callable_slot(callee_name, j + 1, req, arg, span)?;
            } else {
                self.validate_value(arg)?;
            }
        }
        for arg in args.iter().skip(req_arities.len()) {
            self.validate_value(arg)?;
        }
        Ok(())
    }

    fn validate_bound_group(
        &mut self,
        binders: &[Binder],
        body: &HirExpr,
    ) -> Result<(), SemaError> {
        let mut saved = Vec::new();
        for b in binders {
            if let Err(err) = self.validate_value(&b.set) {
                self.restore_locals(saved);
                return Err(err);
            }
            saved.extend(self.push_zero_locals(Self::binder_locals(&b.pattern)));
        }
        let res = self.validate_value(body);
        self.restore_locals(saved);
        res
    }

    fn validate_let(&mut self, defs: &[LocalOpDef], body: &HirExpr) -> Result<(), SemaError> {
        let mut saved_defs = Vec::with_capacity(defs.len());
        for d in defs {
            saved_defs.push((
                d.local,
                self.local_arities.insert(d.local, d.params.len()),
                self.local_param_arities
                    .insert(d.local, d.params.iter().map(|p| p.arity).collect()),
            ));
        }
        for d in defs {
            let mut saved_params = Vec::with_capacity(d.params.len());
            for p in &d.params {
                saved_params.push((
                    p.local,
                    self.local_arities.insert(p.local, p.arity),
                    self.local_param_arities.remove(&p.local),
                ));
            }
            let res = self.validate_value(&d.body);
            self.restore_locals(saved_params);
            if let Err(err) = res {
                self.restore_locals(saved_defs);
                return Err(err);
            }
        }
        let res = self.validate_value(body);
        self.restore_locals(saved_defs);
        res
    }

    #[allow(clippy::too_many_lines)]
    fn validate_value(&mut self, expr: &HirExpr) -> Result<(), SemaError> {
        match expr {
            HirExpr::OpRef { span, .. } | HirExpr::Lambda { span, .. } => Err(self.err(
                "Higher-order operator or LAMBDA cannot be used as a 0-ary value".to_owned(),
                *span,
            )),
            HirExpr::LocalVar { local, span }
                if self.local_arities.get(local).copied().unwrap_or(0) > 0 =>
            {
                Err(self.err(
                    "Higher-order operator parameter or local operator cannot be used as a 0-ary value"
                        .to_owned(),
                    *span,
                ))
            }
            HirExpr::OpCall { op, args, span } => {
                let callee = &self.spec.ops[usize::from(op.0)];
                let callee_name = callee.name.clone();
                let req_arities: Vec<usize> = callee.params.iter().map(|p| p.arity).collect();
                self.validate_call_args(&callee_name, &req_arities, args, *span)
            }
            HirExpr::LocalCall { local, args, span } => {
                if let Some(req_arities) = self.local_param_arities.get(local).cloned() {
                    self.validate_call_args("local operator", &req_arities, args, *span)
                } else {
                    for arg in args {
                        self.validate_value(arg)?;
                    }
                    Ok(())
                }
            }
            HirExpr::Builtin { op, args, span }
                if !builtin_ho_slots(*op).is_empty() && args.len() >= 2 =>
            {
                let ho_slots = builtin_ho_slots(*op);
                let name = builtin_op_display_name(*op);
                for (idx, arg) in args.iter().enumerate() {
                    if let Some(&(_, req)) = ho_slots.iter().find(|&&(slot, _)| slot == idx) {
                        self.validate_callable_slot(name, idx + 1, req, arg, *span)?;
                    } else {
                        self.validate_value(arg)?;
                    }
                }
                Ok(())
            }
            HirExpr::Let { defs, body, .. } => self.validate_let(defs, body),
            HirExpr::Forall { binders, body, .. }
            | HirExpr::Exists { binders, body, .. }
            | HirExpr::SetMap {
                binders,
                expr: body,
                ..
            }
            | HirExpr::FuncCtor { binders, body, .. } => self.validate_bound_group(binders, body),
            HirExpr::RecFunc {
                self_local,
                binders,
                body,
                ..
            } => {
                let saved = self.push_zero_locals([*self_local]);
                let res = self.validate_bound_group(binders, body);
                self.restore_locals(saved);
                res
            }
            HirExpr::Choose { binder, body, .. }
            | HirExpr::SetFilter {
                binder, pred: body, ..
            } => {
                self.validate_value(&binder.set)?;
                let saved = self.push_zero_locals(Self::binder_locals(&binder.pattern));
                let res = self.validate_value(body);
                self.restore_locals(saved);
                res
            }
            HirExpr::Except { base, updates, .. } => {
                self.validate_value(base)?;
                for u in updates {
                    for step in &u.path {
                        if let ExceptStep::Index(args) = step {
                            for arg in args {
                                self.validate_value(arg)?;
                            }
                        }
                    }
                    let saved = self.push_zero_locals([u.at_local]);
                    let res = self.validate_value(&u.value);
                    self.restore_locals(saved);
                    res?;
                }
                Ok(())
            }
            _ => {
                let mut children = Vec::new();
                expr.visit_children(&mut |c| children.push(c));
                for c in children {
                    self.validate_value(c)?;
                }
                Ok(())
            }
        }
    }
}

fn validate_higher_order_args(
    spec: &CompiledSpec,
    with_rhs_checks: &[WithRhsCheck],
    start_op_idx: usize,
    start_with_idx: usize,
) -> Result<(), SemaError> {
    for op in spec.ops.iter().skip(start_op_idx) {
        let OpBody::Expr(expr) = &op.body else {
            continue;
        };
        let mut validator = HoValidator::new(spec);
        for p in &op.params {
            validator.local_arities.insert(p.local, p.arity);
        }
        validator.validate_value(expr)?;
    }
    for check in with_rhs_checks.iter().skip(start_with_idx) {
        let mut validator = HoValidator::new(spec);
        for p in &check.params {
            validator.local_arities.insert(p.local, p.arity);
        }
        if check.expected_arity == 0 {
            validator.validate_value(&check.expr)?;
        } else {
            validator.validate_callable_slot(
                "INSTANCE WITH",
                1,
                check.expected_arity,
                &check.expr,
                check.expr.span().unwrap_or_default(),
            )?;
        }
    }
    for assume in &spec.assumes {
        let mut validator = HoValidator::new(spec);
        validator.validate_value(&assume.expr)?;
    }
    Ok(())
}

fn seed_op_level_ctx(ctx: &mut LevelCheckCtx<'_, '_>, op: &OpDef, sig: &OpLevelSig) {
    for (j, p) in op.params.iter().enumerate() {
        ctx.active_param_max.insert(p.local, sig.param_max[j]);
        if p.arity > 0 {
            ctx.active_ho_arg_level
                .insert(p.local, sig.ho_arg_max_level[j].clone());
            let deps = sig.ho_arg_deps[j]
                .iter()
                .map(|s| s.iter().map(|&dp| op.params[dp].local).collect())
                .collect();
            ctx.active_ho_arg_deps.insert(p.local, deps);
        }
    }
}

fn validate_with_rhs_levels(
    spec: &CompiledSpec,
    sigs: &[OpLevelSig],
    with_rhs_checks: &[WithRhsCheck],
    recursive_locals: &HashSet<LocalId>,
    start_with_idx: usize,
) -> Result<(), SemaError> {
    for check in with_rhs_checks.iter().skip(start_with_idx) {
        let mut ctx = LevelCheckCtx::new(spec, sigs, true);
        ctx.recursive_locals = Some(recursive_locals);
        for (idx, p) in check.params.iter().enumerate() {
            let max_lvl = if idx >= check.own_params_start {
                check.max_level
            } else {
                OpLevel::Temporal
            };
            ctx.active_param_max.insert(p.local, max_lvl);
            if p.arity > 0 {
                ctx.active_ho_arg_level
                    .insert(p.local, vec![OpLevel::Constant; p.arity]);
                ctx.active_ho_arg_deps
                    .insert(p.local, vec![HashSet::new(); p.arity]);
            }
        }
        let res = ctx.eval(&check.expr)?;
        if res.level > check.max_level {
            let sp = check.expr.span().unwrap_or_default();
            let mod_name = spec.module_names.get(usize::from(sp.module.0)).cloned();
            let msg = if check.max_level == OpLevel::Constant {
                "Level error in instantiating module: CONSTANT parameter must be Constant level"
            } else {
                "Level error in instantiating module: VARIABLE parameter must be at most State level (<= 1)"
            };
            return Err(SemaError::new(msg, Some(sp), mod_name));
        }
    }
    Ok(())
}

fn validate_proof_levels(
    spec: &CompiledSpec,
    sigs: &[OpLevelSig],
    proof_level_checks: &[ProofLevelCheck],
    recursive_locals: &HashSet<LocalId>,
    start_proof_idx: usize,
) -> Result<(), SemaError> {
    for check in proof_level_checks.iter().skip(start_proof_idx) {
        let mut ctx = LevelCheckCtx::new(spec, sigs, true);
        ctx.recursive_locals = Some(recursive_locals);
        for p in &check.params {
            ctx.active_param_max.insert(p.local, OpLevel::Temporal);
            if p.arity > 0 {
                ctx.active_ho_arg_level
                    .insert(p.local, vec![OpLevel::Constant; p.arity]);
                ctx.active_ho_arg_deps
                    .insert(p.local, vec![HashSet::new(); p.arity]);
            }
        }
        let mut goal_is_temporal = false;
        for g in &check.goal_exprs {
            if ctx.eval(g)?.level == OpLevel::Temporal {
                goal_is_temporal = true;
                break;
            }
        }
        for e in &check.step_exprs {
            let lvl = ctx.eval(e)?.level;
            if let Some(op_name) = match check.kind {
                ProofCheckKind::Take if lvl > OpLevel::Action => Some("$Take"),
                ProofCheckKind::Witness if lvl > OpLevel::Action => Some("$Witness"),
                ProofCheckKind::PickBound if lvl > OpLevel::Action => Some("$Pick"),
                _ => None,
            } {
                let sp = e.span().unwrap_or(check.span);
                let mod_name = spec.module_names.get(usize::from(sp.module.0)).cloned();
                return Err(SemaError::new(
                    format!(
                        "Level error in applying operator {op_name}: argument cannot be Temporal level"
                    ),
                    Some(sp),
                    mod_name,
                ));
            }
            if goal_is_temporal && lvl > OpLevel::Constant {
                let sp = e.span().unwrap_or(check.span);
                let mod_name = spec.module_names.get(usize::from(sp.module.0)).cloned();
                let msg = match check.kind {
                    ProofCheckKind::Case => "Non-constant CASE for temporal goal.",
                    ProofCheckKind::Take | ProofCheckKind::Witness | ProofCheckKind::Have => {
                        "Non-constant TAKE, WITNESS, or HAVE for temporal goal."
                    }
                    ProofCheckKind::PickBound => "Non-constant bound of temporal PICK.",
                };
                return Err(SemaError::new(msg, Some(sp), mod_name));
            }
        }
    }
    Ok(())
}

fn compute_local_defs_in_cycles(defs: &[LocalOpDef]) -> Vec<bool> {
    let n = defs.len();
    let mut in_cycle = vec![false; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, di) in defs.iter().enumerate() {
        for (j, dj) in defs.iter().enumerate() {
            if di.body.uses_local(dj.local) {
                adj[i].push(j);
            }
        }
    }
    for start in 0..n {
        let mut seen = vec![false; n];
        let mut stack = adj[start].clone();
        while let Some(cur) = stack.pop() {
            if cur == start {
                in_cycle[start] = true;
                break;
            }
            if !seen[cur] {
                seen[cur] = true;
                stack.extend_from_slice(&adj[cur]);
            }
        }
    }
    in_cycle
}

fn expr_transitively_uses_const(
    ops: &[OpDef],
    expr: &HirExpr,
    const_ids: &HashSet<ConstId>,
    visited: &mut HashSet<OpId>,
) -> bool {
    match expr {
        HirExpr::Const { cid, .. } => return const_ids.contains(cid),
        HirExpr::OpCall { op, args, .. } => {
            if visited.insert(*op)
                && let Some(OpBody::Expr(body)) = ops.get(usize::from(op.0)).map(|o| &o.body)
                && expr_transitively_uses_const(ops, body, const_ids, visited)
            {
                return true;
            }
            return args
                .iter()
                .any(|a| expr_transitively_uses_const(ops, a, const_ids, visited));
        }
        HirExpr::OpRef { op, .. } => {
            if visited.insert(*op)
                && let Some(OpBody::Expr(body)) = ops.get(usize::from(op.0)).map(|o| &o.body)
                && expr_transitively_uses_const(ops, body, const_ids, visited)
            {
                return true;
            }
            return false;
        }
        _ => {}
    }
    let mut found = false;
    expr.visit_children(&mut |c| {
        if !found && expr_transitively_uses_const(ops, c, const_ids, visited) {
            found = true;
        }
    });
    found
}

fn compute_ops_in_cycles(spec: &CompiledSpec) -> Vec<bool> {
    fn collect_op_refs(expr: &HirExpr, out: &mut Vec<usize>) {
        match expr {
            HirExpr::OpCall { op, .. } | HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
                out.push(usize::from(op.0));
            }
            _ => {}
        }
        expr.visit_children(&mut |c| collect_op_refs(c, out));
    }

    let n = spec.ops.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, op) in spec.ops.iter().enumerate() {
        if let OpBody::Expr(expr) = &op.body {
            collect_op_refs(expr, &mut adj[i]);
            adj[i].sort_unstable();
            adj[i].dedup();
        }
    }

    let mut index: usize = 0;
    let mut indices: Vec<Option<usize>> = vec![None; n];
    let mut lowlink: Vec<usize> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut in_cycle: Vec<bool> = vec![false; n];
    let mut frames: Vec<(usize, usize)> = Vec::new();

    for start_v in 0..n {
        if indices[start_v].is_some() {
            continue;
        }
        indices[start_v] = Some(index);
        lowlink[start_v] = index;
        index += 1;
        stack.push(start_v);
        on_stack[start_v] = true;
        frames.push((start_v, 0));

        while let Some(&mut (v, ref mut edge_idx)) = frames.last_mut() {
            let edges = &adj[v];
            if *edge_idx < edges.len() {
                let w = edges[*edge_idx];
                *edge_idx += 1;
                if w >= n {
                    continue;
                }
                if indices[w].is_none() {
                    indices[w] = Some(index);
                    lowlink[w] = index;
                    index += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    frames.push((w, 0));
                } else if on_stack[w]
                    && let Some(wi) = indices[w]
                    && wi < lowlink[v]
                {
                    lowlink[v] = wi;
                }
            } else {
                if Some(lowlink[v]) == indices[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    if scc.len() > 1 || adj[v].contains(&v) {
                        for u in scc {
                            in_cycle[u] = true;
                        }
                    }
                }
                frames.pop();
                if let Some(&(parent, _)) = frames.last()
                    && lowlink[v] < lowlink[parent]
                {
                    lowlink[parent] = lowlink[v];
                }
            }
        }
    }
    in_cycle
}

#[allow(clippy::too_many_lines)]
fn compute_op_level_sigs<'w>(
    spec: &CompiledSpec,
    with_rhs_checks: &'w [WithRhsCheck],
    param_level_constraints: &[(OpId, usize, OpLevel)],
    recursive_locals: &HashSet<LocalId>,
    theorem_op_ids: &HashSet<OpId>,
    start_with_idx: usize,
) -> Result<(Vec<OpLevelSig>, LetWithChecksMap<'w>), SemaError> {
    let mut sigs: Vec<OpLevelSig> = spec
        .ops
        .iter()
        .map(|op| {
            let init_max = if op.is_recursive {
                OpLevel::Action
            } else {
                OpLevel::Temporal
            };
            OpLevelSig {
                body_level: OpLevel::Constant,
                param_weights: vec![!matches!(op.body, OpBody::Expr(_)); op.params.len()],
                param_max: vec![init_max; op.params.len()],
                ho_arg_max_level: op
                    .params
                    .iter()
                    .map(|p| vec![OpLevel::Constant; p.arity])
                    .collect(),
                ho_arg_deps: op
                    .params
                    .iter()
                    .map(|p| vec![HashSet::new(); p.arity])
                    .collect(),
            }
        })
        .collect();
    for &(op_id, param_idx, max_lvl) in param_level_constraints {
        if let Some(sig) = sigs.get_mut(usize::from(op_id.0))
            && let Some(slot) = sig.param_max.get_mut(param_idx)
            && max_lvl < *slot
        {
            *slot = max_lvl;
        }
    }

    let mut with_checks_by_let: LetWithChecksMap<'w> = HashMap::new();
    for check in with_rhs_checks.iter().skip(start_with_idx) {
        if let Some(lspan) = check.let_span {
            with_checks_by_let
                .entry((check.owner_op, lspan))
                .or_default()
                .push(check);
        }
    }

    loop {
        let mut changed = false;
        let snapshot = sigs.clone();
        for (idx, op) in spec.ops.iter().enumerate() {
            let OpBody::Expr(expr) = &op.body else {
                continue;
            };
            let mut ctx = LevelCheckCtx::new(spec, &snapshot, false);
            ctx.with_checks_by_let = Some(&with_checks_by_let);
            ctx.recursive_locals = Some(recursive_locals);
            ctx.current_op = Some(op.id);
            seed_op_level_ctx(&mut ctx, op, &snapshot[idx]);
            let param_idx_by_local: HashMap<LocalId, usize> = op
                .params
                .iter()
                .enumerate()
                .map(|(j, p)| (p.local, j))
                .collect();
            let res = ctx.eval(expr)?;
            let mut next_sig = sigs[idx].clone();
            if res.level > next_sig.body_level {
                next_sig.body_level = res.level;
            }
            if next_sig.body_level == OpLevel::Temporal && theorem_op_ids.contains(&op.id) {
                let extra_n = usize::from(op.inst_extra_params).min(op.params.len());
                for slot in &mut next_sig.param_max[..extra_n] {
                    *slot = (*slot).min(OpLevel::Constant);
                }
            }
            for (j, p) in op.params.iter().enumerate() {
                if res.outer_deps.contains(&p.local) {
                    next_sig.param_weights[j] = true;
                }
                if let Some(&pmax) = ctx.active_param_max.get(&p.local)
                    && pmax < next_sig.param_max[j]
                {
                    next_sig.param_max[j] = pmax;
                }
                if p.arity > 0
                    && let (Some(lvls), Some(deps)) = (
                        ctx.active_ho_arg_level.get(&p.local),
                        ctx.active_ho_arg_deps.get(&p.local),
                    )
                {
                    for m in 0..p.arity {
                        if lvls[m] > next_sig.ho_arg_max_level[j][m] {
                            next_sig.ho_arg_max_level[j][m] = lvls[m];
                        }
                        for dep_lid in &deps[m] {
                            if let Some(&dp) = param_idx_by_local.get(dep_lid) {
                                next_sig.ho_arg_deps[j][m].insert(dp);
                            }
                        }
                    }
                }
            }
            if next_sig != sigs[idx] {
                sigs[idx] = next_sig;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok((sigs, with_checks_by_let))
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn validate_prime_and_unchanged_levels(
    spec: &CompiledSpec,
    with_rhs_checks: &[WithRhsCheck],
    proof_level_checks: &[ProofLevelCheck],
    param_level_constraints: &[(OpId, usize, OpLevel)],
    recursive_locals: &HashSet<LocalId>,
    theorem_op_ids: &HashSet<OpId>,
    start_op_idx: usize,
    start_with_idx: usize,
    start_proof_idx: usize,
) -> Result<(), SemaError> {
    let (sigs, with_checks_by_let) = compute_op_level_sigs(
        spec,
        with_rhs_checks,
        param_level_constraints,
        recursive_locals,
        theorem_op_ids,
        start_with_idx,
    )?;

    let op_in_cycle = compute_ops_in_cycles(spec);
    let mut checked_op_modals: HashSet<(OpId, SemaModalKind)> = HashSet::new();
    for (idx, op) in spec.ops.iter().enumerate().skip(start_op_idx) {
        let OpBody::Expr(expr) = &op.body else {
            continue;
        };
        let init_modal = if op.is_recursive || op_in_cycle[idx] {
            SemaModalKind::LockedOut
        } else {
            SemaModalKind::ROOT
        };
        checked_op_modals.insert((op.id, init_modal));
        let mut ctx = LevelCheckCtx::new(spec, &sigs, true);
        ctx.with_checks_by_let = Some(&with_checks_by_let);
        ctx.recursive_locals = Some(recursive_locals);
        ctx.current_op = Some(op.id);
        ctx.modal = init_modal;
        ctx.checked_op_modals = Some(&mut checked_op_modals);
        seed_op_level_ctx(&mut ctx, op, &sigs[idx]);
        let _ = ctx.eval(expr)?;
    }
    validate_with_rhs_levels(
        spec,
        &sigs,
        with_rhs_checks,
        recursive_locals,
        start_with_idx,
    )?;
    validate_proof_levels(
        spec,
        &sigs,
        proof_level_checks,
        recursive_locals,
        start_proof_idx,
    )?;
    for assume in &spec.assumes {
        let mut ctx = LevelCheckCtx::new(spec, &sigs, true);
        ctx.with_checks_by_let = Some(&with_checks_by_let);
        ctx.recursive_locals = Some(recursive_locals);
        let res = ctx.eval(&assume.expr)?;
        if res.level > OpLevel::Constant {
            let mod_name = spec
                .module_names
                .get(usize::from(assume.span.module.0))
                .cloned();
            return Err(SemaError::new(
                "Level error: assumptions must be level 0 (Constant)",
                Some(assume.span),
                mod_name,
            ));
        }
    }
    Ok(())
}

/// Compiles an already-parsed [`LoadedModuleGraph`] into a [`CompiledSpec`].
///
/// # Errors
///
/// Returns [`SemaError`] on semantic resolution, arity, or `INSTANCE` errors.
pub fn compile_module_graph(
    graph: &LoadedModuleGraph,
    extern_modules: &[&str],
) -> Result<CompiledSpec, SemaError> {
    let compiler = Compiler::new(graph, extern_modules);
    compiler.compile()
}

/// Parses an external `.tla` file (such as `TraceData.tla`) into an AST [`Module`].
///
/// # Errors
///
/// Returns [`SemaError`] if reading or parsing fails.
pub fn load_extern_module_ast(path: &Path) -> Result<Module, SemaError> {
    let src = std::fs::read_to_string(path).map_err(|e| {
        SemaError::new(
            format!("Cannot read external module {}: {e}", path.display()),
            None,
            None,
        )
    })?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ExternModule");
    parse_extern_module_ast(&src, name)
}

/// Parses external `.tla` source text into an AST [`Module`].
///
/// # Errors
///
/// Returns [`SemaError`] if lexing or parsing fails.
pub fn parse_extern_module_ast(src: &str, module_name: &str) -> Result<Module, SemaError> {
    parse_module(src, ModuleId(0)).map_err(|e| {
        SemaError::new(
            format!("In external module {module_name}: {e}"),
            None,
            Some(module_name.to_owned()),
        )
    })
}

/// Parses and lowers an external `.tla` file (such as `TraceData.tla`) against
/// `root_spec` and `intern`, returning `(name, HirExpr)` pairs for all 0-ary
/// definitions in the external module.
///
/// # Errors
///
/// Returns [`SemaError`] if reading, parsing, or lowering fails.
pub fn lower_extern_module_file(
    path: &Path,
    root_spec: &CompiledSpec,
    intern: &InternTable,
) -> Result<Vec<(String, HirExpr)>, SemaError> {
    let empty_work_dir = path.parent().unwrap_or_else(|| Path::new("."));
    lower_extern_module_file_with_modules(path, &[], empty_work_dir, root_spec, intern)
}

/// Parses and lowers an external `.tla` file against `root_spec` and `intern`,
/// resolving any transitive user `EXTENDS` modules via `extra_modules`, the
/// external module's directory, and `work_dir`.
///
/// # Errors
///
/// Returns [`SemaError`] if reading, parsing, or lowering fails.
pub fn lower_extern_module_file_with_modules(
    path: &Path,
    extra_modules: &[PathBuf],
    work_dir: &Path,
    root_spec: &CompiledSpec,
    intern: &InternTable,
) -> Result<Vec<(String, HirExpr)>, SemaError> {
    let src = std::fs::read_to_string(path).map_err(|e| {
        SemaError::new(
            format!("Cannot read external module {}: {e}", path.display()),
            None,
            None,
        )
    })?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ExternModule");
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        search_dirs.push(parent.to_path_buf());
    }
    if !work_dir.as_os_str().is_empty() && !search_dirs.iter().any(|d| d == work_dir) {
        search_dirs.push(work_dir.to_path_buf());
    }
    lower_extern_module_with_loader(&src, name, root_spec, intern, &mut |ext_name, _parent| {
        let Some(dep_path) = resolve_extern_extend_path(ext_name, extra_modules, &search_dirs)
        else {
            return Ok(None);
        };
        if let Some(dep_parent) = dep_path.parent().filter(|p| !p.as_os_str().is_empty())
            && !search_dirs.iter().any(|d| d == dep_parent)
        {
            search_dirs.push(dep_parent.to_path_buf());
        }
        let dep_src = std::fs::read_to_string(&dep_path).map_err(|e| {
            SemaError::new(
                format!("Cannot read external module {}: {e}", dep_path.display()),
                None,
                None,
            )
        })?;
        Ok(Some((ext_name.to_owned(), dep_src)))
    })
}

fn resolve_extern_extend_path(
    ext_name: &str,
    extra_modules: &[PathBuf],
    search_dirs: &[PathBuf],
) -> Option<PathBuf> {
    let target_name = format!("{ext_name}.tla");
    for path in extra_modules {
        let matches_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|f| f == target_name || f == ext_name);
        if matches_name {
            if path.is_file() {
                return Some(path.clone());
            }
            let with_ext = path.with_extension("tla");
            if with_ext.is_file() {
                return Some(with_ext);
            }
        }
    }
    for dir in search_dirs {
        let candidate = dir.join(&target_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn collect_extern_extends<F>(
    cur_name: &str,
    cur_ast: &Module,
    root_spec: &CompiledSpec,
    visiting: &mut HashSet<String>,
    visited: &mut HashSet<String>,
    std_mods: &mut Vec<String>,
    dep_asts: &mut Vec<(String, Module)>,
    resolve_mod: &mut F,
) -> Result<(), SemaError>
where
    F: FnMut(&str, &str) -> Result<Option<(String, String)>, SemaError>,
{
    for ext in &cur_ast.extends {
        if visiting.contains(ext) {
            return Err(SemaError::new(
                format!("Circular module dependency involving '{ext}'"),
                Some(cur_ast.span),
                Some(cur_name.to_owned()),
            ));
        }
        if is_standard_module(ext) {
            if !root_spec.module_names.iter().any(|m| m == ext)
                && !std_mods.iter().any(|m| m == ext)
            {
                std_mods.push(ext.clone());
            }
            continue;
        }
        if visited.contains(ext) {
            continue;
        }
        let Some((dep_name, dep_src)) = resolve_mod(ext, cur_name)? else {
            if root_spec.module_names.iter().any(|m| m == ext) {
                continue;
            }
            return Err(SemaError::new(
                format!("Cannot find source file for module {ext} imported in module {cur_name}."),
                Some(cur_ast.span),
                Some(cur_name.to_owned()),
            ));
        };
        let dep_ast = parse_extern_module_ast(&dep_src, &dep_name)?;
        visiting.insert(ext.clone());
        collect_extern_extends(
            &dep_name,
            &dep_ast,
            root_spec,
            visiting,
            visited,
            std_mods,
            dep_asts,
            resolve_mod,
        )?;
        visiting.remove(ext);
        visited.insert(ext.clone());
        dep_asts.push((dep_name, dep_ast));
    }
    Ok(())
}

/// Parses and lowers external `.tla` source text against `root_spec` and `intern`.
///
/// Any string literals and record field names in the external module are interned
/// into `intern`.
///
/// # Errors
///
/// Returns [`SemaError`] if lexing, parsing, or lowering fails.
pub fn lower_extern_module(
    src: &str,
    module_name: &str,
    root_spec: &CompiledSpec,
    intern: &InternTable,
) -> Result<Vec<(String, HirExpr)>, SemaError> {
    lower_extern_module_with_loader(src, module_name, root_spec, intern, &mut |_, _| Ok(None))
}

#[allow(clippy::too_many_lines)]
fn lower_extern_module_with_loader<F>(
    src: &str,
    module_name: &str,
    root_spec: &CompiledSpec,
    intern: &InternTable,
    resolve_mod: &mut F,
) -> Result<Vec<(String, HirExpr)>, SemaError>
where
    F: FnMut(&str, &str) -> Result<Option<(String, String)>, SemaError>,
{
    let ast = parse_extern_module_ast(src, module_name)?;
    let mut visiting = HashSet::from([module_name.to_owned()]);
    let mut visited = HashSet::new();
    let mut std_mods = Vec::new();
    let mut dep_asts = Vec::new();
    collect_extern_extends(
        module_name,
        &ast,
        root_spec,
        &mut visiting,
        &mut visited,
        &mut std_mods,
        &mut dep_asts,
        resolve_mod,
    )?;

    let empty_graph = LoadedModuleGraph {
        root_module: module_name.to_owned(),
        module_names: vec![module_name.to_owned()],
        modules: HashMap::new(),
        sources: HashMap::new(),
        topo_extends: Vec::new(),
    };
    let mut compiler = Compiler::new(&empty_graph, &[]);
    compiler.intern = InternTable::from_seeded(
        &intern
            .all_strings()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        &intern
            .all_atoms()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
    );

    let mut scope = ModuleScope::new(module_name, ModuleId(0));
    for ext in &std_mods {
        scope.add_standard_module(ext);
    }
    for v in &root_spec.vars {
        scope.symbols.insert(v.name.clone(), Sym::Var(v.id));
    }
    for c in &root_spec.constants {
        let arity = root_spec.op(c.op_id).params.len();
        scope
            .symbols
            .insert(c.name.clone(), Sym::Const(c.id, c.op_id, arity));
    }
    for op in &root_spec.ops {
        if !matches!(op.body, OpBody::Extern(_)) && op.overridable {
            scope
                .symbols
                .insert(op.name.clone(), Sym::Op(op.id, op.params.len()));
        }
    }

    let root_referenced_externs: HashSet<&str> = root_spec
        .extern_modules
        .iter()
        .filter(|m| m.module_name == module_name)
        .flat_map(|m| m.symbols.iter().map(|(_, _, sym)| sym.as_str()))
        .collect();

    let mut all_local_defs: Vec<LocalOpDef> = Vec::new();
    let mut exported_locals: Vec<(String, LocalId, usize)> = Vec::new();
    let mut local_func_arity: HashMap<LocalId, usize> = HashMap::new();
    let mut has_recursive = false;
    let mut out = Vec::new();
    let mut next_local: u16 = 0;

    let modules_in_order = dep_asts
        .into_iter()
        .map(|(n, a)| (n, a, false))
        .chain(std::iter::once((module_name.to_owned(), ast, true)));

    for (cur_mod_name, cur_ast, is_root_extern) in modules_in_order {
        let mut mod_visible = exported_locals.clone();
        let mut rec_pending: HashMap<String, (LocalId, usize)> = HashMap::new();

        for item in &cur_ast.items {
            match item {
                ModuleItem::Recursive(decls, _) => {
                    has_recursive = true;
                    for r in decls {
                        let lid = LocalId(next_local);
                        next_local = next_local.checked_add(1).ok_or_else(|| {
                            SemaError::new("Local id overflow in extern module", Some(r.span), None)
                        })?;
                        rec_pending.insert(r.name.clone(), (lid, r.arity));
                    }
                }
                ModuleItem::OpDef(def) => {
                    check_unique_names(
                        def.params.iter().map(|p| (p.name.as_str(), p.span)),
                        "parameter",
                        &cur_mod_name,
                    )?;
                    let (lid, is_rec) = if let Some((existing_id, expected_arity)) =
                        rec_pending.remove(&def.name)
                    {
                        if expected_arity != def.params.len() {
                            return Err(SemaError::new(
                                format!(
                                    "RECURSIVE arity mismatch in external module {cur_mod_name} for '{}': expected {expected_arity}, found {}",
                                    def.name,
                                    def.params.len()
                                ),
                                Some(def.span),
                                Some(cur_mod_name.clone()),
                            ));
                        }
                        (existing_id, true)
                    } else {
                        let id = LocalId(next_local);
                        next_local = next_local.checked_add(1).ok_or_else(|| {
                            SemaError::new(
                                "Local id overflow in extern module",
                                Some(def.span),
                                None,
                            )
                        })?;
                        (id, false)
                    };

                    let mut expr_ctx = ExprLowerer::new(&mut compiler, &scope);
                    expr_ctx.next_local = next_local;
                    expr_ctx.local_func_def_arity.clone_from(&local_func_arity);
                    for (lname, l_id, l_arity) in &mod_visible {
                        expr_ctx.push_local(lname.clone(), *l_id, *l_arity);
                    }
                    for (rname, &(rlid, rarity)) in &rec_pending {
                        expr_ctx.push_local(rname.clone(), rlid, rarity);
                    }
                    if is_rec {
                        expr_ctx.push_local(def.name.clone(), lid, def.params.len());
                    }
                    expr_ctx.push_scope();
                    let mut params = Vec::with_capacity(def.params.len());
                    for p in &def.params {
                        let plid = expr_ctx.alloc_local();
                        expr_ctx.push_local(p.name.clone(), plid, p.arity);
                        params.push(OpParam {
                            local: plid,
                            name: p.name.clone(),
                            arity: p.arity,
                        });
                    }
                    let hir = expr_ctx.lower_expr(&def.body)?;
                    expr_ctx.pop_scope();
                    next_local = expr_ctx.next_local;

                    let is_zero_ary = def.params.is_empty();
                    let prev_defs = all_local_defs.clone();
                    all_local_defs.push(LocalOpDef {
                        local: lid,
                        name: def.name.clone(),
                        params,
                        body: hir.clone(),
                        span: def.span,
                    });
                    mod_visible.push((def.name.clone(), lid, def.params.len()));
                    if !def.is_local {
                        exported_locals.push((def.name.clone(), lid, def.params.len()));
                    }
                    let should_emit = is_root_extern
                        || (!def.is_local && root_referenced_externs.contains(def.name.as_str()));
                    if is_zero_ary && should_emit {
                        let wrapped = if is_rec {
                            let defs = order_let_recursive_defs(all_local_defs.clone());
                            HirExpr::Let {
                                defs,
                                body: Box::new(HirExpr::LocalVar {
                                    local: lid,
                                    span: def.span,
                                }),
                                inst_seqs: Vec::new(),
                                span: def.span,
                            }
                        } else if prev_defs.is_empty() {
                            hir
                        } else {
                            let defs = if has_recursive {
                                order_let_recursive_defs(prev_defs)
                            } else {
                                prev_defs
                            };
                            HirExpr::Let {
                                defs,
                                body: Box::new(hir),
                                inst_seqs: Vec::new(),
                                span: def.span,
                            }
                        };
                        out.push((def.name.clone(), wrapped));
                    }
                }
                ModuleItem::FuncDef(fdef) => {
                    let (lid, is_rec) = if let Some((existing_id, expected_arity)) =
                        rec_pending.remove(&fdef.name)
                    {
                        if expected_arity != 0 {
                            return Err(SemaError::new(
                                format!(
                                    "RECURSIVE arity mismatch in external module {cur_mod_name} for '{}': expected {expected_arity}, found 0",
                                    fdef.name
                                ),
                                Some(fdef.span),
                                Some(cur_mod_name.clone()),
                            ));
                        }
                        (existing_id, true)
                    } else {
                        let id = LocalId(next_local);
                        next_local = next_local.checked_add(1).ok_or_else(|| {
                            SemaError::new(
                                "Local id overflow in extern module",
                                Some(fdef.span),
                                None,
                            )
                        })?;
                        (id, false)
                    };

                    let mut expr_ctx = ExprLowerer::new(&mut compiler, &scope);
                    expr_ctx.next_local = next_local;
                    expr_ctx.local_func_def_arity.clone_from(&local_func_arity);
                    for (lname, l_id, l_arity) in &mod_visible {
                        expr_ctx.push_local(lname.clone(), *l_id, *l_arity);
                    }
                    for (rname, &(rlid, rarity)) in &rec_pending {
                        expr_ctx.push_local(rname.clone(), rlid, rarity);
                    }
                    let def_body = expr_ctx.lower_func_def_body(
                        &fdef.name,
                        &fdef.binders,
                        &fdef.body,
                        fdef.span,
                        is_rec,
                    )?;
                    next_local = expr_ctx.next_local;

                    let prev_defs = all_local_defs.clone();
                    local_func_arity.insert(lid, fdef.binders.len());
                    all_local_defs.push(LocalOpDef {
                        local: lid,
                        name: fdef.name.clone(),
                        params: Vec::new(),
                        body: def_body.clone(),
                        span: fdef.span,
                    });
                    mod_visible.push((fdef.name.clone(), lid, 0));
                    if !fdef.is_local {
                        exported_locals.push((fdef.name.clone(), lid, 0));
                    }
                    let should_emit = is_root_extern
                        || (!fdef.is_local && root_referenced_externs.contains(fdef.name.as_str()));
                    if should_emit {
                        let wrapped = if prev_defs.is_empty() {
                            def_body
                        } else {
                            let defs = if has_recursive {
                                order_let_recursive_defs(prev_defs)
                            } else {
                                prev_defs
                            };
                            HirExpr::Let {
                                defs,
                                body: Box::new(def_body),
                                inst_seqs: Vec::new(),
                                span: fdef.span,
                            }
                        };
                        out.push((fdef.name.clone(), wrapped));
                    }
                }
                _ => {}
            }
        }
        if let Some((missing, _)) = rec_pending.into_iter().next() {
            return Err(SemaError::new(
                format!(
                    "RECURSIVE operator '{missing}' in external module {cur_mod_name} has no definition"
                ),
                None,
                Some(cur_mod_name),
            ));
        }
    }

    // Sync newly interned strings and atoms back into caller's InternTable.
    for s in compiler.intern.all_strings() {
        let _ = intern.intern_str(&s);
    }
    for a in compiler.intern.all_atoms() {
        let _ = intern.intern_atom(&a);
    }

    Ok(out)
}

fn push_instance_param_slice(
    params: &[(String, LocalId, usize)],
    own_start: usize,
    sub: &mut ExprLowerer<'_, '_>,
) {
    let own_start = own_start.min(params.len());
    for (pname, pid, parity) in params {
        sub.instance_param_locals
            .push((pname.clone(), *pid, *parity));
    }
    for (pname, pid, parity) in &params[own_start..] {
        sub.push_local(pname.clone(), *pid, *parity);
    }
}

fn order_let_recursive_defs(defs: Vec<LocalOpDef>) -> Vec<LocalOpDef> {
    let n = defs.len();
    if n < 2 {
        return defs;
    }
    let mut adj = vec![Vec::new(); n];
    for (u, def_u) in defs.iter().enumerate() {
        for (v, def_v) in defs.iter().enumerate() {
            if u != v
                && !def_u.params.iter().any(|p| p.local == def_v.local)
                && def_u.body.uses_local(def_v.local)
            {
                adj[u].push(v);
            }
        }
    }
    let mut index: usize = 0;
    let mut indices = vec![0usize; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut frames: Vec<(usize, usize)> = Vec::new();

    for start_v in 0..n {
        if indices[start_v] != 0 {
            continue;
        }
        index += 1;
        indices[start_v] = index;
        lowlink[start_v] = index;
        stack.push(start_v);
        on_stack[start_v] = true;
        frames.push((start_v, 0));

        while let Some(&mut (v, ref mut edge_idx)) = frames.last_mut() {
            let edges = &adj[v];
            if *edge_idx < edges.len() {
                let w = edges[*edge_idx];
                *edge_idx += 1;
                if indices[w] == 0 {
                    index += 1;
                    indices[w] = index;
                    lowlink[w] = index;
                    stack.push(w);
                    on_stack[w] = true;
                    frames.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w]);
                }
            } else {
                if lowlink[v] == indices[v] {
                    let mut scc = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(scc);
                }
                frames.pop();
                if let Some(&(parent, _)) = frames.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
            }
        }
    }
    let mut opt_defs: Vec<Option<LocalOpDef>> = defs.into_iter().map(Some).collect();
    let mut ordered = Vec::with_capacity(n);
    for mut scc in sccs {
        scc.sort_unstable();
        for &idx in &scc {
            if opt_defs[idx].as_ref().is_some_and(|d| !d.params.is_empty()) {
                ordered.push(opt_defs[idx].take().expect("taken once"));
            }
        }
        for idx in scc {
            if let Some(d) = opt_defs[idx].take() {
                ordered.push(d);
            }
        }
    }
    ordered
}

fn wrap_with_let_defs(defs: Vec<LocalOpDef>, items: Vec<HirExpr>, span: Span) -> Vec<HirExpr> {
    if defs.is_empty() {
        return items;
    }
    if items.is_empty() {
        return vec![HirExpr::Let {
            defs,
            body: Box::new(HirExpr::Bool(true)),
            inst_seqs: Vec::new(),
            span,
        }];
    }
    items
        .into_iter()
        .map(|item| HirExpr::Let {
            defs: defs.clone(),
            body: Box::new(item),
            inst_seqs: Vec::new(),
            span,
        })
        .collect()
}

fn wrap_proof_checks_with_let_defs(
    defs: &[LocalOpDef],
    mut checks: Vec<ProofLevelCheck>,
    span: Span,
) -> Vec<ProofLevelCheck> {
    if defs.is_empty() || checks.is_empty() {
        return checks;
    }
    for check in &mut checks {
        check.goal_exprs = check
            .goal_exprs
            .drain(..)
            .map(|g| HirExpr::Let {
                defs: defs.to_vec(),
                body: Box::new(g),
                inst_seqs: Vec::new(),
                span,
            })
            .collect();
        check.step_exprs = check
            .step_exprs
            .drain(..)
            .map(|e| HirExpr::Let {
                defs: defs.to_vec(),
                body: Box::new(e),
                inst_seqs: Vec::new(),
                span,
            })
            .collect();
    }
    checks
}

fn unwrap_expr_parens(mut expr: &Expr) -> &Expr {
    while let Expr::Paren(inner, _) = expr {
        expr = inner;
    }
    expr
}
