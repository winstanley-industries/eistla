//! Semantic analysis, standard-module resolution, `INSTANCE WITH` substitution,
//! `extern_modules`, fixed-point `OpLevel` inference, and HIR lowering.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use eistla_ir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, BuiltinSet, CompiledSpec, ConstDecl,
    ConstId, ExceptStep, ExceptUpdate, ExternId, ExternModuleDecl, HirExpr, InternTable, LocalId,
    LocalOpDef, ModuleId, OpBody, OpDef, OpId, OpLevel, OpParam, Span, UnaryOp, VarDecl, VarId,
    expr_level,
};
use eistla_syntax::ast::{
    BinOpAst, BinderAst, BinderPatAst, ExceptStepAst, Expr, InstanceDeclAst, LetDefAst, Module,
    ModuleItem, OpDefAst, OpParamAst, UnaryOpAst,
};
use eistla_syntax::parse_module;

use crate::SemaError;
use crate::loader::{LoadedModuleGraph, is_standard_module};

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
    SubstExpr(Box<(Expr, ModuleScopeSnapshot, usize, usize, usize)>),
    SubstOp(OpId, usize),
    Builtin(BuiltinOp, usize),
    BuiltinSet(BuiltinSet),
    BooleanSet,
}

impl Sym {
    const fn arity(&self) -> usize {
        match self {
            Self::Var(_) | Self::BuiltinSet(_) | Self::BooleanSet => 0,
            Self::Const(_, _, a) | Self::Op(_, a) | Self::SubstOp(_, a) | Self::Builtin(_, a) => *a,
            Self::InstOp { declared_arity, .. } => *declared_arity,
            Self::SubstExpr(boxed) => boxed.4,
        }
    }
}

struct InstanceBuildState<'a> {
    target_name: &'a str,
    full_prefix: Option<&'a str>,
    has_prefix: bool,
    extra_params: &'a [OpParamAst],
    own_params_start: usize,
    explicit_subs: &'a HashMap<String, (Expr, ModuleScopeSnapshot)>,
    matched_subs: HashSet<String>,
    parent_snap: &'a ModuleScopeSnapshot,
    per_mod_exports: HashMap<String, ModuleExports>,
    exported_ops: HashMap<String, (OpId, usize)>,
    exported_sub_insts: HashMap<String, InstInfo>,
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct InstInfo {
    inst_params_len: usize,
    outer_implicit_params: usize,
    ops: HashMap<String, (OpId, usize)>,
    sub_instances: HashMap<String, InstInfo>,
}

#[derive(Clone, Debug, Default)]
struct ModuleScopeSnapshot {
    symbols: HashMap<String, Sym>,
    instances: HashMap<String, InstInfo>,
    std_mods: HashSet<String>,
    extern_indices: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
struct ModuleExports {
    symbols: HashMap<String, Sym>,
    instances: HashMap<String, InstInfo>,
    std_mods: HashSet<String>,
    extern_indices: Vec<usize>,
    ops: HashMap<String, (OpId, usize)>,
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
    with_rhs_checks: Vec<(Vec<OpParam>, usize, HirExpr)>,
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
        }
    }

    fn compile(mut self) -> Result<CompiledSpec, SemaError> {
        let topo = self.graph.topo_extends.clone();
        for mod_name in topo {
            self.compile_top_module(&mod_name)?;
        }

        let default_init = self.find_zero_ary_op("Init");
        let default_next = self.find_zero_ary_op("Next");
        let default_spec = self.find_zero_ary_op("Spec");
        let with_rhs_checks = self.with_rhs_checks;

        let mut spec = CompiledSpec {
            root_module: self.graph.root_module.clone(),
            module_names: self.graph.module_names.clone(),
            strings: self.intern.all_strings(),
            vars: self.vars,
            constants: self.constants,
            declared_atoms: Vec::new(),
            ops: self.ops,
            assumes: self.assumes,
            extern_modules: self.extern_modules,
            default_init,
            default_next,
            default_spec,
        };
        compute_fixed_point_levels(&mut spec);
        validate_higher_order_args(&spec, &with_rhs_checks)?;
        validate_prime_and_unchanged_levels(&spec, &with_rhs_checks)?;
        Ok(spec)
    }

    fn find_zero_ary_op(&self, name: &str) -> Option<OpId> {
        self.ops
            .iter()
            .find(|o| o.name == name && o.params.is_empty())
            .map(|o| o.id)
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
        let (mod_id, ast) = self.graph.modules[mod_name].clone();
        let mut scope = ModuleScope::new(mod_name, mod_id);

        for ext in &ast.extends {
            self.import_extends_into_scope(ext, &mut scope, true)?;
        }

        let mut recursive_pending: HashMap<String, (OpId, usize)> = HashMap::new();
        for item in &ast.items {
            self.lower_top_item(&ast, item, &mut scope, &mut recursive_pending)?;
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
                instances: scope.exported_instances,
                std_mods: scope.std_mods,
                extern_indices: scope.extern_indices,
                ops: HashMap::new(),
            },
        );
        Ok(())
    }

    fn import_extends_into_scope(
        &self,
        ext: &str,
        scope: &mut ModuleScope,
        export_inherited: bool,
    ) -> Result<(), SemaError> {
        if is_standard_module(ext) {
            scope.add_standard_module(ext);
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
                    expr,
                    span,
                });
            }
            ModuleItem::OpDef(def) => {
                self.lower_op_def(def, None, &[], scope, recursive_pending, !def.is_local)?;
            }
            ModuleItem::Instance(inst) => {
                let _ = self.lower_instance_decl(inst, scope, None, &[])?;
            }
        }
        Ok(())
    }

    fn lower_op_def(
        &mut self,
        def: &OpDefAst,
        name_prefix: Option<&str>,
        extra_params: &[OpParamAst],
        scope: &mut ModuleScope,
        recursive_pending: &mut HashMap<String, (OpId, usize)>,
        export: bool,
    ) -> Result<(), SemaError> {
        check_unique_names(
            def.params.iter().map(|p| (p.name.as_str(), p.span)),
            "parameter",
            &scope.mod_name,
        )?;
        let mut combined_params = Vec::with_capacity(extra_params.len() + def.params.len());
        combined_params.extend_from_slice(extra_params);
        combined_params.extend_from_slice(&def.params);
        let full_name = match (name_prefix, def.is_local) {
            (Some(prefix), _) => format!("{prefix}!{}", def.name),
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
            let overridable = !def.is_local && name_prefix.is_none();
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

        let slot = &mut self.ops[usize::from(op_id.0)];
        slot.name = full_name;
        slot.params = hir_params;
        slot.is_recursive = is_rec;
        slot.span = def.span;
        slot.body = OpBody::Expr(body);
        if name_prefix.is_some() || def.is_local {
            slot.overridable = false;
        }

        let sym = if extra_params.is_empty() {
            Sym::Op(op_id, def.params.len())
        } else {
            Sym::InstOp {
                op: op_id,
                declared_arity: def.params.len(),
                implicit_params: extra_params.len(),
            }
        };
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

    #[allow(clippy::too_many_lines)]
    fn lower_instance_decl(
        &mut self,
        inst: &InstanceDeclAst,
        parent_scope: &mut ModuleScope,
        parent_prefix: Option<&str>,
        outer_extra_params: &[OpParamAst],
    ) -> Result<LoweredInstanceResult, SemaError> {
        let target_name = &inst.target_module;
        if is_standard_module(target_name) {
            if inst.alias.is_none() {
                parent_scope.add_standard_module(target_name);
                return Ok((HashMap::new(), Vec::new()));
            }
            return Err(SemaError::new(
                format!("Cannot instantiate standard module '{target_name}' with alias"),
                Some(inst.span),
                Some(parent_scope.mod_name.clone()),
            ));
        }
        if !self.graph.modules.contains_key(target_name) {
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
        self.collect_target_extends(target_name, &mut visited, &mut target_chain);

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
            if parent_scope.symbols.contains_key(&p.name) {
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

        let mut state = InstanceBuildState {
            target_name,
            full_prefix: full_prefix.as_deref(),
            has_prefix: inst.alias.is_some() || parent_prefix.is_some(),
            extra_params: &combined_extra,
            own_params_start: outer_extra_params.len(),
            explicit_subs: &explicit_subs,
            matched_subs: HashSet::new(),
            parent_snap: &parent_snap,
            per_mod_exports: HashMap::new(),
            exported_ops: HashMap::new(),
            exported_sub_insts: HashMap::new(),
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
            let info = InstInfo {
                inst_params_len: inst.params.len(),
                outer_implicit_params: outer_extra_params.len(),
                ops: state.exported_ops,
                sub_instances: state.exported_sub_insts,
            };
            parent_scope.instances.insert(alias.clone(), info.clone());
            if !inst.is_local {
                parent_scope.exported_instances.insert(alias.clone(), info);
            }
            (HashMap::new(), vec![alias.clone()])
        } else {
            let mut imported_ops = HashMap::new();
            for (name, &(op_id, arity)) in &state.exported_ops {
                if parent_scope.symbols.contains_key(name)
                    || parent_scope.instances.contains_key(name)
                {
                    continue;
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
                imported_ops.insert(name.clone(), (op_id, arity));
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
            (imported_ops, inserted_aliases)
        };
        Ok(res)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_instance_chain_module(
        &mut self,
        chain_mod: &str,
        state: &mut InstanceBuildState<'_>,
    ) -> Result<(), SemaError> {
        let (m_id, m_ast) = self.graph.modules[chain_mod].clone();
        let mut mod_scope = ModuleScope::new(chain_mod, m_id);
        let mut mod_exported_ops: HashMap<String, (OpId, usize)> = HashMap::new();
        for ext in &m_ast.extends {
            if is_standard_module(ext) {
                mod_scope.add_standard_module(ext);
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
        let mut rec_pending = HashMap::new();

        for item in &m_ast.items {
            match item {
                ModuleItem::Constants(decls, _) => {
                    for c in decls {
                        self.bind_instance_param(&c.name, c.arity, c.span, &mut mod_scope, state)?;
                    }
                }
                ModuleItem::Variables(decls, _) => {
                    for v in decls {
                        self.bind_instance_param(&v.name, 0, v.span, &mut mod_scope, state)?;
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
                        let op_id = self.alloc_op_placeholder(
                            format!(
                                "{}!{}",
                                state.full_prefix.unwrap_or(state.target_name),
                                r.name
                            ),
                            m_id,
                            placeholder_params,
                            true,
                            r.span,
                            false,
                        )?;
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
                ModuleItem::Assume(_) => {}
                ModuleItem::OpDef(def) => {
                    let op_prefix = if state.has_prefix {
                        state.full_prefix
                    } else {
                        None
                    };
                    self.lower_op_def(
                        def,
                        op_prefix,
                        state.extra_params,
                        &mut mod_scope,
                        &mut rec_pending,
                        !def.is_local,
                    )?;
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
                ModuleItem::Instance(sub_inst) => {
                    let (sub_exported, _sub_aliases) = self.lower_instance_decl(
                        sub_inst,
                        &mut mod_scope,
                        state.full_prefix,
                        state.extra_params,
                    )?;
                    if !sub_inst.is_local && sub_inst.alias.is_none() {
                        for (name, val) in sub_exported {
                            mod_exported_ops.entry(name).or_insert(val);
                        }
                    }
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
        if chain_mod == state.target_name {
            state.exported_ops = mod_exported_ops;
            state.exported_sub_insts = mod_scope.exported_instances;
        } else {
            state.per_mod_exports.insert(
                chain_mod.to_owned(),
                ModuleExports {
                    symbols: mod_scope.exported_symbols,
                    instances: mod_scope.exported_instances,
                    std_mods: mod_scope.std_mods,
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
        visited: &mut HashSet<String>,
        out: &mut Vec<String>,
    ) {
        if is_standard_module(mod_name)
            || self.extern_index_by_name.contains_key(mod_name)
            || !visited.insert(mod_name.to_owned())
        {
            return;
        }
        if let Some((_, ast)) = self.graph.modules.get(mod_name) {
            for ext in &ast.extends {
                self.collect_target_extends(ext, visited, out);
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
}

fn apply_module_exports(
    exports: &ModuleExports,
    scope: &mut ModuleScope,
    export_inherited: bool,
    mut imported_ops: Option<&mut HashMap<String, (OpId, usize)>>,
) {
    for std_name in &exports.std_mods {
        scope.add_standard_module(std_name);
    }
    for &eidx in &exports.extern_indices {
        if !scope.extern_indices.contains(&eidx) {
            scope.extern_indices.push(eidx);
        }
    }
    for (k, v) in &exports.symbols {
        if scope.symbols.contains_key(k) || scope.instances.contains_key(k) {
            continue;
        }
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
        self.with_rhs_checks
            .push((hir_params, expected_arity, lowered));
        Ok(())
    }

    fn bind_instance_param(
        &mut self,
        name: &str,
        arity: usize,
        span: Span,
        mod_scope: &mut ModuleScope,
        state: &mut InstanceBuildState<'_>,
    ) -> Result<(), SemaError> {
        if let Some((rhs_expr, rhs_snap)) = state.explicit_subs.get(name) {
            state.matched_subs.insert(name.to_owned());
            self.validate_with_rhs(
                mod_scope.mod_id,
                &mod_scope.mod_name,
                arity,
                rhs_expr,
                rhs_snap,
                state.extra_params,
                state.own_params_start,
            )?;
        }
        let sym = resolve_instance_param_sym(
            name,
            arity,
            state.explicit_subs,
            state.extra_params,
            state.own_params_start,
            state.parent_snap,
            state.target_name,
            span,
        )?;
        mod_scope.symbols.insert(name.to_owned(), sym.clone());
        mod_scope.exported_symbols.insert(name.to_owned(), sym);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_explicit_with_sym(
    name: &str,
    arity: usize,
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
                        return Ok(Sym::SubstOp(*op_id, *op_arity));
                    }
                    Some(Sym::InstOp {
                        op,
                        declared_arity,
                        implicit_params,
                    }) if *implicit_params == 0 => {
                        return Ok(Sym::SubstOp(*op, *declared_arity));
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
            let got_arity = validate_with_qualified_arity(rhs_expr, rhs_snap, target_mod, span)?;
            if got_arity != arity {
                return Err(err(format!(
                    "Arity mismatch for '{name}' in WITH clause of INSTANCE {target_mod}: expected arity {arity}, got {got_arity}"
                )));
            }
        }
        Expr::Call { callee, .. } if matches!(callee.as_ref(), Expr::Qualified { .. }) => {
            let got_arity = validate_with_qualified_arity(rhs_expr, rhs_snap, target_mod, span)?;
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
    Ok(Sym::SubstExpr(Box::new((
        rhs_expr.clone(),
        rhs_snap.clone(),
        own_params_start,
        extra_params.len(),
        arity,
    ))))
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
    let Some(mut inst) = rhs_snap.instances.get(root_inst_name).cloned() else {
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
        return Ok(Sym::SubstExpr(Box::new((
            Expr::Ident(name.to_owned(), span),
            parent_snap.clone(),
            own_params_start,
            extra_params.len(),
            arity,
        ))));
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
        return Ok(Sym::SubstExpr(Box::new((
            lam_expr,
            parent_snap.clone(),
            own_params_start,
            extra_params.len(),
            got_arity,
        ))));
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
    instances: HashMap<String, InstInfo>,
    exported_instances: HashMap<String, InstInfo>,
    std_mods: HashSet<String>,
    extern_indices: Vec<usize>,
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
            instances: HashMap::new(),
            exported_instances: HashMap::new(),
            std_mods: HashSet::new(),
            extern_indices: Vec::new(),
        }
    }

    fn snapshot(&self) -> ModuleScopeSnapshot {
        ModuleScopeSnapshot {
            symbols: self.symbols.clone(),
            instances: self.instances.clone(),
            std_mods: self.std_mods.clone(),
            extern_indices: self.extern_indices.clone(),
        }
    }

    fn from_snapshot(mod_name: &str, mod_id: ModuleId, snap: ModuleScopeSnapshot) -> Self {
        Self {
            mod_name: mod_name.to_owned(),
            mod_id,
            symbols: snap.symbols,
            exported_symbols: HashMap::new(),
            instances: snap.instances,
            exported_instances: HashMap::new(),
            std_mods: snap.std_mods,
            extern_indices: snap.extern_indices,
        }
    }

    fn add_standard_module(&mut self, name: &str) {
        self.std_mods.insert(name.to_owned());
        match name {
            "Naturals" => {
                self.symbols
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
            }
            "Integers" => {
                self.symbols
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
                self.symbols
                    .insert("Int".to_owned(), Sym::BuiltinSet(BuiltinSet::Int));
            }
            "FiniteSets" => {
                self.symbols
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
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
                    .insert("Nat".to_owned(), Sym::BuiltinSet(BuiltinSet::Nat));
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
        "FiniteSets",
        "Sequences",
        "TLC",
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
    if (std_mods.contains("Integers") || std_mods.contains("Reals")) && name == "-." {
        return true;
    }
    if (std_mods.contains("Sequences")
        || std_mods.contains("FiniteSets")
        || std_mods.contains("TLC"))
        && name == "\\o"
    {
        return true;
    }
    std_mods.contains("TLC") && matches!(name, ":>" | "@@")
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

struct ExprLowerer<'c, 'a> {
    compiler: &'c mut Compiler<'a>,
    scope: &'c ModuleScope,
    locals: Vec<HashMap<String, (LocalId, usize)>>,
    instance_param_locals: Vec<(String, LocalId, usize)>,
    at_stack: Vec<LocalId>,
    next_local: u16,
}

impl<'c, 'a> ExprLowerer<'c, 'a> {
    fn new(compiler: &'c mut Compiler<'a>, scope: &'c ModuleScope) -> Self {
        Self {
            compiler,
            scope,
            locals: vec![HashMap::new()],
            instance_param_locals: Vec::new(),
            at_stack: Vec::new(),
            next_local: 0,
        }
    }

    fn alloc_local(&mut self) -> LocalId {
        let id = LocalId(self.next_local);
        self.next_local = self.next_local.checked_add(1).expect("local id overflow");
        id
    }

    fn push_scope(&mut self) {
        self.locals.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.locals.pop();
    }

    fn check_local_binding(&self, name: &str, span: Span) -> Result<(), SemaError> {
        if name.starts_with('$') || name.starts_with("__inst_") {
            return Ok(());
        }
        if self.scope.symbols.contains_key(name)
            || self.scope.instances.contains_key(name)
            || self.scope.is_imported_std_op(name)
            || self.locals.iter().any(|frame| frame.contains_key(name))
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
            Expr::Str(s, _) => Ok(HirExpr::Str(self.compiler.intern.intern_str(s))),
            Expr::At(sp) => self.at_stack.last().copied().map_or_else(
                || {
                    Err(SemaError::new(
                        "'@' is only valid inside the RHS of an EXCEPT update",
                        Some(*sp),
                        Some(self.scope.mod_name.clone()),
                    ))
                },
                |local| Ok(HirExpr::LocalVar { local, span: *sp }),
            ),
            Expr::Paren(inner, _) => self.lower_expr(inner),
            Expr::Ident(name, sp) => self.lower_ident(name, *sp),
            Expr::Call { callee, args, span } => self.lower_call(callee, args, *span),
            Expr::Qualified { .. } => self.lower_qualified_expr(expr, &[]),
            Expr::Tuple(items, sp) => Ok(HirExpr::Tuple(self.lower_slice(items)?, *sp)),
            Expr::SetEnum(items, sp) => Ok(HirExpr::SetEnum(self.lower_slice(items)?, *sp)),
            Expr::Cross(items, sp) => Ok(HirExpr::Cross(self.lower_slice(items)?, *sp)),
            Expr::Prime(e, sp) => Ok(HirExpr::Prime(Box::new(self.lower_expr(e)?), *sp)),
            Expr::Unary { op, expr: e, span } => self.lower_unary(*op, e, *span),
            Expr::BinOp { op, lhs, rhs, span } => self.lower_binop(*op, lhs, rhs, *span),
            Expr::Junction { is_or, items, span } => self.lower_junction(*is_or, items, *span),
            Expr::Except {
                base,
                updates,
                span,
            } => self.lower_except(base, updates, *span),
            Expr::Let { defs, body, span } => self.lower_let(defs, body, *span),
            _ => self.lower_expr_composite(expr),
        }
    }

    fn lower_expr_composite(&mut self, expr: &Expr) -> Result<HirExpr, SemaError> {
        match expr {
            Expr::SetFilter { binder, pred, span } => {
                self.push_scope();
                let b = self.lower_and_bind(binder)?;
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
                let (b, e) = self.lower_multi_binder_expr(binders, map_expr)?;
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
                let (b, e) = self.lower_multi_binder_expr(binders, body)?;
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
            Expr::FuncApp { func, args, span } => Ok(HirExpr::FuncApp {
                func: Box::new(self.lower_expr(func)?),
                args: self.lower_slice(args)?,
                span: *span,
            }),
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

    fn lower_expr_binders_and_temporal(&mut self, expr: &Expr) -> Result<HirExpr, SemaError> {
        match expr {
            Expr::Forall {
                binders,
                body,
                span,
            } => {
                let (b, e) = self.lower_multi_binder_expr(binders, body)?;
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
                let (b, e) = self.lower_multi_binder_expr(binders, body)?;
                Ok(HirExpr::Exists {
                    binders: b,
                    body: Box::new(e),
                    span: *span,
                })
            }
            Expr::Choose { binder, body, span } => {
                self.push_scope();
                let b = self.lower_and_bind(binder)?;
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
            Expr::WeakFairness { vars, action, span } => Ok(HirExpr::WeakFairness {
                vars: Box::new(self.lower_expr(vars)?),
                action: Box::new(self.lower_expr(action)?),
                span: *span,
            }),
            Expr::StrongFairness { vars, action, span } => Ok(HirExpr::StrongFairness {
                vars: Box::new(self.lower_expr(vars)?),
                action: Box::new(self.lower_expr(action)?),
                span: *span,
            }),
            _ => unreachable!("handled in lower_expr"),
        }
    }

    fn lower_multi_binder_expr(
        &mut self,
        binders: &[BinderAst],
        body: &Expr,
    ) -> Result<(Vec<Binder>, HirExpr), SemaError> {
        self.push_scope();
        let b = self.lower_binders(binders)?;
        let e = self.lower_expr(body)?;
        self.pop_scope();
        Ok((b, e))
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

    #[allow(clippy::too_many_lines)]
    fn lower_sym_zero_ary(
        &mut self,
        sym: &Sym,
        name: &str,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        match sym {
            Sym::Var(var) => Ok(HirExpr::StateVar { var: *var, span }),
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
            Sym::Op(op, arity) | Sym::SubstOp(op, arity) => {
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
                let (rhs_ast, rhs_snap, own_start, visible, _) = boxed.as_ref();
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
                push_instance_param_slice(&vis_params, *own_start, &mut sub_lowerer);
                let res = sub_lowerer.lower_expr(rhs_ast)?;
                self.next_local = sub_lowerer.next_local;
                Ok(res)
            }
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

    fn lower_sym_call(
        &mut self,
        sym: &Sym,
        name: &str,
        hir_args: Vec<HirExpr>,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        match sym {
            Sym::Op(op, arity) | Sym::SubstOp(op, arity) | Sym::Const(_, op, arity) => {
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
                let (rhs_ast, rhs_snap, own_start, visible, _) = boxed.as_ref();
                self.lower_subst_expr_call(
                    rhs_ast, rhs_snap, *own_start, *visible, name, hir_args, span,
                )
            }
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

    #[allow(clippy::too_many_arguments)]
    fn lower_subst_expr_call(
        &mut self,
        rhs_ast: &Expr,
        rhs_snap: &ModuleScopeSnapshot,
        own_start: usize,
        visible: usize,
        name: &str,
        hir_args: Vec<HirExpr>,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let vis = visible.min(self.instance_param_locals.len());
        let vis_params = self.instance_param_locals[..vis].to_vec();
        let sub_scope =
            ModuleScope::from_snapshot(&self.scope.mod_name, self.scope.mod_id, rhs_snap.clone());
        let mut sub_lowerer = ExprLowerer::new(self.compiler, &sub_scope);
        sub_lowerer.next_local = self.next_local;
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
            Expr::Qualified { .. } => sub_lowerer.lower_qualified_expr(rhs_ast, &hir_args)?,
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
                for (pname, arg) in params.iter().zip(hir_args) {
                    let lid = sub_lowerer.alloc_local();
                    sub_lowerer.push_local(pname.clone(), lid, 0);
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
        Ok(res)
    }

    fn resolve_qualified_target(
        &mut self,
        segments: &[(&str, &[Expr])],
        span: Span,
    ) -> Result<(OpId, usize, Vec<HirExpr>), SemaError> {
        let (root_inst_name, inst_args_ast) = segments[0];
        let Some(mut inst) = self.scope.instances.get(root_inst_name).cloned() else {
            return Err(SemaError::new(
                format!(
                    "Unknown module instance '{root_inst_name}' in module {}",
                    self.scope.mod_name
                ),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        let mut all_args = Vec::with_capacity(inst.outer_implicit_params + inst_args_ast.len());
        if inst.outer_implicit_params > 0 {
            if self.instance_param_locals.len() < inst.outer_implicit_params {
                return Err(SemaError::new(
                    format!("Missing outer instance parameter context for '{root_inst_name}'"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            for &(_, local, _) in &self.instance_param_locals[..inst.outer_implicit_params] {
                all_args.push(HirExpr::LocalVar { local, span });
            }
        }
        let explicit_inst_args = self.lower_slice(inst_args_ast)?;
        if explicit_inst_args.len() != inst.inst_params_len {
            return Err(SemaError::new(
                format!(
                    "Instance '{root_inst_name}' expects {} parameter(s), got {}",
                    inst.inst_params_len,
                    explicit_inst_args.len()
                ),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        all_args.extend(explicit_inst_args);

        for &(seg, seg_args_ast) in &segments[1..segments.len() - 1] {
            let Some(next_inst) = inst.sub_instances.get(seg).cloned() else {
                return Err(SemaError::new(
                    format!("Unknown nested instance '{seg}'"),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            };
            let seg_args = self.lower_slice(seg_args_ast)?;
            if seg_args.len() != next_inst.inst_params_len {
                return Err(SemaError::new(
                    format!(
                        "Instance '{seg}' expects {} parameter(s), got {}",
                        next_inst.inst_params_len,
                        seg_args.len()
                    ),
                    Some(span),
                    Some(self.scope.mod_name.clone()),
                ));
            }
            all_args.extend(seg_args);
            inst = next_inst;
        }
        let target_op = segments.last().expect("segments non-empty").0;
        let Some(&(op_id, arity)) = inst.ops.get(target_op) else {
            return Err(SemaError::new(
                format!("Operator '{target_op}' not found in instance '{root_inst_name}'"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        Ok((op_id, arity, all_args))
    }

    fn lower_qualified_expr(
        &mut self,
        expr: &Expr,
        trailing_args: &[HirExpr],
    ) -> Result<HirExpr, SemaError> {
        let span = expr.span();
        let Some(segments) = decompose_qualified_segments(expr) else {
            return Err(SemaError::new(
                "Invalid qualified module expression",
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        let (root_inst_name, _) = segments[0];
        let target_op = segments.last().expect("segments non-empty").0;
        let (op_id, arity, mut all_args) = self.resolve_qualified_target(&segments, span)?;
        all_args.extend_from_slice(trailing_args);
        if trailing_args.is_empty() && arity > all_args.len() {
            if all_args.is_empty() {
                return Ok(HirExpr::OpRef { op: op_id, span });
            }
            let rem = arity - all_args.len();
            let mut lambda_params = Vec::with_capacity(rem);
            for _ in 0..rem {
                let lid = self.alloc_local();
                lambda_params.push(lid);
                all_args.push(HirExpr::LocalVar { local: lid, span });
            }
            return Ok(HirExpr::Lambda {
                params: lambda_params,
                body: Box::new(HirExpr::OpCall {
                    op: op_id,
                    args: all_args,
                    span,
                }),
                span,
            });
        }
        if all_args.len() != arity {
            return Err(SemaError::new(
                format!(
                    "Qualified operator '{root_inst_name}!{target_op}' expects {arity} argument(s), got {}",
                    all_args.len()
                ),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }
        Ok(HirExpr::OpCall {
            op: op_id,
            args: all_args,
            span,
        })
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
                let neg_a = HirExpr::Not(Box::new(self.lower_expr(action)?), span);
                let box_a = HirExpr::BoxAction {
                    action: Box::new(neg_a),
                    vars: Box::new(self.lower_expr(vars)?),
                    span,
                };
                return Ok(HirExpr::Not(Box::new(box_a), span));
            }
            _ => {}
        }

        let inner = Box::new(self.lower_expr(e)?);
        Ok(match op {
            UnaryOpAst::Not => HirExpr::Not(inner, span),
            UnaryOpAst::Neg => {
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
            UnaryOpAst::Enabled => HirExpr::Enabled(inner, span),
            UnaryOpAst::Unchanged => HirExpr::Unchanged(inner, span),
            UnaryOpAst::Always => HirExpr::Always(inner, span),
            UnaryOpAst::Eventually => HirExpr::Eventually(inner, span),
        })
    }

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
                push_flat_and(&mut items, l);
                push_flat_and(&mut items, r);
                HirExpr::And(items, span)
            }
            BinOpAst::Or => {
                let mut items = Vec::new();
                push_flat_or(&mut items, l);
                push_flat_or(&mut items, r);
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
                HirExpr::BinOp {
                    op: bop,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    span,
                }
            }
        })
    }

    fn lower_junction(
        &mut self,
        is_or: bool,
        items: &[Expr],
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        let mut flat = Vec::new();
        for item in items {
            let lowered = self.lower_expr(item)?;
            if is_or {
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

    fn lower_let(
        &mut self,
        defs: &[LetDefAst],
        body: &Expr,
        span: Span,
    ) -> Result<HirExpr, SemaError> {
        self.push_scope();
        let mut rec_pending: HashMap<String, (LocalId, usize)> = HashMap::new();
        let mut hir_defs = Vec::new();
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
                            self.pop_scope();
                            return Err(SemaError::new(
                                format!("RECURSIVE arity mismatch in LET for '{}'", op.name),
                                Some(op.span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        existing_id
                    } else {
                        self.check_let_name(&op.name, op.span, &mut seen_let_names)?;
                        self.alloc_local()
                    };

                    if let Err(err) = check_unique_names(
                        op.params.iter().map(|p| (p.name.as_str(), p.span)),
                        "parameter",
                        &self.scope.mod_name,
                    ) {
                        self.pop_scope();
                        return Err(err);
                    }
                    for p in &op.params {
                        if p.name == op.name
                            && !self.locals.last().is_some_and(|f| f.contains_key(&p.name))
                        {
                            self.pop_scope();
                            return Err(SemaError::new(
                                format!("Multiply-defined symbol '{}'", p.name),
                                Some(op.span),
                                Some(self.scope.mod_name.clone()),
                            ));
                        }
                        if let Err(err) = self.check_local_binding(&p.name, op.span) {
                            self.pop_scope();
                            return Err(err);
                        }
                    }
                    self.push_scope();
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
                    let def_body = self.lower_expr(&op.body)?;
                    self.pop_scope();

                    self.push_local(op.name.clone(), lid, op.params.len());
                    hir_defs.push(LocalOpDef {
                        local: lid,
                        name: op.name.clone(),
                        params,
                        body: def_body,
                        span: op.span,
                    });
                }
            }
        }

        if let Some((missing, _)) = rec_pending.into_iter().next() {
            self.pop_scope();
            return Err(SemaError::new(
                format!("RECURSIVE local operator '{missing}' in LET has no definition"),
                Some(span),
                Some(self.scope.mod_name.clone()),
            ));
        }

        let hir_body = self.lower_expr(body)?;
        self.pop_scope();
        let ordered_defs = if has_recursive {
            order_let_recursive_defs(hir_defs)
        } else {
            hir_defs
        };
        Ok(HirExpr::Let {
            defs: ordered_defs,
            body: Box::new(hir_body),
            span,
        })
    }

    fn lower_binders(&mut self, binders: &[BinderAst]) -> Result<Vec<Binder>, SemaError> {
        let mut out = Vec::with_capacity(binders.len());
        for b in binders {
            out.push(self.lower_and_bind(b)?);
        }
        Ok(out)
    }

    fn lower_and_bind(&mut self, binder: &BinderAst) -> Result<Binder, SemaError> {
        let Some(set_ast) = &binder.set else {
            return Err(SemaError::new(
                "Unbounded quantifier/comprehension is not supported",
                Some(binder.span),
                Some(self.scope.mod_name.clone()),
            ));
        };
        let set_hir = self.lower_expr(set_ast)?;
        let pattern = match &binder.pattern {
            BinderPatAst::Single(name) => {
                self.check_local_binding(name, binder.span)?;
                let lid = self.alloc_local();
                self.push_local(name.clone(), lid, 0);
                BinderPattern::Single(lid)
            }
            BinderPatAst::Tuple(names) => {
                let mut ids = Vec::with_capacity(names.len());
                for name in names {
                    self.check_local_binding(name, binder.span)?;
                    let lid = self.alloc_local();
                    self.push_local(name.clone(), lid, 0);
                    ids.push(lid);
                }
                BinderPattern::Tuple(ids)
            }
        };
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

struct LevelCheckCtx<'a> {
    spec: &'a CompiledSpec,
    sigs: &'a [OpLevelSig],
    let_sigs: HashMap<LocalId, LocalLevelSig>,
    active_param_max: HashMap<LocalId, OpLevel>,
    active_ho_arg_level: HashMap<LocalId, Vec<OpLevel>>,
    active_ho_arg_deps: HashMap<LocalId, Vec<HashSet<LocalId>>>,
    check_violation: bool,
}

impl<'a> LevelCheckCtx<'a> {
    fn new(spec: &'a CompiledSpec, sigs: &'a [OpLevelSig], check_violation: bool) -> Self {
        Self {
            spec,
            sigs,
            let_sigs: HashMap::new(),
            active_param_max: HashMap::new(),
            active_ho_arg_level: HashMap::new(),
            active_ho_arg_deps: HashMap::new(),
            check_violation,
        }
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

    fn eval_children(&mut self, expr: &HirExpr) -> Result<EvalLvl, SemaError> {
        let mut children = Vec::new();
        expr.visit_children(&mut |c| children.push(c));
        let mut level = OpLevel::Constant;
        let mut outer_deps = HashSet::new();
        for c in children {
            let r = self.eval(c)?;
            level = level.max(r.level);
            outer_deps.extend(r.outer_deps);
        }
        Ok(EvalLvl { level, outer_deps })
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
        let mut level = OpLevel::Constant;
        let mut outer_deps = HashSet::new();
        for b in binders {
            let r = self.eval(&b.set)?;
            self.tighten_max(&r, OpLevel::Action, b.span, 1)?;
            level = level.max(r.level);
            outer_deps.extend(r.outer_deps);
        }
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

    #[allow(clippy::too_many_lines)]
    fn eval(&mut self, expr: &HirExpr) -> Result<EvalLvl, SemaError> {
        match expr {
            HirExpr::Bool(_) | HirExpr::Int(_) | HirExpr::Str(_) | HirExpr::BuiltinSet(_) => {
                Ok(EvalLvl {
                    level: OpLevel::Constant,
                    outer_deps: HashSet::new(),
                })
            }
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
                let sig = &self.sigs[usize::from(op.0)];
                self.combine_call(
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
                )
            }
            HirExpr::LocalCall { local, args, span } => {
                if let Some(lsig) = self.let_sigs.get(local).cloned() {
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
                    )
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
                    Ok(EvalLvl {
                        level: max_res_lvl,
                        outer_deps: base_deps,
                    })
                }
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
            HirExpr::BoxAction { action, vars, span } => {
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
            HirExpr::Always(a, span) | HirExpr::Eventually(a, span) => {
                let ares = self.eval(a)?;
                if self.check_violation && ares.level == OpLevel::Action {
                    return Err(self.level_err(*span, 1));
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::LeadsTo(a, b, span) => {
                let ares = self.eval(a)?;
                if self.check_violation && ares.level == OpLevel::Action {
                    return Err(self.level_err(*span, 1));
                }
                let bres = self.eval(b)?;
                if self.check_violation && bres.level == OpLevel::Action {
                    return Err(self.level_err(*span, 2));
                }
                Ok(EvalLvl {
                    level: OpLevel::Temporal,
                    outer_deps: HashSet::new(),
                })
            }
            HirExpr::Let { defs, body, .. } => {
                let prev_check = self.check_violation;
                for d in defs {
                    self.let_sigs.insert(
                        d.local,
                        LocalLevelSig {
                            level: OpLevel::Constant,
                            param_weights: vec![false; d.params.len()],
                            param_max: vec![OpLevel::Temporal; d.params.len()],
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
                    for d in defs {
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
                }
                let res = self.eval(body);
                for d in defs {
                    self.let_sigs.remove(&d.local);
                }
                res
            }
            HirExpr::And(items, span) | HirExpr::Or(items, span) => {
                let refs: Vec<&HirExpr> = items.iter().collect();
                self.eval_bool_comb(&refs, *span)
            }
            HirExpr::Implies(a, b, span) | HirExpr::Iff(a, b, span) => {
                self.eval_bool_comb(&[a.as_ref(), b.as_ref()], *span)
            }
            HirExpr::Forall { binders, body, .. } | HirExpr::Exists { binders, body, .. } => {
                self.eval_quant_level(binders, body)
            }
            HirExpr::If { .. } | HirExpr::Case { .. } | HirExpr::Not(_, _) => {
                self.eval_children(expr)
            }
            HirExpr::Builtin { op, args, span }
                if matches!(op, BuiltinOp::SelectSeq | BuiltinOp::SortSeq) && args.len() >= 2 =>
            {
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
                let seq_res = &arg_res[0];
                let cb_arity = if matches!(op, BuiltinOp::SelectSeq) {
                    1
                } else {
                    2
                };
                if let HirExpr::LocalVar { local: q_lid, .. } = &args[1]
                    && self.active_ho_arg_level.contains_key(q_lid)
                {
                    if let (Some(lvls), Some(deps)) = (
                        self.active_ho_arg_level.get_mut(q_lid),
                        self.active_ho_arg_deps.get_mut(q_lid),
                    ) {
                        for m in 0..cb_arity.min(lvls.len()) {
                            lvls[m] = lvls[m].max(seq_res.level);
                            deps[m].extend(seq_res.outer_deps.iter().copied());
                        }
                    }
                } else if let Some(callee_pmax) = self.eval_callable_arg_param_max(&args[1])? {
                    for m in 0..cb_arity {
                        if let Some(&max_allowed) = callee_pmax.get(m)
                            && max_allowed < OpLevel::Temporal
                        {
                            self.tighten_max(seq_res, max_allowed, *span, 1)?;
                        }
                    }
                }
                Ok(EvalLvl { level, outer_deps })
            }
            HirExpr::BinOp { .. }
            | HirExpr::UnaryOp { .. }
            | HirExpr::Subset(_, _)
            | HirExpr::BigUnion(_, _)
            | HirExpr::Domain(_, _)
            | HirExpr::FuncCtor { .. }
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
        match pat {
            BinderPattern::Single(lid) => vec![*lid],
            BinderPattern::Tuple(lids) => lids.clone(),
        }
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
                if matches!(op, BuiltinOp::SelectSeq | BuiltinOp::SortSeq) && args.len() >= 2 =>
            {
                let (name, req) = if matches!(op, BuiltinOp::SelectSeq) {
                    ("SelectSeq", 1usize)
                } else {
                    ("SortSeq", 2usize)
                };
                self.validate_value(&args[0])?;
                self.validate_callable_slot(name, 2, req, &args[1], *span)?;
                for arg in &args[2..] {
                    self.validate_value(arg)?;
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
    with_rhs_checks: &[(Vec<OpParam>, usize, HirExpr)],
) -> Result<(), SemaError> {
    for op in &spec.ops {
        let OpBody::Expr(expr) = &op.body else {
            continue;
        };
        let mut validator = HoValidator::new(spec);
        for p in &op.params {
            validator.local_arities.insert(p.local, p.arity);
        }
        validator.validate_value(expr)?;
    }
    for (params, expected_arity, expr) in with_rhs_checks {
        let mut validator = HoValidator::new(spec);
        for p in params {
            validator.local_arities.insert(p.local, p.arity);
        }
        if *expected_arity == 0 {
            validator.validate_value(expr)?;
        } else {
            validator.validate_callable_slot(
                "INSTANCE WITH",
                1,
                *expected_arity,
                expr,
                expr.span().unwrap_or_default(),
            )?;
        }
    }
    for assume in &spec.assumes {
        let mut validator = HoValidator::new(spec);
        validator.validate_value(&assume.expr)?;
    }
    Ok(())
}

fn seed_op_level_ctx(ctx: &mut LevelCheckCtx<'_>, op: &OpDef, sig: &OpLevelSig) {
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
    with_rhs_checks: &[(Vec<OpParam>, usize, HirExpr)],
) -> Result<(), SemaError> {
    for (params, _, expr) in with_rhs_checks {
        let mut ctx = LevelCheckCtx::new(spec, sigs, true);
        for p in params {
            ctx.active_param_max.insert(p.local, OpLevel::Temporal);
            if p.arity > 0 {
                ctx.active_ho_arg_level
                    .insert(p.local, vec![OpLevel::Constant; p.arity]);
                ctx.active_ho_arg_deps
                    .insert(p.local, vec![HashSet::new(); p.arity]);
            }
        }
        let _ = ctx.eval(expr)?;
    }
    Ok(())
}

fn validate_prime_and_unchanged_levels(
    spec: &CompiledSpec,
    with_rhs_checks: &[(Vec<OpParam>, usize, HirExpr)],
) -> Result<(), SemaError> {
    let mut sigs: Vec<OpLevelSig> = spec
        .ops
        .iter()
        .map(|op| OpLevelSig {
            body_level: OpLevel::Constant,
            param_weights: vec![!matches!(op.body, OpBody::Expr(_)); op.params.len()],
            param_max: vec![OpLevel::Temporal; op.params.len()],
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
        })
        .collect();

    loop {
        let mut changed = false;
        let snapshot = sigs.clone();
        for (idx, op) in spec.ops.iter().enumerate() {
            let OpBody::Expr(expr) = &op.body else {
                continue;
            };
            let mut ctx = LevelCheckCtx::new(spec, &snapshot, false);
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

    for (idx, op) in spec.ops.iter().enumerate() {
        let OpBody::Expr(expr) = &op.body else {
            continue;
        };
        let mut ctx = LevelCheckCtx::new(spec, &sigs, true);
        seed_op_level_ctx(&mut ctx, op, &sigs[idx]);
        let _ = ctx.eval(expr)?;
    }
    validate_with_rhs_levels(spec, &sigs, with_rhs_checks)?;
    for assume in &spec.assumes {
        let mut ctx = LevelCheckCtx::new(spec, &sigs, true);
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
    lower_extern_module(&src, name, root_spec, intern)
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
    let ast = parse_extern_module_ast(src, module_name)?;
    let empty_graph = LoadedModuleGraph {
        root_module: module_name.to_owned(),
        module_names: vec![module_name.to_owned()],
        modules: HashMap::new(),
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
    for ext in &ast.extends {
        if is_standard_module(ext) {
            scope.add_standard_module(ext);
        }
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

    let mut local_defs: Vec<(String, LocalOpDef)> = Vec::new();
    let mut out = Vec::new();
    let mut next_local: u16 = 0;

    for item in &ast.items {
        if let ModuleItem::OpDef(def) = item {
            if !def.params.is_empty() {
                return Err(SemaError::new(
                    format!(
                        "Parameterized operator '{}' in external module {module_name} is not supported",
                        def.name
                    ),
                    Some(def.span),
                    Some(module_name.to_owned()),
                ));
            }
            let mut expr_ctx = ExprLowerer::new(&mut compiler, &scope);
            expr_ctx.next_local = next_local;
            for (lname, ldef) in &local_defs {
                expr_ctx.push_local(lname.clone(), ldef.local, 0);
            }
            let hir = expr_ctx.lower_expr(&def.body)?;
            next_local = expr_ctx.next_local;

            let wrapped = if local_defs.is_empty() {
                hir.clone()
            } else {
                HirExpr::Let {
                    defs: local_defs.iter().map(|(_, d)| d.clone()).collect(),
                    body: Box::new(hir.clone()),
                    span: def.span,
                }
            };
            let lid = LocalId(next_local);
            next_local = next_local.checked_add(1).ok_or_else(|| {
                SemaError::new("Local id overflow in extern module", Some(def.span), None)
            })?;
            local_defs.push((
                def.name.clone(),
                LocalOpDef {
                    local: lid,
                    name: def.name.clone(),
                    params: Vec::new(),
                    body: hir,
                    span: def.span,
                },
            ));
            out.push((def.name.clone(), wrapped));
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
    struct Tarjan<'a> {
        adj: &'a [Vec<usize>],
        index: usize,
        indices: Vec<usize>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }
    impl Tarjan<'_> {
        fn strongconnect(&mut self, v: usize) {
            self.index += 1;
            self.indices[v] = self.index;
            self.lowlink[v] = self.index;
            self.stack.push(v);
            self.on_stack[v] = true;
            for &w in &self.adj[v] {
                if self.indices[w] == 0 {
                    self.strongconnect(w);
                    self.lowlink[v] = self.lowlink[v].min(self.lowlink[w]);
                } else if self.on_stack[w] {
                    self.lowlink[v] = self.lowlink[v].min(self.indices[w]);
                }
            }
            if self.lowlink[v] == self.indices[v] {
                let mut scc = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                self.sccs.push(scc);
            }
        }
    }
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
    let mut t = Tarjan {
        adj: &adj,
        index: 0,
        indices: vec![0; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::with_capacity(n),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if t.indices[v] == 0 {
            t.strongconnect(v);
        }
    }
    let mut opt_defs: Vec<Option<LocalOpDef>> = defs.into_iter().map(Some).collect();
    let mut ordered = Vec::with_capacity(n);
    for mut scc in t.sccs {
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

fn unwrap_expr_parens(mut expr: &Expr) -> &Expr {
    while let Expr::Paren(inner, _) = expr {
        expr = inner;
    }
    expr
}
