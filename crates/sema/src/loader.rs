//! Flat directory TLA+ module loader with diamond `EXTENDS` deduplication.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use eistla_ir::ModuleId;
use eistla_syntax::ast::{
    AssumableAst, Expr, LetDefAst, ModuleItem, ProofAst, ProofDefRefAst, ProofDefineItemAst,
    ProofFactAst, ProofStepBodyAst, TheoremStmtAst, UseHideAst,
};
use eistla_syntax::{Module, parse_module};

use crate::SemaError;

/// Standard TLA+ built-in modules resolved without `.tla` files on disk.
pub const STANDARD_MODULES: &[&str] = &[
    "Naturals",
    "Integers",
    "Reals",
    "FiniteSets",
    "Sequences",
    "TLC",
    "TLCExt",
    "Bags",
    "Randomization",
    "RealTime",
    "Toolbox",
    "Strings",
    "TransitiveClosure",
    "TLAPS",
    "NaturalsInduction",
    "WellFoundedInduction",
    "SequencesExt",
    "Folds",
    "FiniteSetsExt",
    "BagsExt",
    "Functions",
    "Relation",
    "Bitwise",
    "Combinatorics",
    "DyadicRationals",
    "VectorClocks",
    "Graphs",
    "UndirectedGraphs",
    "HTML",
    "Quorum",
    "DifferentialEquations",
    "FiniteSetsExtTheorems",
    "FiniteSetsExtTheorems_proofs",
    "FoldsTheorems",
    "FoldsTheorems_proofs",
    "FunctionTheorems",
    "FunctionTheorems_proofs",
    "GraphTheorems",
    "GraphTheorems_proofs",
    "QuorumTheorems",
    "QuorumTheorems_proofs",
    "SequencesExtTheorems",
    "SequencesExtTheorems_proofs",
    "Json",
    "CBOR",
    "IOUtils",
    "CSV",
    "SVG",
    "GraphViz",
    "Statistics",
    "ShiViz",
];

/// Returns `true` if `name` is a built-in TLA+ standard module.
#[must_use]
pub fn is_standard_module(name: &str) -> bool {
    STANDARD_MODULES.contains(&name)
}

/// Optional/proof standard modules where a local `.tla` file on disk
/// takes precedence over built-in lowering when present.
fn prefers_local_tla_module(name: &str) -> bool {
    matches!(
        name,
        "TransitiveClosure" | "TLAPS" | "NaturalsInduction" | "WellFoundedInduction"
    )
}

/// Loaded and parsed module AST graph ready for semantic lowering.
#[derive(Clone, Debug)]
pub struct LoadedModuleGraph {
    pub root_module: String,
    pub module_names: Vec<String>,
    pub modules: HashMap<String, (ModuleId, Module)>,
    pub sources: HashMap<String, String>,
    pub topo_extends: Vec<String>,
}

/// Source provider abstraction so both disk directories and in-memory test
/// fixtures share identical loading and error logic.
pub trait ModuleSource {
    /// Reads `<module_name>.tla` text, returning `None` if not present.
    ///
    /// # Errors
    ///
    /// Returns an error string on I/O errors other than not-found.
    fn read_module(&self, module_name: &str) -> Result<Option<String>, String>;
}

/// Flat-directory [`ModuleSource`] reading `<root_dir>/<Module>.tla`.
pub struct DirModuleSource<'a> {
    pub root_dir: &'a Path,
}

impl ModuleSource for DirModuleSource<'_> {
    fn read_module(&self, module_name: &str) -> Result<Option<String>, String> {
        let path = self.root_dir.join(format!("{module_name}.tla"));
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok(Some(text)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(format!("Failed to read {}: {err}", path.display())),
        }
    }
}

/// In-memory [`ModuleSource`] useful for unit tests.
pub struct MapModuleSource<'a> {
    pub files: &'a HashMap<String, String>,
}

impl ModuleSource for MapModuleSource<'_> {
    fn read_module(&self, module_name: &str) -> Result<Option<String>, String> {
        Ok(self.files.get(module_name).cloned())
    }
}

/// Loads `root_module` and all transitive `EXTENDS` / `INSTANCE` dependencies
/// from `root_dir`.
///
/// # Errors
///
/// Returns [`SemaError`] if any module file is missing, cyclic, or fails to parse.
pub fn load_module_asts(
    root_dir: &Path,
    root_module: &str,
    extern_modules: &[&str],
) -> Result<LoadedModuleGraph, SemaError> {
    let source = DirModuleSource { root_dir };
    load_module_asts_from(&source, root_module, extern_modules)
}

/// Loads `root_module` and all transitive dependencies from a [`ModuleSource`].
///
/// # Errors
///
/// Returns [`SemaError`] if any module is missing, cyclic, or fails to parse.
pub fn load_module_asts_from(
    source: &dyn ModuleSource,
    root_module: &str,
    extern_modules: &[&str],
) -> Result<LoadedModuleGraph, SemaError> {
    let extern_set: HashSet<&str> = extern_modules.iter().copied().collect();
    let mut loader = GraphLoader {
        source,
        extern_set,
        module_names: Vec::new(),
        modules: HashMap::new(),
        sources: HashMap::new(),
        topo_extends: Vec::new(),
        visited_extends: HashSet::new(),
        active_stack: Vec::new(),
    };
    loader.visit_extends(root_module, None)?;
    Ok(LoadedModuleGraph {
        root_module: root_module.to_owned(),
        module_names: loader.module_names,
        modules: loader.modules,
        sources: loader.sources,
        topo_extends: loader.topo_extends,
    })
}

struct GraphLoader<'a> {
    source: &'a dyn ModuleSource,
    extern_set: HashSet<&'a str>,
    module_names: Vec<String>,
    modules: HashMap<String, (ModuleId, Module)>,
    sources: HashMap<String, String>,
    topo_extends: Vec<String>,
    visited_extends: HashSet<String>,
    active_stack: Vec<String>,
}

impl GraphLoader<'_> {
    fn ensure_parsed(
        &mut self,
        mod_name: &str,
        parent: Option<&str>,
    ) -> Result<(ModuleId, Module), SemaError> {
        if let Some(existing) = self.modules.get(mod_name) {
            return Ok(existing.clone());
        }
        let text = if parent.is_some()
            && !prefers_local_tla_module(mod_name)
            && let Some(embedded) = crate::stdlib_modules::embedded_standard_module_source(mod_name)
        {
            Some(embedded.to_owned())
        } else {
            self.source
                .read_module(mod_name)
                .map_err(|msg| SemaError::new(msg, None, Some(mod_name.to_owned())))?
        };
        let Some(src) = text else {
            let msg = match parent {
                Some(p) => {
                    format!("Cannot find source file for module {mod_name} imported in module {p}.")
                }
                None => format!("Cannot find source file for module {mod_name}."),
            };
            return Err(SemaError::new(msg, None, Some(mod_name.to_owned())));
        };
        let mod_idx = u16::try_from(self.module_names.len()).map_err(|_| {
            SemaError::new(
                "Too many modules in specification",
                None,
                Some(mod_name.to_owned()),
            )
        })?;
        let mod_id = ModuleId(mod_idx);
        self.module_names.push(mod_name.to_owned());
        let parsed = parse_module(&src, mod_id).map_err(|e| {
            SemaError::new(
                format!("In module {mod_name}: {e}"),
                Some(match e {
                    eistla_syntax::SyntaxError::Lex(ref l) => l.span,
                    eistla_syntax::SyntaxError::Parse(ref p) => p.span,
                }),
                Some(mod_name.to_owned()),
            )
        })?;
        if parsed.name != mod_name {
            return Err(SemaError::new(
                format!(
                    "Module name '{}' does not match file module '{mod_name}'",
                    parsed.name
                ),
                Some(parsed.span),
                Some(mod_name.to_owned()),
            ));
        }
        self.modules
            .insert(mod_name.to_owned(), (mod_id, parsed.clone()));
        self.sources.insert(mod_name.to_owned(), src);
        Ok((mod_id, parsed))
    }

    fn visit_extends(&mut self, mod_name: &str, parent: Option<&str>) -> Result<(), SemaError> {
        if self.extern_set.contains(mod_name) {
            return Ok(());
        }
        if parent.is_some()
            && is_standard_module(mod_name)
            && crate::stdlib_modules::embedded_standard_module_source(mod_name).is_none()
            && (!prefers_local_tla_module(mod_name)
                || self
                    .source
                    .read_module(mod_name)
                    .map_err(|msg| SemaError::new(msg, None, Some(mod_name.to_owned())))?
                    .is_none())
        {
            return Ok(());
        }
        if self.active_stack.iter().any(|m| m == mod_name) {
            return Err(SemaError::new(
                format!("Cyclic module dependency involving module '{mod_name}'"),
                None,
                Some(mod_name.to_owned()),
            ));
        }
        if self.visited_extends.contains(mod_name) {
            return Ok(());
        }

        let (_id, parsed) = self.ensure_parsed(mod_name, parent)?;
        self.active_stack.push(mod_name.to_owned());

        for ext in &parsed.extends {
            self.visit_extends(ext, Some(mod_name))?;
        }
        let mut local_subs = HashSet::new();
        self.scan_module_items(&parsed.items, mod_name, &mut local_subs)?;

        self.active_stack.pop();
        self.visited_extends.insert(mod_name.to_owned());
        self.topo_extends.push(mod_name.to_owned());
        Ok(())
    }

    fn visit_instance_target(&mut self, target: &str, parent: &str) -> Result<(), SemaError> {
        if self.extern_set.contains(target) {
            return Ok(());
        }
        if is_standard_module(target)
            && crate::stdlib_modules::embedded_standard_module_source(target).is_none()
            && (!prefers_local_tla_module(target)
                || self
                    .source
                    .read_module(target)
                    .map_err(|msg| SemaError::new(msg, None, Some(target.to_owned())))?
                    .is_none())
        {
            return Ok(());
        }
        if self.active_stack.iter().any(|m| m == target) {
            return Err(SemaError::new(
                format!("Cyclic module dependency involving INSTANCE '{target}'"),
                None,
                Some(target.to_owned()),
            ));
        }
        if self.modules.contains_key(target) {
            return Ok(());
        }
        let (_id, parsed) = self.ensure_parsed(target, Some(parent))?;
        self.active_stack.push(target.to_owned());
        for ext in &parsed.extends {
            self.visit_instance_target(ext, target)?;
        }
        let mut local_subs = HashSet::new();
        self.scan_module_items(&parsed.items, target, &mut local_subs)?;
        self.active_stack.pop();
        Ok(())
    }

    fn scan_module_items(
        &mut self,
        items: &[ModuleItem],
        parent_mod: &str,
        local_subs: &mut HashSet<String>,
    ) -> Result<(), SemaError> {
        for item in items {
            match item {
                ModuleItem::Submodule(sub) => {
                    for ext in &sub.extends {
                        if !local_subs.contains(ext) {
                            self.visit_instance_target(ext, parent_mod)?;
                        }
                    }
                    let mut child_subs = local_subs.clone();
                    self.scan_module_items(&sub.items, parent_mod, &mut child_subs)?;
                    local_subs.insert(sub.name.clone());
                }
                ModuleItem::Instance(inst) => {
                    if !local_subs.contains(&inst.target_module) {
                        self.visit_instance_target(&inst.target_module, parent_mod)?;
                    }
                    for (_, rhs, _) in &inst.substitutions {
                        self.scan_expr_instances(rhs, parent_mod, local_subs)?;
                    }
                }
                ModuleItem::OpDef(def) => {
                    self.scan_expr_instances(&def.body, parent_mod, local_subs)?;
                }
                ModuleItem::FuncDef(fdef) => {
                    for b in &fdef.binders {
                        if let Some(s) = &b.set {
                            self.scan_expr_instances(s, parent_mod, local_subs)?;
                        }
                    }
                    self.scan_expr_instances(&fdef.body, parent_mod, local_subs)?;
                }
                ModuleItem::Assume(assume) => {
                    self.scan_expr_instances(&assume.expr, parent_mod, local_subs)?;
                }
                ModuleItem::Theorem(thm) => {
                    self.scan_theorem_stmt_instances(&thm.stmt, parent_mod, local_subs)?;
                    if let Some(proof) = &thm.proof {
                        self.scan_proof_instances(proof, parent_mod, local_subs)?;
                    }
                }
                ModuleItem::UseHide(uh) => {
                    self.scan_use_hide_instances(uh, parent_mod, local_subs)?;
                }
                ModuleItem::Constants(..)
                | ModuleItem::Variables(..)
                | ModuleItem::Recursive(..) => {}
            }
        }
        Ok(())
    }

    fn scan_theorem_stmt_instances(
        &mut self,
        stmt: &TheoremStmtAst,
        parent_mod: &str,
        local_subs: &HashSet<String>,
    ) -> Result<(), SemaError> {
        match stmt {
            TheoremStmtAst::Expr(e) => self.scan_expr_instances(e, parent_mod, local_subs),
            TheoremStmtAst::AssumeProve { assumes, prove, .. } => {
                for a in assumes {
                    match a {
                        AssumableAst::New { set: Some(s), .. } => {
                            self.scan_expr_instances(s, parent_mod, local_subs)?;
                        }
                        AssumableAst::New { set: None, .. } => {}
                        AssumableAst::Expr { expr, .. } => {
                            self.scan_expr_instances(expr, parent_mod, local_subs)?;
                        }
                        AssumableAst::Sequent(inner) => {
                            self.scan_theorem_stmt_instances(inner, parent_mod, local_subs)?;
                        }
                    }
                }
                self.scan_theorem_stmt_instances(prove, parent_mod, local_subs)
            }
        }
    }

    fn scan_use_hide_instances(
        &mut self,
        uh: &UseHideAst,
        parent_mod: &str,
        local_subs: &HashSet<String>,
    ) -> Result<(), SemaError> {
        self.scan_proof_facts_defs_instances(&uh.facts, &uh.defs, parent_mod, local_subs)
    }

    fn scan_proof_facts_defs_instances(
        &mut self,
        facts: &[ProofFactAst],
        defs: &[ProofDefRefAst],
        parent_mod: &str,
        local_subs: &HashSet<String>,
    ) -> Result<(), SemaError> {
        for f in facts {
            if let ProofFactAst::Expr(e) = f {
                self.scan_expr_instances(e, parent_mod, local_subs)?;
            }
        }
        for d in defs {
            if let ProofDefRefAst::Expr(e) = d {
                self.scan_expr_instances(e, parent_mod, local_subs)?;
            }
        }
        Ok(())
    }

    fn scan_proof_instances(
        &mut self,
        proof: &ProofAst,
        parent_mod: &str,
        local_subs: &HashSet<String>,
    ) -> Result<(), SemaError> {
        match proof {
            ProofAst::Obvious(_) | ProofAst::Omitted(_) => Ok(()),
            ProofAst::By { facts, defs, .. } => {
                self.scan_proof_facts_defs_instances(facts, defs, parent_mod, local_subs)
            }
            ProofAst::Steps { steps, .. } => {
                for step in steps {
                    match &step.body {
                        ProofStepBodyAst::Qed => {}
                        ProofStepBodyAst::Suffices(st) | ProofStepBodyAst::Stmt(st) => {
                            self.scan_theorem_stmt_instances(st, parent_mod, local_subs)?;
                        }
                        ProofStepBodyAst::Pick { binders, body } => {
                            for b in binders {
                                if let Some(s) = &b.set {
                                    self.scan_expr_instances(s, parent_mod, local_subs)?;
                                }
                            }
                            self.scan_expr_instances(body, parent_mod, local_subs)?;
                        }
                        ProofStepBodyAst::Case(e) | ProofStepBodyAst::Have(e) => {
                            self.scan_expr_instances(e, parent_mod, local_subs)?;
                        }
                        ProofStepBodyAst::Take(binders) => {
                            for b in binders {
                                if let Some(s) = &b.set {
                                    self.scan_expr_instances(s, parent_mod, local_subs)?;
                                }
                            }
                        }
                        ProofStepBodyAst::Witness(exprs) => {
                            for e in exprs {
                                self.scan_expr_instances(e, parent_mod, local_subs)?;
                            }
                        }
                        ProofStepBodyAst::Define(items) => {
                            for item in items {
                                match item {
                                    ProofDefineItemAst::OpDef(op) => {
                                        self.scan_expr_instances(&op.body, parent_mod, local_subs)?;
                                    }
                                    ProofDefineItemAst::FuncDef(fdef) => {
                                        for b in &fdef.binders {
                                            if let Some(s) = &b.set {
                                                self.scan_expr_instances(
                                                    s, parent_mod, local_subs,
                                                )?;
                                            }
                                        }
                                        self.scan_expr_instances(
                                            &fdef.body, parent_mod, local_subs,
                                        )?;
                                    }
                                }
                            }
                        }
                        ProofStepBodyAst::Use(uh) | ProofStepBodyAst::Hide(uh) => {
                            self.scan_use_hide_instances(uh, parent_mod, local_subs)?;
                        }
                    }
                    if let Some(sub) = &step.subproof {
                        self.scan_proof_instances(sub, parent_mod, local_subs)?;
                    }
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn scan_expr_instances(
        &mut self,
        expr: &Expr,
        parent_mod: &str,
        local_subs: &HashSet<String>,
    ) -> Result<(), SemaError> {
        match expr {
            Expr::Bool(..)
            | Expr::Int(..)
            | Expr::Real(..)
            | Expr::Str(..)
            | Expr::Ident(..)
            | Expr::At(..)
            | Expr::StepRef { .. } => Ok(()),
            Expr::Paren(inner, _)
            | Expr::Prime(inner, _)
            | Expr::Unary { expr: inner, .. }
            | Expr::UserPostfix { expr: inner, .. }
            | Expr::FieldAccess { record: inner, .. }
            | Expr::Qualified { module: inner, .. }
            | Expr::Labeled { expr: inner, .. }
            | Expr::TempForall { body: inner, .. }
            | Expr::TempExists { body: inner, .. } => {
                self.scan_expr_instances(inner, parent_mod, local_subs)
            }
            Expr::Tuple(items, _)
            | Expr::SetEnum(items, _)
            | Expr::Cross(items, _)
            | Expr::Junction { items, .. } => {
                for it in items {
                    self.scan_expr_instances(it, parent_mod, local_subs)?;
                }
                Ok(())
            }
            Expr::BinOp { lhs, rhs, .. }
            | Expr::ActionCompose(lhs, rhs, _)
            | Expr::WhilePlus(lhs, rhs, _)
            | Expr::FuncSet {
                domain: lhs,
                codomain: rhs,
                ..
            }
            | Expr::BoxAction {
                action: lhs,
                vars: rhs,
                ..
            }
            | Expr::AngleAction {
                action: lhs,
                vars: rhs,
                ..
            }
            | Expr::WeakFairness {
                vars: lhs,
                action: rhs,
                ..
            }
            | Expr::StrongFairness {
                vars: lhs,
                action: rhs,
                ..
            } => {
                self.scan_expr_instances(lhs, parent_mod, local_subs)?;
                self.scan_expr_instances(rhs, parent_mod, local_subs)
            }
            Expr::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                self.scan_expr_instances(cond, parent_mod, local_subs)?;
                self.scan_expr_instances(then_br, parent_mod, local_subs)?;
                self.scan_expr_instances(else_br, parent_mod, local_subs)
            }
            Expr::Case { arms, other, .. } => {
                for (c, v) in arms {
                    self.scan_expr_instances(c, parent_mod, local_subs)?;
                    self.scan_expr_instances(v, parent_mod, local_subs)?;
                }
                if let Some(o) = other {
                    self.scan_expr_instances(o, parent_mod, local_subs)?;
                }
                Ok(())
            }
            Expr::RecordCtor(fields, _) | Expr::RecordSet(fields, _) => {
                for (_, e) in fields {
                    self.scan_expr_instances(e, parent_mod, local_subs)?;
                }
                Ok(())
            }
            Expr::FuncApp { func: f, args, .. }
            | Expr::Call {
                callee: f, args, ..
            } => {
                self.scan_expr_instances(f, parent_mod, local_subs)?;
                for a in args {
                    self.scan_expr_instances(a, parent_mod, local_subs)?;
                }
                Ok(())
            }
            Expr::Except { base, updates, .. } => {
                self.scan_expr_instances(base, parent_mod, local_subs)?;
                for u in updates {
                    for step in &u.path {
                        if let eistla_syntax::ast::ExceptStepAst::Index(es, _) = step {
                            for e in es {
                                self.scan_expr_instances(e, parent_mod, local_subs)?;
                            }
                        }
                    }
                    self.scan_expr_instances(&u.value, parent_mod, local_subs)?;
                }
                Ok(())
            }
            Expr::SetFilter { binder, pred, .. }
            | Expr::Choose {
                binder, body: pred, ..
            } => {
                if let Some(s) = &binder.set {
                    self.scan_expr_instances(s, parent_mod, local_subs)?;
                }
                self.scan_expr_instances(pred, parent_mod, local_subs)
            }
            Expr::SetMap {
                expr: body,
                binders,
                ..
            }
            | Expr::FuncCtor { binders, body, .. }
            | Expr::Forall { binders, body, .. }
            | Expr::Exists { binders, body, .. } => {
                for b in binders {
                    if let Some(s) = &b.set {
                        self.scan_expr_instances(s, parent_mod, local_subs)?;
                    }
                }
                self.scan_expr_instances(body, parent_mod, local_subs)
            }
            Expr::Lambda { body, .. } => self.scan_expr_instances(body, parent_mod, local_subs),
            Expr::Let { defs, body, .. } => {
                for d in defs {
                    match d {
                        LetDefAst::Op(op) => {
                            self.scan_expr_instances(&op.body, parent_mod, local_subs)?;
                        }
                        LetDefAst::FuncDef(fdef) => {
                            for b in &fdef.binders {
                                if let Some(s) = &b.set {
                                    self.scan_expr_instances(s, parent_mod, local_subs)?;
                                }
                            }
                            self.scan_expr_instances(&fdef.body, parent_mod, local_subs)?;
                        }
                        LetDefAst::Instance(inst) => {
                            if !local_subs.contains(&inst.target_module) {
                                self.visit_instance_target(&inst.target_module, parent_mod)?;
                            }
                            for (_, rhs, _) in &inst.substitutions {
                                self.scan_expr_instances(rhs, parent_mod, local_subs)?;
                            }
                        }
                        LetDefAst::Recursive(..) => {}
                    }
                }
                self.scan_expr_instances(body, parent_mod, local_subs)
            }
        }
    }
}
