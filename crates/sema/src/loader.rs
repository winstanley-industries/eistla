//! Flat directory TLA+ module loader with diamond `EXTENDS` deduplication.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use eistla_ir::ModuleId;
use eistla_syntax::ast::ModuleItem;
use eistla_syntax::{Module, parse_module};

use crate::SemaError;

/// Standard TLA+ built-in modules resolved without `.tla` files on disk.
pub const STANDARD_MODULES: &[&str] = &["Naturals", "Integers", "FiniteSets", "Sequences", "TLC"];

/// Returns `true` if `name` is a built-in TLA+ standard module.
#[must_use]
pub fn is_standard_module(name: &str) -> bool {
    STANDARD_MODULES.contains(&name)
}

/// Loaded and parsed module AST graph ready for semantic lowering.
#[derive(Clone, Debug)]
pub struct LoadedModuleGraph {
    pub root_module: String,
    pub module_names: Vec<String>,
    pub modules: HashMap<String, (ModuleId, Module)>,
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
        topo_extends: Vec::new(),
        visited_extends: HashSet::new(),
        active_stack: Vec::new(),
    };
    loader.visit_extends(root_module, None)?;
    Ok(LoadedModuleGraph {
        root_module: root_module.to_owned(),
        module_names: loader.module_names,
        modules: loader.modules,
        topo_extends: loader.topo_extends,
    })
}

struct GraphLoader<'a> {
    source: &'a dyn ModuleSource,
    extern_set: HashSet<&'a str>,
    module_names: Vec<String>,
    modules: HashMap<String, (ModuleId, Module)>,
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
        let text = self
            .source
            .read_module(mod_name)
            .map_err(|msg| SemaError::new(msg, None, Some(mod_name.to_owned())))?;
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
        Ok((mod_id, parsed))
    }

    fn visit_extends(&mut self, mod_name: &str, parent: Option<&str>) -> Result<(), SemaError> {
        if is_standard_module(mod_name) || self.extern_set.contains(mod_name) {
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
        for item in &parsed.items {
            if let ModuleItem::Instance(inst) = item {
                self.visit_instance_target(&inst.target_module, mod_name)?;
            }
        }

        self.active_stack.pop();
        self.visited_extends.insert(mod_name.to_owned());
        self.topo_extends.push(mod_name.to_owned());
        Ok(())
    }

    fn visit_instance_target(&mut self, target: &str, parent: &str) -> Result<(), SemaError> {
        if is_standard_module(target) || self.extern_set.contains(target) {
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
        for item in &parsed.items {
            if let ModuleItem::Instance(inst) = item {
                self.visit_instance_target(&inst.target_module, target)?;
            }
        }
        self.active_stack.pop();
        Ok(())
    }
}
