//! TLC configuration (`.cfg`) AST and constant binding representations.

/// Literal or compound constant value parsed from a `.cfg` file (`C = V`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CfgValue {
    Int(i64),
    Bool(bool),
    Str(String),
    ModelValue(String),
    Set(Vec<CfgValue>),
    Tuple(Vec<CfgValue>),
    Record(Vec<(String, CfgValue)>),
}

/// One directive under `CONSTANT` / `CONSTANTS` in a `.cfg` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstBinding {
    /// `lhs = value`
    Assign {
        lhs: String,
        value: CfgValue,
        line: u32,
    },
    /// `lhs(arg1, ...) = value` (parameterized constant assignment)
    ParamAssign {
        lhs: String,
        args: Vec<CfgValue>,
        value: CfgValue,
        line: u32,
    },
    /// `lhs = [module] value` (module-scoped constant assignment)
    ModAssign {
        lhs: String,
        module: String,
        value: CfgValue,
        line: u32,
    },
    /// `lhs <- rhs` (operator or constant replacement)
    Substitute { lhs: String, rhs: String, line: u32 },
    /// `lhs <- [module] rhs` (module-scoped operator or constant replacement)
    ModSubstitute {
        lhs: String,
        module: String,
        rhs: String,
        line: u32,
    },
}

/// Parsed TLC `.cfg` configuration file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CfgFile {
    pub constants: Vec<ConstBinding>,
    pub init: Option<String>,
    pub next: Option<String>,
    pub specification: Option<String>,
    pub invariants: Vec<String>,
    pub properties: Vec<String>,
    pub symmetry: Option<String>,
    pub constraints: Vec<String>,
    pub action_constraints: Vec<String>,
    pub view: Option<String>,
    pub check_deadlock: Option<bool>,
    pub alias: Option<String>,
    pub postcondition: Option<String>,
    pub type_name: Option<String>,
    pub type_constraint: Option<String>,
    pub terminal: Option<String>,
}
