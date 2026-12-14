//! Clean-room embedded standard & `CommunityModules` definitions and builtin mappings.

use eistla_ir::BuiltinOp;

/// Embedded clean-room TLA+ module sources for M2.2.1 `CommunityModules`.
///
/// Serving these directly from `eistla-sema` ensures mounted disk `.tla` files
/// never shadow optimized `BuiltinOp` lowerings while preserving exact TLA+
/// `EXTENDS` vs `LOCAL INSTANCE` scoping and `INSTANCE WITH` support.
#[must_use]
pub(crate) fn embedded_standard_module_source(name: &str) -> Option<&'static str> {
    Some(match name {
        "Toolbox" => MOD_TOOLBOX,
        "TLCExt" => MOD_TLC_EXT,
        "Json" => MOD_JSON,
        "CBOR" => MOD_CBOR,
        "IOUtils" => MOD_IO_UTILS,
        "CSV" => MOD_CSV,
        "SVG" => MOD_SVG,
        "GraphViz" => MOD_GRAPH_VIZ,
        "Statistics" => MOD_STATISTICS,
        "ShiViz" => MOD_SHIVIZ,
        "Folds" => MOD_FOLDS,
        "Functions" => MOD_FUNCTIONS,
        "FiniteSetsExt" => MOD_FINITE_SETS_EXT,
        "BagsExt" => MOD_BAGS_EXT,
        "SequencesExt" => MOD_SEQUENCES_EXT,
        "Relation" => MOD_RELATION,
        "Bitwise" => MOD_BITWISE,
        "Combinatorics" => MOD_COMBINATORICS,
        "DyadicRationals" => MOD_DYADIC_RATIONALS,
        "VectorClocks" => MOD_VECTOR_CLOCKS,
        "Graphs" => MOD_GRAPHS,
        "UndirectedGraphs" => MOD_UNDIRECTED_GRAPHS,
        "HTML" => MOD_HTML,
        "Quorum" => MOD_QUORUM,
        "DifferentialEquations" => MOD_DIFFERENTIAL_EQUATIONS,
        "FiniteSetsExtTheorems" => MOD_FINITE_SETS_EXT_THEOREMS,
        "FiniteSetsExtTheorems_proofs" => MOD_FINITE_SETS_EXT_THEOREMS_PROOFS,
        "FoldsTheorems" => MOD_FOLDS_THEOREMS,
        "FoldsTheorems_proofs" => MOD_FOLDS_THEOREMS_PROOFS,
        "FunctionTheorems" => MOD_FUNCTION_THEOREMS,
        "FunctionTheorems_proofs" => MOD_FUNCTION_THEOREMS_PROOFS,
        "GraphTheorems" => MOD_GRAPH_THEOREMS,
        "GraphTheorems_proofs" => MOD_GRAPH_THEOREMS_PROOFS,
        "QuorumTheorems" => MOD_QUORUM_THEOREMS,
        "QuorumTheorems_proofs" => MOD_QUORUM_THEOREMS_PROOFS,
        "SequencesExtTheorems" => MOD_SEQUENCES_EXT_THEOREMS,
        "SequencesExtTheorems_proofs" => MOD_SEQUENCES_EXT_THEOREMS_PROOFS,
        _ => return None,
    })
}

/// Returns `true` if `name` is served from [`embedded_standard_module_source`].
#[must_use]
pub(crate) fn is_embedded_standard_module(name: &str) -> bool {
    embedded_standard_module_source(name).is_some()
}

pub(crate) type HoBuiltinInfo = (BuiltinOp, usize, &'static [(usize, usize)]);

/// Maps `(std_module_name, operator_name)` to `(BuiltinOp, total_arity, ho_param_arities)`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(crate) fn std_module_builtin_override(mod_name: &str, op_name: &str) -> Option<HoBuiltinInfo> {
    Some(match (mod_name, op_name) {
        ("Folds", "MapThenFoldSet") => (BuiltinOp::MapThenFoldSet, 5, &[(0, 2), (2, 1), (3, 1)]),

        ("FiniteSetsExt", "FoldSet") => (BuiltinOp::FoldSet, 3, &[(0, 2)]),
        ("FiniteSetsExt", "Quantify") => (BuiltinOp::Quantify, 2, &[(1, 1)]),
        ("FiniteSetsExt", "kSubset") => (BuiltinOp::KSubset, 2, &[]),
        ("FiniteSetsExt", "ChooseUnique") => (BuiltinOp::ChooseUnique, 2, &[(1, 1)]),

        ("BagsExt", "FoldBag") => (BuiltinOp::FoldBag, 3, &[(0, 2)]),
        ("BagsExt", "MapThenFoldBag") => (BuiltinOp::MapThenFoldBag, 5, &[(0, 2), (2, 1), (3, 1)]),

        ("Functions", "IsInjective") => (BuiltinOp::IsInjective, 1, &[]),
        ("Functions", "AntiFunction") => (BuiltinOp::AntiFunction, 1, &[]),
        ("Functions", "FoldFunction") => (BuiltinOp::FoldFunction, 3, &[(0, 2)]),
        ("Functions", "FoldFunctionOnSet") => (BuiltinOp::FoldFunctionOnSet, 4, &[(0, 2)]),

        ("SequencesExt", "Cons") => (BuiltinOp::Cons, 2, &[]),
        ("SequencesExt", "SetToSeq") => (BuiltinOp::SetToSeq, 1, &[]),
        ("SequencesExt", "SetToSeqs") => (BuiltinOp::SetToSeqs, 1, &[]),
        ("SequencesExt", "Contains") => (BuiltinOp::Contains, 2, &[]),
        ("SequencesExt", "SelectInSeq") => (BuiltinOp::SelectInSeq, 2, &[(1, 1)]),
        ("SequencesExt", "SelectInSubSeq") => (BuiltinOp::SelectInSubSeq, 4, &[(3, 1)]),
        ("SequencesExt", "SelectLastInSeq") => (BuiltinOp::SelectLastInSeq, 2, &[(1, 1)]),
        ("SequencesExt", "SelectLastInSubSeq") => (BuiltinOp::SelectLastInSubSeq, 4, &[(3, 1)]),
        ("SequencesExt", "InsertAt") => (BuiltinOp::InsertAt, 3, &[]),
        ("SequencesExt", "RemoveFirst") => (BuiltinOp::RemoveFirst, 2, &[]),
        ("SequencesExt", "RemoveFirstMatch") => (BuiltinOp::RemoveFirstMatch, 2, &[(1, 1)]),
        ("SequencesExt", "IsPrefix") => (BuiltinOp::IsPrefix, 2, &[]),
        ("SequencesExt", "IsStrictPrefix") => (BuiltinOp::IsStrictPrefix, 2, &[]),
        ("SequencesExt", "IsSuffix") => (BuiltinOp::IsSuffix, 2, &[]),
        ("SequencesExt", "IsStrictSuffix") => (BuiltinOp::IsStrictSuffix, 2, &[]),
        ("SequencesExt", "LongestCommonPrefix") => (BuiltinOp::LongestCommonPrefix, 1, &[]),
        ("SequencesExt", "FoldSeq") => (BuiltinOp::FoldSeq, 3, &[(0, 2)]),
        ("SequencesExt", "FoldLeft") => (BuiltinOp::FoldLeft, 3, &[(0, 2)]),
        ("SequencesExt", "FoldRight") => (BuiltinOp::FoldRight, 3, &[(0, 2)]),
        ("SequencesExt", "FoldLeftDomain") => (BuiltinOp::FoldLeftDomain, 3, &[(0, 2)]),
        ("SequencesExt", "FoldRightDomain") => (BuiltinOp::FoldRightDomain, 3, &[(0, 2)]),
        ("SequencesExt", "Suffixes") => (BuiltinOp::Suffixes, 1, &[]),
        ("SequencesExt", "AllSubSeqs") => (BuiltinOp::AllSubSeqs, 1, &[]),
        ("SequencesExt", "ReplaceFirstSubSeq") => (BuiltinOp::ReplaceFirstSubSeq, 3, &[]),
        ("SequencesExt", "ReplaceAllSubSeqs") => (BuiltinOp::ReplaceAllSubSeqs, 3, &[]),

        ("Relation", "TransitiveClosure") => (BuiltinOp::RelationTransitiveClosure, 2, &[]),

        ("Bitwise", "&") => (BuiltinOp::BitwiseAnd, 2, &[]),
        ("Bitwise", "|") => (BuiltinOp::BitwiseOr, 2, &[]),
        ("Bitwise", "^^") => (BuiltinOp::BitwiseXor, 2, &[]),
        ("Bitwise", "Not") => (BuiltinOp::BitwiseNot, 1, &[]),
        ("Bitwise", "shiftR") => (BuiltinOp::BitwiseShiftR, 2, &[]),

        ("Combinatorics", "choose") => (BuiltinOp::CombinatoricsChoose, 2, &[]),

        ("DyadicRationals", "Reduce") => (BuiltinOp::DyadicReduce, 1, &[]),

        ("VectorClocks", "CausalOrder") => (BuiltinOp::CausalOrder, 4, &[(1, 1), (2, 1), (3, 1)]),

        ("Graphs", "SimplePath") => (BuiltinOp::GraphsSimplePath, 1, &[]),
        ("Graphs", "AreConnectedIn") => (BuiltinOp::GraphsAreConnectedIn, 3, &[]),
        ("Graphs", "IsStronglyConnected") => (BuiltinOp::GraphsIsStronglyConnected, 1, &[]),

        ("UndirectedGraphs", "SimplePath") => (BuiltinOp::UndirectedSimplePath, 1, &[]),
        ("UndirectedGraphs", "AreConnectedIn") => (BuiltinOp::UndirectedAreConnectedIn, 3, &[]),
        ("UndirectedGraphs", "ConnectedComponents") => {
            (BuiltinOp::UndirectedConnectedComponents, 1, &[])
        }

        ("Toolbox", "_TETrace") => (BuiltinOp::ToolboxTETrace, 0, &[]),
        ("Toolbox", "_TEPosition") => (BuiltinOp::ToolboxTEPosition, 0, &[]),

        ("TLCExt", "TLCFP") => (BuiltinOp::TLCFP, 1, &[]),
        ("TLCExt", "TLCDefer") => (BuiltinOp::TLCDefer, 1, &[]),
        ("TLCExt", "AssertEq") => (BuiltinOp::AssertEq, 2, &[]),
        ("TLCExt", "AssertError") => (BuiltinOp::AssertError, 2, &[]),
        ("TLCExt", "TLCNoOp") => (BuiltinOp::TLCNoOp, 1, &[]),
        ("TLCExt", "TLCModelValue") => (BuiltinOp::TLCModelValue, 1, &[]),
        ("TLCExt", "TLCGetOrDefault") => (BuiltinOp::TLCGetOrDefault, 2, &[]),
        ("TLCExt", "Trace") => (BuiltinOp::Trace, 0, &[]),
        ("TLCExt", "ToTrace") => (BuiltinOp::ToTrace, 1, &[]),
        ("TLCExt", "CounterExample") => (BuiltinOp::CounterExample, 0, &[]),
        ("TLCExt", "PickSuccessor") => (BuiltinOp::PickSuccessor, 1, &[]),
        ("TLCExt", "TLCCache") => (BuiltinOp::TLCCache, 2, &[]),

        ("Json", "ToJson") => (BuiltinOp::ToJson, 1, &[]),
        ("Json", "ToJsonArray") => (BuiltinOp::ToJsonArray, 1, &[]),
        ("Json", "ToJsonObject") => (BuiltinOp::ToJsonObject, 1, &[]),
        ("Json", "JsonSerialize") => (BuiltinOp::JsonSerialize, 2, &[]),
        ("Json", "JsonDeserialize") => (BuiltinOp::JsonDeserialize, 1, &[]),
        ("Json", "ndJsonSerialize") => (BuiltinOp::NdJsonSerialize, 2, &[]),
        ("Json", "ndJsonDeserialize") => (BuiltinOp::NdJsonDeserialize, 1, &[]),

        ("CBOR", "ToCBOR") => (BuiltinOp::ToCBOR, 1, &[]),
        ("CBOR", "FromCBOR") => (BuiltinOp::FromCBOR, 1, &[]),
        ("CBOR", "CBORSerialize") => (BuiltinOp::CBORSerialize, 2, &[]),
        ("CBOR", "CBORDeserialize") => (BuiltinOp::CBORDeserialize, 1, &[]),

        ("IOUtils", "IOSerialize") => (BuiltinOp::IOSerialize, 3, &[]),
        ("IOUtils", "IODeserialize") => (BuiltinOp::IODeserialize, 2, &[]),
        ("IOUtils", "Serialize") => (BuiltinOp::Serialize, 3, &[]),
        ("IOUtils", "Deserialize") => (BuiltinOp::Deserialize, 2, &[]),
        ("IOUtils", "IOExec") => (BuiltinOp::IOExec, 1, &[]),
        ("IOUtils", "IOEnvExec") => (BuiltinOp::IOEnvExec, 2, &[]),
        ("IOUtils", "IOExecTemplate") => (BuiltinOp::IOExecTemplate, 2, &[]),
        ("IOUtils", "IOEnvExecTemplate") => (BuiltinOp::IOEnvExecTemplate, 3, &[]),
        ("IOUtils", "IOEnv") => (BuiltinOp::IOEnv, 0, &[]),
        ("IOUtils", "atoi") => (BuiltinOp::Atoi, 1, &[]),

        ("CSV", "CSVWrite") => (BuiltinOp::CSVWrite, 3, &[]),
        ("CSV", "CSVWriteRecord") => (BuiltinOp::CSVWriteRecord, 4, &[]),
        ("CSV", "CSVRead") => (BuiltinOp::CSVRead, 3, &[]),
        ("CSV", "CSVRecords") => (BuiltinOp::CSVRecords, 1, &[]),

        ("SVG", "SVGElemToString") => (BuiltinOp::SVGElemToString, 1, &[]),
        ("SVG", "NodeOfRingNetwork") => (BuiltinOp::NodeOfRingNetwork, 5, &[]),
        ("SVG", "NodesOfDirectedMultiGraph") => (BuiltinOp::NodesOfDirectedMultiGraph, 3, &[]),
        ("SVG", "PointOnLine") => (BuiltinOp::PointOnLine, 3, &[]),

        ("GraphViz", "DotDiGraph") => (BuiltinOp::DotDiGraph, 3, &[(1, 1), (2, 1)]),

        ("Statistics", "ChiSquare") => (BuiltinOp::ChiSquare, 3, &[]),
        _ => return None,
    })
}

/// Higher-order operator argument slots `(arg_index, required_arity)` for all `BuiltinOp`s.
#[must_use]
pub(crate) const fn builtin_ho_slots(op: BuiltinOp) -> &'static [(usize, usize)] {
    match op {
        BuiltinOp::SortSeq => &[(1, 2)],
        BuiltinOp::BagOfAll => &[(0, 1)],
        BuiltinOp::MapThenFoldSet | BuiltinOp::MapThenFoldBag => &[(0, 2), (2, 1), (3, 1)],
        BuiltinOp::FoldSet
        | BuiltinOp::FoldBag
        | BuiltinOp::FoldFunction
        | BuiltinOp::FoldFunctionOnSet
        | BuiltinOp::FoldSeq
        | BuiltinOp::FoldLeft
        | BuiltinOp::FoldRight
        | BuiltinOp::FoldLeftDomain
        | BuiltinOp::FoldRightDomain => &[(0, 2)],
        BuiltinOp::SelectSeq
        | BuiltinOp::SelectInSeq
        | BuiltinOp::Quantify
        | BuiltinOp::ChooseUnique
        | BuiltinOp::SelectLastInSeq
        | BuiltinOp::RemoveFirstMatch => &[(1, 1)],
        BuiltinOp::SelectInSubSeq | BuiltinOp::SelectLastInSubSeq => &[(3, 1)],
        BuiltinOp::CausalOrder => &[(1, 1), (2, 1), (3, 1)],
        BuiltinOp::DotDiGraph => &[(1, 1), (2, 1)],
        _ => &[],
    }
}

/// Human-readable operator name for `BuiltinOp` diagnostics.
#[must_use]
pub(crate) const fn builtin_op_display_name(op: BuiltinOp) -> &'static str {
    match op {
        BuiltinOp::SelectSeq => "SelectSeq",
        BuiltinOp::SortSeq => "SortSeq",
        BuiltinOp::SelectInSeq => "SelectInSeq",
        BuiltinOp::BagOfAll => "BagOfAll",
        BuiltinOp::MapThenFoldSet => "MapThenFoldSet",
        BuiltinOp::FoldSet => "FoldSet",
        BuiltinOp::Quantify => "Quantify",
        BuiltinOp::ChooseUnique => "ChooseUnique",
        BuiltinOp::FoldBag => "FoldBag",
        BuiltinOp::MapThenFoldBag => "MapThenFoldBag",
        BuiltinOp::FoldFunction => "FoldFunction",
        BuiltinOp::FoldFunctionOnSet => "FoldFunctionOnSet",
        BuiltinOp::SelectInSubSeq => "SelectInSubSeq",
        BuiltinOp::SelectLastInSeq => "SelectLastInSeq",
        BuiltinOp::SelectLastInSubSeq => "SelectLastInSubSeq",
        BuiltinOp::RemoveFirstMatch => "RemoveFirstMatch",
        BuiltinOp::FoldSeq => "FoldSeq",
        BuiltinOp::FoldLeft => "FoldLeft",
        BuiltinOp::FoldRight => "FoldRight",
        BuiltinOp::FoldLeftDomain => "FoldLeftDomain",
        BuiltinOp::FoldRightDomain => "FoldRightDomain",
        BuiltinOp::CausalOrder => "CausalOrder",
        BuiltinOp::DotDiGraph => "DotDiGraph",
        _ => "builtin",
    }
}

const MOD_FOLDS: &str = "\
---- MODULE Folds ----
MapThenFoldSet(op(_, _), base, f(_), choose(_), S) == base
====
";

const MOD_FUNCTIONS: &str = "\
---- MODULE Functions ----
EXTENDS Integers, Folds

Restrict(f, S) == [x \\in S |-> f[x]]

RestrictDomain(f, Test(_)) == Restrict(f, {x \\in DOMAIN f : Test(x)})

RestrictValues(f, Test(_)) == Restrict(f, {x \\in DOMAIN f : Test(f[x])})

IsRestriction(narrow, wide) ==
    /\\ DOMAIN narrow \\subseteq DOMAIN wide
    /\\ \\A x \\in DOMAIN narrow \\cap DOMAIN wide : narrow[x] = wide[x]

Range(f) == {f[x] : x \\in DOMAIN f}

Pointwise(f, g, T(_, _)) == [e \\in DOMAIN f |-> T(f[e], g[e])]

Inverse(f, S, T) == [t \\in T |-> CHOOSE s \\in S : t \\in Range(f) => f[s] = t]

IsInjective(f) == TRUE

AntiFunction(f) == f

Injection(S, T) == {f \\in [S -> T] : IsInjective(f)}

Surjection(S, T) == {f \\in [S -> T] : Range(f) = T}

Bijection(S, T) == Injection(S, T) \\cap Surjection(S, T)

ExistsInjection(S, T) == \\E f \\in [S -> T] : IsInjective(f)

ExistsSurjection(S, T) == \\E f \\in [S -> T] : Range(f) = T

ExistsBijection(S, T) == \\E f \\in [S -> T] : IsInjective(f) /\\ Range(f) = T

FoldFunctionOnSet(op(_, _), base, fun, set) == base

FoldFunction(op(_, _), base, fun) == FoldFunctionOnSet(op, base, fun, DOMAIN fun)

SumFunctionOnSet(fun, set) == FoldFunctionOnSet(LAMBDA x, y : x + y, 0, fun, set)

SumFunction(fun) == FoldFunction(LAMBDA x, y : x + y, 0, fun)
====
";

const MOD_FINITE_SETS_EXT: &str = "\
---- MODULE FiniteSetsExt ----
EXTENDS Integers, FiniteSets, Folds, Functions

FoldSet(op(_, _), base, set) == base

ReduceSet(op(_, _), set, acc) == FoldSet(op, acc, set)

SumSet(set) == FoldSet(LAMBDA x, y : x + y, 0, set)

ProductSet(set) == FoldSet(LAMBDA x, y : x * y, 1, set)

MapThenSumSet(op(_), set) ==
    MapThenFoldSet(LAMBDA x, y : x + y, 0, op, LAMBDA s : CHOOSE e \\in s : TRUE, set)

FlattenSet(S) == UNION S

SymDiff(A, B) == (A \\ B) \\cup (B \\ A)

Quantify(S, P(_)) == 0

kSubset(k, S) == {}

Max(S) == CHOOSE x \\in S : \\A y \\in S : x >= y

Min(S) == CHOOSE x \\in S : \\A y \\in S : x <= y

Choices(Sets) ==
    LET RECURSIVE Go(_)
        Go(rem) ==
            IF rem = {} THEN {{}}
            ELSE LET T == CHOOSE s \\in rem : TRUE
                 IN UNION {{c \\cup {x} : c \\in Go(rem \\ {T})} : x \\in T}
    IN Go(Sets)

ChooseUnique(S, P(_)) == CHOOSE x \\in S : P(x)
====
";

const MOD_BAGS_EXT: &str = "\
---- MODULE BagsExt ----
LOCAL INSTANCE Bags
LOCAL INSTANCE Integers
LOCAL INSTANCE Folds

BagAdd(B, x) ==
    IF x \\in DOMAIN B THEN [B EXCEPT ![x] = @ + 1]
    ELSE B @@ (x :> 1)

BagRemove(B, x) ==
    IF x \\in DOMAIN B THEN
        IF B[x] = 1 THEN [e \\in (DOMAIN B) \\ {x} |-> B[e]]
        ELSE [B EXCEPT ![x] = @ - 1]
    ELSE B

BagRemoveAll(B, x) ==
    IF x \\in DOMAIN B THEN [e \\in (DOMAIN B) \\ {x} |-> B[e]]
    ELSE B

MapThenFoldBag(op(_, _), base, f(_), choose(_), B) == base

FoldBag(op(_, _), base, B) == base

SumBag(B) == FoldBag(LAMBDA x, y : x + y, 0, B)

ProductBag(B) == FoldBag(LAMBDA x, y : x * y, 1, B)
====
";

const MOD_SEQUENCES_EXT: &str = "\
---- MODULE SequencesExt ----
EXTENDS Sequences, Naturals, FiniteSets, FiniteSetsExt, Folds, Functions, Bags, TLC

Cons(elt, seq) == <<elt>> \\o seq

Snoc(elt, seq) == Append(seq, elt)

Front(s) == SubSeq(s, 1, Len(s) - 1)

Last(s) == s[Len(s)]

ToSet(s) == {s[i] : i \\in DOMAIN s}

ToBag(s) == [x \\in Range(s) |-> Cardinality({i \\in DOMAIN s : s[i] = x})]

SetToSeq(S) == <<>>

SetToSeqs(S) == {<<>>}

SetToSortSeq(S, op(_, _)) == SortSeq(SetToSeq(S), op)

SetToAllKPermutations(S) == UNION {SetToSeqs(s) : s \\in SUBSET S}

TupleOf(set, n) == [1..n -> set]

SeqOf(set, n) == UNION {[1..m -> set] : m \\in 0..n}

BoundedSeq(S, n) == SeqOf(S, n)

Contains(s, e) == \\E i \\in 1..Len(s) : s[i] = e

IsSorted(s, op(_, _)) == \\A i, j \\in 1..Len(s) : i < j => op(s[i], s[j])

Reverse(s) == [i \\in 1..Len(s) |-> s[(Len(s) - i) + 1]]

Remove(s, e) == SelectSeq(s, LAMBDA t : t # e)

ReplaceAll(s, old, new) == [i \\in 1..Len(s) |-> IF s[i] = old THEN new ELSE s[i]]

SelectInSeq(seq, Test(_)) == 0

SelectInSubSeq(seq, from, to, Test(_)) == 0

SelectLastInSeq(seq, Test(_)) == 0

SelectLastInSubSeq(seq, from, to, Test(_)) == 0

InsertAt(seq, i, elt) == SubSeq(seq, 1, i - 1) \\o <<elt>> \\o SubSeq(seq, i, Len(seq))

ReplaceAt(s, i, e) == [s EXCEPT ![i] = e]

RemoveAt(s, i) == SubSeq(s, 1, i - 1) \\o SubSeq(s, i + 1, Len(s))

RemoveFirst(seq, elt) == seq

RemoveFirstMatch(seq, Test(_)) == seq

IsPrefix(s, t) == FALSE

IsStrictPrefix(s, t) == FALSE

IsSuffix(s, t) == FALSE

IsStrictSuffix(s, t) == FALSE

Prefixes(s) == {SubSeq(s, 1, l) : l \\in 0..Len(s)}

CommonPrefixes(S) ==
    IF S = {} THEN {}
    ELSE {p \\in Prefixes(CHOOSE s \\in S : TRUE) : \\A t \\in S : IsPrefix(p, t)}

LongestCommonPrefix(S) == <<>>

Suffixes(s) == {}

SeqMod(a, b) == IF a % b = 0 THEN b ELSE a % b

FoldSeq(op(_, _), base, seq) == base

FoldLeft(op(_, _), base, seq) == base

FoldRight(op(_, _), seq, base) == base

FoldLeftDomain(op(_, _), base, seq) == base

FoldRightDomain(op(_, _), seq, base) == base

FlattenSeq(seqs) ==
    IF Len(seqs) = 0 THEN seqs
    ELSE FoldLeft(LAMBDA a, b : a \\o b, Head(seqs), Tail(seqs))

Zip(s, t) ==
    LET m == IF Len(s) < Len(t) THEN Len(s) ELSE Len(t)
    IN [i \\in 1..m |-> <<s[i], t[i]>>]

Interleave(s, t) ==
    CASE Len(s) = Len(t) /\\ Len(s) > 0 -> FlattenSeq([i \\in 1..Len(s) |-> << <<s[i]>>, <<t[i]>> >>])
      [] Len(s) = Len(t) /\\ Len(s) = 0 -> <<>>

SubSeqs(s) ==
    IF Len(s) = 0 THEN {s}
    ELSE {SubSeq(s, i, j) : i \\in 1..Len(s), j \\in 0..Len(s)}

AllSubSeqs(s) == {s}

IndexFirstSubSeq(s, t) ==
    CHOOSE i \\in 1..(Len(t) - Len(s) + 1) :
        /\\ SubSeq(t, i, (i + Len(s)) - 1) = s
        /\\ \\A j \\in 1..(i - 1) : SubSeq(t, j, (j + Len(s)) - 1) # s

ReplaceSubSeqAt(i, r, s, t) ==
    SubSeq(t, 1, i - 1) \\o r \\o SubSeq(t, i + Len(s), Len(t))

ReplaceFirstSubSeq(r, s, t) == t

ReplaceAllSubSeqs(r, s, t) == t
====
";

const MOD_RELATION: &str = "\
---- MODULE Relation ----
EXTENDS Naturals, FiniteSets

IsReflexive(R, S) == \\A x \\in S : R[x, x]

IsReflexiveUnder(op(_, _), S) ==
    IsReflexive([p \\in S \\X S |-> op(p[1], p[2])], S)

IsIrreflexive(R, S) == \\A x \\in S : ~R[x, x]

IsIrreflexiveUnder(op(_, _), S) ==
    IsIrreflexive([p \\in S \\X S |-> op(p[1], p[2])], S)

IsSymmetric(R, S) == \\A x, y \\in S : R[x, y] => R[y, x]

IsSymmetricUnder(op(_, _), S) ==
    IsSymmetric([p \\in S \\X S |-> op(p[1], p[2])], S)

IsAntiSymmetric(R, S) == \\A x, y \\in S : (R[x, y] /\\ R[y, x]) => (x = y)

IsAntiSymmetricUnder(op(_, _), S) ==
    IsAntiSymmetric([p \\in S \\X S |-> op(p[1], p[2])], S)

IsAsymmetric(R, S) == \\A x, y \\in S : R[x, y] => ~R[y, x]

IsAsymmetricUnder(op(_, _), S) ==
    IsAsymmetric([p \\in S \\X S |-> op(p[1], p[2])], S)

IsTransitive(R, S) == \\A x, y, z \\in S : (R[x, y] /\\ R[y, z]) => R[x, z]

IsTransitiveUnder(op(_, _), S) ==
    IsTransitive([p \\in S \\X S |-> op(p[1], p[2])], S)

IsStrictlyPartiallyOrdered(R, S) ==
    IsIrreflexive(R, S) /\\ IsAntiSymmetric(R, S) /\\ IsTransitive(R, S)

IsStrictlyPartiallyOrderedUnder(op(_, _), S) ==
    IsStrictlyPartiallyOrdered([p \\in S \\X S |-> op(p[1], p[2])], S)

IsPartiallyOrdered(R, S) ==
    IsReflexive(R, S) /\\ IsAntiSymmetric(R, S) /\\ IsTransitive(R, S)

IsPartiallyOrderedUnder(op(_, _), S) ==
    IsPartiallyOrdered([p \\in S \\X S |-> op(p[1], p[2])], S)

IsStrictlyTotallyOrdered(R, S) ==
    /\\ IsStrictlyPartiallyOrdered(R, S)
    /\\ \\A x, y \\in S : x # y => (R[x, y] \\/ R[y, x])

IsStrictlyTotallyOrderedUnder(op(_, _), S) ==
    IsStrictlyTotallyOrdered([p \\in S \\X S |-> op(p[1], p[2])], S)

IsTotallyOrdered(R, S) ==
    /\\ IsPartiallyOrdered(R, S)
    /\\ \\A x, y \\in S : R[x, y] \\/ R[y, x]

IsTotallyOrderedUnder(op(_, _), S) ==
    IsTotallyOrdered([p \\in S \\X S |-> op(p[1], p[2])], S)

TransitiveClosure(R, S) == R

ReflexiveTransitiveClosure(R, S) ==
    LET tc == TransitiveClosure(R, S)
    IN [p \\in S \\X S |-> (p[1] = p[2]) \\/ tc[p]]

IsConnected(R, S) ==
    LET rtc == ReflexiveTransitiveClosure(R, S)
    IN \\A x, y \\in S : rtc[x, y]
====
";

const MOD_BITWISE: &str = "\
---- MODULE Bitwise ----
LOCAL INSTANCE Integers

a & b == 0

a | b == 0

a ^^ b == 0

Not(a) == 0

shiftR(n, pos) == 0
====
";

const MOD_COMBINATORICS: &str = "\
---- MODULE Combinatorics ----
EXTENDS Naturals

factorial[n \\in Nat] == IF n = 0 THEN 1 ELSE n * factorial[n - 1]

choose(n, k) == 0
====
";

const MOD_DYADIC_RATIONALS: &str = "\
---- MODULE DyadicRationals ----
LOCAL INSTANCE FiniteSets
LOCAL INSTANCE Integers
LOCAL INSTANCE Sequences
LOCAL INSTANCE FiniteSetsExt
LOCAL INSTANCE TLC

Zero == [num |-> 0, den |-> 1]

One == [num |-> 1, den |-> 1]

IsDyadicRational(r) == \\E i \\in 0..r.den : 2^i = r.den

LOCAL Reduce(p) == p

Add(p, q) ==
    IF p = Zero THEN q
    ELSE LET lcm == Max({p.den, q.den})
         IN Reduce([num |-> p.num * (lcm \\div p.den) + q.num * (lcm \\div q.den), den |-> lcm])

Half(p) == Reduce([num |-> p.num, den |-> 2 * p.den])

PrettyPrint(p) ==
    IF p = Zero THEN \"0\"
    ELSE IF p = One THEN \"1\"
    ELSE ToString(p.num) \\o \"/\" \\o ToString(p.den)
====
";

const MOD_VECTOR_CLOCKS: &str = "\
---- MODULE VectorClocks ----
EXTENDS Naturals, Sequences, Functions

IsCausalOrder(log, clock(_)) ==
    \\/ log = <<>>
    \\/ Len(log) = 1
    \\/ \\A i \\in 2..Len(log) :
        \\A j \\in 1..(i - 1) :
            LET c_i == clock(log[i])
                c_j == clock(log[j])
                keys == (DOMAIN c_i) \\cup (DOMAIN c_j)
            IN ~(\\A k \\in keys :
                   (IF k \\in DOMAIN c_i THEN c_i[k] ELSE 0)
                   <= (IF k \\in DOMAIN c_j THEN c_j[k] ELSE 0))

CausalOrder(log, clock(_), node(_), domain(_)) == log
====
";

const MOD_GRAPHS: &str = "\
---- MODULE Graphs ----
EXTENDS Naturals, Sequences, FiniteSets, SequencesExt, Relation

EmptyGraph == [node |-> {}, edge |-> {}]

Graphs(S) == [node : {S}, edge : SUBSET (S \\X S)]

IsDirectedGraph(G) ==
    /\\ \"node\" \\in DOMAIN G
    /\\ \"edge\" \\in DOMAIN G
    /\\ G = [node |-> G.node, edge |-> G.edge]
    /\\ G.edge \\subseteq (G.node \\X G.node)

DirectedSubgraph(G) ==
    UNION {{[node |-> N, edge |-> E] :
        E \\in SUBSET {e \\in G.edge : e \\in N \\X N}} :
        N \\in SUBSET G.node}

Transpose(G) == [node |-> G.node, edge |-> {<<e[2], e[1]>> : e \\in G.edge}]

IsUndirectedGraph(G) ==
    /\\ IsDirectedGraph(G)
    /\\ \\A e \\in G.edge : <<e[2], e[1]>> \\in G.edge

UndirectedSubgraph(G) == {H \\in DirectedSubgraph(G) : IsUndirectedGraph(H)}

Path(G) ==
    {p \\in Seq(G.node) :
        p # <<>> /\\ \\A i \\in 1..(Len(p) - 1) : <<p[i], p[i + 1]>> \\in G.edge}

SimplePath(G) == {}

AreConnectedIn(m, n, G) == FALSE

IsStronglyConnected(G) == TRUE

ConnectionsIn(G) == [p \\in G.node \\X G.node |-> AreConnectedIn(p[1], p[2], G)]

Successors(G, v) == {m \\in G.node : <<v, m>> \\in G.edge}

AllSuccessors(G, S) == UNION {Successors(G, n) : n \\in S}

Predecessors(G, v) == {m \\in G.node : <<m, v>> \\in G.edge}

AllPredecessors(G, S) == UNION {Predecessors(G, n) : n \\in S}

Ancestors(G, n) == {u \\in G.node : \\E w \\in Predecessors(G, n) : AreConnectedIn(u, w, G)}

Descendants(G, n) == {u \\in G.node : \\E w \\in Successors(G, n) : AreConnectedIn(w, u, G)}

InDegree(G, v) == Cardinality(Predecessors(G, v))

OutDegree(G, v) == Cardinality(Successors(G, v))

Roots(G) == {v \\in G.node : InDegree(G, v) = 0}

Leaves(G) == {v \\in G.node : OutDegree(G, v) = 0}

GraphUnion(G, H) == [node |-> G.node \\cup H.node, edge |-> G.edge \\cup H.edge]

HasCycle(G) == \\E v \\in G.node : v \\in Descendants(G, v)

IsDag(G) == IsDirectedGraph(G) /\\ ~HasCycle(G)

IsTreeWithRoot(G, r) ==
    /\\ IsDirectedGraph(G)
    /\\ r \\in G.node
    /\\ OutDegree(G, r) = 0
    /\\ \\A v \\in G.node \\ {r} : OutDegree(G, v) = 1 /\\ AreConnectedIn(v, r, G)

IsBipartiteWithPartitions(G, A, B) ==
    /\\ A \\cap B = {}
    /\\ G.node \\subseteq (A \\cup B)
    /\\ \\A e \\in G.edge : (e[1] \\in A /\\ e[2] \\in B) \\/ (e[1] \\in B /\\ e[2] \\in A)
====
";

const MOD_UNDIRECTED_GRAPHS: &str = "\
---- MODULE UndirectedGraphs ----
LOCAL INSTANCE Naturals
LOCAL INSTANCE Sequences
LOCAL INSTANCE SequencesExt
LOCAL INSTANCE FiniteSets
LOCAL INSTANCE Folds
LOCAL INSTANCE Functions

UndirectedGraphs(S) ==
    [node : {S}, edge : SUBSET {{s, t} : s, t \\in S}]

IsUndirectedGraph(G) ==
    /\\ \"node\" \\in DOMAIN G
    /\\ \"edge\" \\in DOMAIN G
    /\\ G = [node |-> G.node, edge |-> G.edge]
    /\\ \\A e \\in G.edge : \\E a, b \\in G.node : e = {a, b}

IsLoopFreeUndirectedGraph(G) ==
    /\\ \"node\" \\in DOMAIN G
    /\\ \"edge\" \\in DOMAIN G
    /\\ G = [node |-> G.node, edge |-> G.edge]
    /\\ \\A e \\in G.edge : \\E a, b \\in G.node : a # b /\\ e = {a, b}

UndirectedSubgraph(G) ==
    UNION {{[node |-> N, edge |-> E] :
        E \\in SUBSET {e \\in G.edge : \\E a, b \\in N : e = {a, b}}} :
        N \\in SUBSET G.node}

Path(G) ==
    {p \\in Seq(G.node) :
        p # <<>> /\\ \\A i \\in 1..(Len(p) - 1) : {p[i], p[i + 1]} \\in G.edge}

SimplePath(G) == {}

AreConnectedIn(m, n, G) == FALSE

ConnectedComponents(G) == {}

IsStronglyConnected(G) == ConnectedComponents(G) = {G.node}
====
";

const MOD_HTML: &str = "\
---- MODULE HTML ----
LOCAL INSTANCE Sequences
LOCAL INSTANCE SequencesExt

LOCAL JoinSeq(seq, sep) ==
    FoldLeft(LAMBDA a, b : IF a = \"\" THEN b ELSE a \\o sep \\o b, \"\", seq)

HTMLFill(str, pairs) ==
    FoldLeft(LAMBDA acc, p : ReplaceFirstSubSeq(p[2], p[1], acc), str, pairs)

HTMLAttribute(name, val) == name \\o \": \" \\o val \\o \";\"

HTMLClass(cls, attrs) ==
    JoinSeq(<<cls \\o \" {\", JoinSeq(attrs, \"\\n\"), \"}\">>, \"\\n\")

HTMLDefaultStyle ==
    JoinSeq(
        <<HTMLClass(\".default_grid\", <<HTMLAttribute(\"display\", \"grid\")>>),
          HTMLClass(\".default_box\", <<HTMLAttribute(\"border\", \"1px solid black\")>>),
          HTMLClass(\".default_circle\", <<HTMLAttribute(\"border-radius\", \"50%\")>>)>>,
        \"\\n\")

HTMLStyleSheet(classes) ==
    JoinSeq(
        <<\"<style type=\\\"text/css\\\">\",
          HTMLDefaultStyle,
          JoinSeq(classes, \"\\n\"),
          \"</style>\">>,
        \"\\n\")

HTMLScriptFile(src) == \"<script src=\\\"\" \\o src \\o \"\\\"></script>\"

HTMLScript(lines) == JoinSeq(<<\"<script>\", JoinSeq(lines, \"\\n\"), \"</script>\">>, \"\\n\")

HTMLLink(href, rel) == \"<link href=\\\"\" \\o href \\o \"\\\" rel=\\\"\" \\o rel \\o \"\\\"/>\"

HTMLHeader(title, links, classes) ==
    JoinSeq(
        <<\"<head>\",
          \"<meta charset=\\\"UTF-8\\\">\",
          \"<title>\" \\o title \\o \"</title>\",
          JoinSeq(links, \"\\n\"),
          HTMLStyleSheet(classes),
          \"</head>\">>,
        \"\\n\")

HTMLBody(content) == JoinSeq(<<\"<body>\", content, \"</body>\">>, \"\\n\")

HTMLDocument(header, body, scripts) ==
    JoinSeq(
        <<\"<!DOCTYPE html>\",
          \"<html>\",
          header,
          body,
          JoinSeq(scripts, \"\\n\"),
          \"</html>\">>,
        \"\\n\")

HTMLFrame(id, children) ==
    JoinSeq(<<\"<div id=\\\"\" \\o id \\o \"\\\">\", JoinSeq(children, \"\\n\"), \"</div>\">>, \"\\n\")

HTMLGridContainer(id, classes, children) ==
    JoinSeq(
        <<\"<div id=\\\"\" \\o id \\o \"\\\" class=\\\"default_grid \" \\o JoinSeq(classes, \" \") \\o \"\\\">\",
          JoinSeq(children, \"\\n\"),
          \"</div>\">>,
        \"\\n\")

HTMLBox(id, classes, style, children) ==
    JoinSeq(
        <<\"<div id=\\\"\" \\o id \\o \"\\\" class=\\\"default_box \" \\o JoinSeq(classes, \" \") \\o \"\\\" style=\\\"\" \\o style \\o \"\\\">\",
          JoinSeq(children, \"\\n\"),
          \"</div>\">>,
        \"\\n\")

HTMLCircle(id, classes, style, children) ==
    HTMLBox(id, <<\"default_circle\">> \\o classes, style, children)

HTMLText(id, txt) ==
    JoinSeq(<<\"<span id=\\\"\" \\o id \\o \"\\\">\", txt, \"</span>\">>, \"\\n\")

HTMLSVG(id, viewBox, style, content) ==
    JoinSeq(
        <<\"<svg id=\\\"\" \\o id \\o \"\\\" viewBox=\\\"\" \\o viewBox \\o \"\\\" style=\\\"\" \\o style \\o \"\\\">\",
          content,
          \"</svg>\">>,
        \"\\n\")

HTMLSize(w, h) == JoinSeq(<<HTMLAttribute(\"width\", w), HTMLAttribute(\"height\", h)>>, \" \")

HTMLNewLine == \"<br>\"

HTMLFlexCenterAttributes ==
    JoinSeq(
        <<HTMLAttribute(\"display\", \"flex\"),
          HTMLAttribute(\"align-items\", \"center\"),
          HTMLAttribute(\"justify-content\", \"center\")>>,
        \"\\n\")

HTMLJSLineElems(srcId, dstId) ==
    \"document.getElementById(\\\"\" \\o srcId \\o \"\\\"), document.getElementById(\\\"\" \\o dstId \\o \"\\\")\"

HTMLJSLine(srcId, dstId, color, width) ==
    \"new LeaderLine(\" \\o HTMLJSLineElems(srcId, dstId) \\o \", {color: '\" \\o color \\o \"', size: \" \\o width \\o \"})\"

HTMLJSLineDash(srcId, dstId, color, width) ==
    \"new LeaderLine(\" \\o HTMLJSLineElems(srcId, dstId) \\o \",  {color: '\" \\o color \\o \"', size: \" \\o width \\o \", dash: true})\"

HTMLJSKeyListener(handlers) ==
    JoinSeq(
        <<\"window.onkeyup = function(event) {\",
          \"let key = event.key.toUpperCase();\",
          JoinSeq(handlers, \"\\n\"),
          \"}\">>,
        \"\\n\")

HTMLJSNavigationKey(key, url) ==
    JoinSeq(
        <<\"if(key == '\" \\o key \\o \"'){\",
          \"window.location.replace(\\\"\" \\o url \\o \"\\\");\",
          \"}\">>,
        \"\\n\")
====
";

const MOD_QUORUM: &str = "\
---- MODULE Quorum ----
QuorumSystem(S) ==
    {Q \\in SUBSET (SUBSET S) :
        /\\ Q # {}
        /\\ \\A q1, q2 \\in Q : q1 \\cap q2 # {}
        /\\ \\A q \\in Q, r \\in SUBSET S : q \\subseteq r => r \\in Q}
====
";

const MOD_DIFFERENTIAL_EQUATIONS: &str = "\
---- MODULE DifferentialEquations ----
LOCAL INSTANCE Reals
LOCAL INSTANCE Sequences

LOCAL PosReal == {r \\in Real : r > 0}

LOCAL OpenInterval(a, b) == {r \\in Real : a < r /\\ r < b}

LOCAL Nbhd(r, e) == OpenInterval(r - e, r + e)

LOCAL IsFirstDeriv(df, f) ==
    \\A r \\in DOMAIN f :
        \\A e \\in PosReal :
            \\E d \\in PosReal :
                \\A s \\in (Nbhd(r, d) \\cap DOMAIN f) \\ {r} :
                    ((f[s] - f[r]) / (s - r)) \\in Nbhd(df[r], e)

LOCAL IsDeriv(n, df, f) ==
    \\E ds \\in [0..n -> [DOMAIN f -> Real]] :
        /\\ ds[0] = f
        /\\ ds[n] = df
        /\\ \\A k \\in 1..n : IsFirstDeriv(ds[k], ds[k - 1])

Integrate(D, a, b, InitVals) ==
    LET n == Len(InitVals)
        g == CHOOSE h :
            \\E e \\in PosReal :
                /\\ h \\in [0..n -> [OpenInterval(a - e, b + e) -> Real]]
                /\\ \\A i \\in 1..n :
                    /\\ IsDeriv(i, h[i], h[0])
                    /\\ h[i - 1][a] = InitVals[i]
                /\\ \\A r \\in OpenInterval(a - e, b + e) :
                    D[<<r>> \\o [i \\in 1..(n + 1) |-> h[i - 1][r]]] = 0
    IN [i \\in 1..n |-> g[i - 1][b]]
====
";

const MOD_FINITE_SETS_EXT_THEOREMS: &str = "\
---- MODULE FiniteSetsExtTheorems ----
EXTENDS FiniteSetsExt, FiniteSets, Integers
====
";

const MOD_FINITE_SETS_EXT_THEOREMS_PROOFS: &str = "\
---- MODULE FiniteSetsExtTheorems_proofs ----
EXTENDS FiniteSetsExtTheorems
====
";

const MOD_FOLDS_THEOREMS: &str = "\
---- MODULE FoldsTheorems ----
EXTENDS Folds, FiniteSets
====
";

const MOD_FOLDS_THEOREMS_PROOFS: &str = "\
---- MODULE FoldsTheorems_proofs ----
EXTENDS FoldsTheorems
====
";

const MOD_FUNCTION_THEOREMS: &str = "\
---- MODULE FunctionTheorems ----
EXTENDS Functions, Integers, FiniteSets
====
";

const MOD_FUNCTION_THEOREMS_PROOFS: &str = "\
---- MODULE FunctionTheorems_proofs ----
EXTENDS FunctionTheorems
====
";

const MOD_GRAPH_THEOREMS: &str = "\
---- MODULE GraphTheorems ----
EXTENDS Graphs, Sequences
====
";

const MOD_GRAPH_THEOREMS_PROOFS: &str = "\
---- MODULE GraphTheorems_proofs ----
EXTENDS GraphTheorems
====
";

const MOD_QUORUM_THEOREMS: &str = "\
---- MODULE QuorumTheorems ----
EXTENDS Quorum, Integers, FiniteSets
====
";

const MOD_QUORUM_THEOREMS_PROOFS: &str = "\
---- MODULE QuorumTheorems_proofs ----
EXTENDS QuorumTheorems
====
";

const MOD_SEQUENCES_EXT_THEOREMS: &str = "\
---- MODULE SequencesExtTheorems ----
EXTENDS Sequences, SequencesExt, Functions, Integers, WellFoundedInduction

StrictPrefixesDetermineDef(S, Def(_, _)) ==
    \\A g, h : \\A s \\in Seq(S) :
        (\\A p \\in Seq(S) : IsStrictPrefix(p, s) => g[p] = h[p]) => Def(g, s) = Def(h, s)

StrictSuffixesDetermineDef(S, Def(_, _)) ==
    \\A g, h : \\A s \\in Seq(S) :
        (\\A q \\in Seq(S) : IsStrictSuffix(q, s) => g[q] = h[q]) => Def(g, s) = Def(h, s)

TailInductiveDefHypothesis(f, S, f0, Def(_, _)) ==
    f = CHOOSE g : g = [s \\in Seq(S) |-> IF s = <<>> THEN f0 ELSE Def(g[Tail(s)], s)]

TailInductiveDefConclusion(f, S, f0, Def(_, _)) ==
    f = [s \\in Seq(S) |-> IF s = <<>> THEN f0 ELSE Def(f[Tail(s)], s)]

FrontInductiveDefHypothesis(f, S, f0, Def(_, _)) ==
    f = CHOOSE g : g = [s \\in Seq(S) |-> IF s = <<>> THEN f0 ELSE Def(g[Front(s)], s)]

FrontInductiveDefConclusion(f, S, f0, Def(_, _)) ==
    f = [s \\in Seq(S) |-> IF s = <<>> THEN f0 ELSE Def(f[Front(s)], s)]
====
";

const MOD_SEQUENCES_EXT_THEOREMS_PROOFS: &str = "\
---- MODULE SequencesExtTheorems_proofs ----
EXTENDS SequencesExtTheorems
====
";

const MOD_TOOLBOX: &str = "\
---- MODULE Toolbox ----
_TETrace == <<>>
_TEPosition == 1
====
";

const MOD_TLC_EXT: &str = "\
---- MODULE TLCExt ----
EXTENDS TLC, Sequences

TLCFP(v) == 0
TLCDefer(e) == TRUE
AssertEq(a, b) == a = b
AssertError(err, exp) == FALSE
TLCNoOp(val) == val
TLCModelValue(str) == str
TLCGetOrDefault(key, defaultVal) == defaultVal
Trace == <<>>
ToTrace(ce) == <<>>
CounterExample == [state |-> {}, action |-> {}]
PickSuccessor(exp) == exp
TLCCache(expr, closure) == expr
====
";

const MOD_JSON: &str = "\
---- MODULE Json ----
LOCAL INSTANCE Sequences
LOCAL INSTANCE FiniteSets
LOCAL INSTANCE TLC

ToJson(value) == \"{}\"
ToJsonArray(value) == \"[]\"
ToJsonObject(value) == \"{}\"
JsonSerialize(absoluteFilename, value) == TRUE
JsonDeserialize(absoluteFilename) == <<>>
ndJsonSerialize(absoluteFilename, value) == TRUE
ndJsonDeserialize(absoluteFilename) == <<>>
====
";

const MOD_CBOR: &str = "\
---- MODULE CBOR ----
LOCAL INSTANCE TLC

ToCBOR(value) == <<>>
FromCBOR(bytes) == <<>>
CBORSerialize(absoluteFilename, value) == TRUE
CBORDeserialize(absoluteFilename) == <<>>
====
";

const MOD_IO_UTILS: &str = "\
---- MODULE IOUtils ----
LOCAL INSTANCE TLC
LOCAL INSTANCE Integers
LOCAL INSTANCE Sequences
LOCAL INSTANCE SequencesExt

IOSerialize(val, absoluteFilename, compress) == TRUE
IODeserialize(absoluteFilename, compressed) == <<>>
Serialize(value, dest, options) == [exitValue |-> 0, stdout |-> \"\", stderr |-> \"\"]
Deserialize(src, options) == [exitValue |-> 0, stdout |-> \"\", stderr |-> \"\"]
IOExec(command) == [exitValue |-> 0, stdout |-> \"\", stderr |-> \"\"]
IOEnvExec(env, command) == [exitValue |-> 0, stdout |-> \"\", stderr |-> \"\"]
IOExecTemplate(commandTemplate, parameters) == [exitValue |-> 0, stdout |-> \"\", stderr |-> \"\"]
IOEnvExecTemplate(env, commandTemplate, parameters) == [exitValue |-> 0, stdout |-> \"\", stderr |-> \"\"]
IOEnv == <<>>
atoi(str) == 0

zeroPadN(n, width) ==
    LET s == ToString(n)
        padLen == width - Len(s)
        zeros == [i \\in 1..padLen |-> \"0\"]
    IN FoldLeft(LAMBDA acc, z: acc \\o z, \"\", zeros) \\o s
====
";

const MOD_CSV: &str = "\
---- MODULE CSV ----
LOCAL INSTANCE TLC
LOCAL INSTANCE Integers

CSVWrite(template, val, file) == TRUE
CSVWriteRecord(record, delim, headers, file) == TRUE
CSVRead(columns, delimiter, file) == <<>>
CSVRecords(file) == 0
====
";

const MOD_SVG: &str = "\
---- MODULE SVG ----
LOCAL INSTANCE Naturals
LOCAL INSTANCE Sequences
LOCAL INSTANCE Integers
LOCAL INSTANCE TLC
LOCAL INSTANCE FiniteSets

LOCAL Merge(r1, r2) ==
    LET D1 == DOMAIN r1
        D2 == DOMAIN r2 IN
    [k \\in (D1 \\cup D2) |-> IF k \\in D1 THEN r1[k] ELSE r2[k]]

SVGElem(_name, _attrs, _children, _innerText) ==
    [name |-> _name, attrs |-> _attrs, children |-> _children, innerText |-> _innerText]

Line(x1, y1, x2, y2, attrs) ==
    LET svgAttrs == [x1 |-> ToString(x1), y1 |-> ToString(y1), x2 |-> ToString(x2), y2 |-> ToString(y2)] IN
    SVGElem(\"line\", Merge(svgAttrs, attrs), <<>>, \"\")

Circle(cx, cy, r, attrs) ==
    LET svgAttrs == [cx |-> ToString(cx), cy |-> ToString(cy), r |-> ToString(r)] IN
    SVGElem(\"circle\", Merge(svgAttrs, attrs), <<>>, \"\")

Rect(x, y, w, h, attrs) ==
    LET svgAttrs == [x |-> ToString(x), y |-> ToString(y), width |-> ToString(w), height |-> ToString(h)] IN
    SVGElem(\"rect\", Merge(svgAttrs, attrs), <<>>, \"\")

Text(x, y, text, attrs) ==
    LET svgAttrs == [x |-> ToString(x), y |-> ToString(y)] IN
    SVGElem(\"text\", Merge(svgAttrs, attrs), <<>>, text)

Image(x, y, width, height, href, attrs) ==
    LET svgAttrs == (\"xlink:href\" :> href @@ \"x\" :> ToString(x) @@ \"y\" :> ToString(y) @@ \"width\" :> ToString(width) @@ \"height\" :> ToString(height)) IN
    SVGElem(\"image\", Merge(svgAttrs, attrs), <<>>, \"\")

Group(children, attrs) == SVGElem(\"g\", attrs, children, \"\")

Svg(children, attrs) == SVGElem(\"svg\", attrs, children, \"\")

SVGDoc(children, vbX, vbY, vbW, vbH, attrs) ==
    LET svgAttrs == (\"xmlns:xlink\" :> \"http://www.w3.org/1999/xlink\" @@
                     \"xmlns\" :> \"http://www.w3.org/2000/svg\" @@
                     \"viewBox\" :> ToString(vbX) \\o \" \" \\o ToString(vbY) \\o \" \" \\o ToString(vbW) \\o \" \" \\o ToString(vbH)) IN
    Svg(<<children>>, Merge(svgAttrs, attrs))

SVGElemToString(elem) == \"\"
NodeOfRingNetwork(cx, cy, r, n, m) == [x |-> 0, y |-> 0]
NodesOfDirectedMultiGraph(nodes, edges, options) == [n \\in nodes |-> [x |-> 0, y |-> 0]]
PointOnLine(from, to, segment) == [x |-> 0, y |-> 0]

SVGSerialize(svg, frameNamePrefix, frameNumber) ==
    LET IO == INSTANCE IOUtils IN
    IO!Serialize(
        SVGElemToString(svg),
        frameNamePrefix \\o IO!zeroPadN(frameNumber, 3) \\o \".svg\",
        [format |-> \"TXT\", charset |-> \"UTF-8\",
         openOptions |-> <<\"WRITE\", \"CREATE\", \"TRUNCATE_EXISTING\">>])
====
";

const MOD_GRAPH_VIZ: &str = "\
---- MODULE GraphViz ----
DotDiGraph(G, VL(_), EL(_)) == \"\"
====
";

const MOD_STATISTICS: &str = "\
---- MODULE Statistics ----
EXTENDS Naturals

ChiSquare(expected, actual, alpha) == TRUE
====
";

const MOD_SHIVIZ: &str = "\
---- MODULE ShiViz ----
LOCAL INSTANCE Integers
LOCAL INSTANCE Json
LOCAL INSTANCE TLC
INSTANCE Toolbox

LOCAL FnHost ==
    LET host[i \\in DOMAIN _TETrace] ==
        IF i = 1 THEN \"--\"
        ELSE IF _TETrace[i-1].pc = _TETrace[i].pc
                THEN host[i-1]
                ELSE CHOOSE p \\in DOMAIN _TETrace[i-1].pc :
                            _TETrace[i-1].pc[p] # _TETrace[i].pc[p]
    IN TLCEval(host)

Host == FnHost[_TEPosition]

LOCAL clock(n) ==
    IF n = 1 THEN [p \\in DOMAIN _TETrace[n].pc |-> 0]
    ELSE [p \\in DOMAIN _TETrace[n].pc |-> IF p = FnHost[n] THEN 1 ELSE 0]

LOCAL sum(F, G) ==
    [d \\in DOMAIN F |-> F[d] + G[d]]

LOCAL FnClock ==
    LET vclock[i \\in DOMAIN _TETrace] ==
        IF i = 1
        THEN clock(i)
        ELSE sum(TLCEval(vclock[i-1]), clock(i))
    IN TLCEval(vclock)

Clock == ToJsonObject(FnClock[_TEPosition])
====
";
