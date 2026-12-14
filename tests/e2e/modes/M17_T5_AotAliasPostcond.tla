---- MODULE M17_T5_AotAliasPostcond ----
EXTENDS Naturals, Sequences, FiniteSets, Bags, SequencesExt, FiniteSetsExt, TLC

VARIABLE items

Init == items = {1, 2}

Next ==
    \/ (items = {1, 2} /\ items' = {1, 2, 3})
    \/ (items = {1, 2, 3} /\ items' = {1, 2})

SafeInv == BagCardinality(SetToBag(items)) <= 3
FailInv == Len(SetToSeq(items)) < 3

AliasView == [
    tag |-> IF Quantify(items, LAMBDA k : k > 2) > 0 THEN "overflow" ELSE "ok",
    card |-> BagCardinality(SetToBag(items))
]

PostOk == TLCGet("distinct") >= 2
====
