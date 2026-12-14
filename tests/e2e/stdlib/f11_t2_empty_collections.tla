---- MODULE f11_t2_empty_collections ----
EXTENDS SequencesExt, FiniteSetsExt, BagsExt, Bags, Folds, Naturals

VARIABLE x

Add(a, b) == a + b
Id(e) == e
AlwaysTrue(e) == TRUE
PickOne(s) == CHOOSE e \in s : TRUE

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ Reverse(<<>>) = <<>>
    /\ ToSet(<<>>) = {}
    /\ SelectInSeq(<<>>, LAMBDA e : e > 0) = 0
    /\ Quantify({}, AlwaysTrue) = 0
    /\ FoldSet(Add, 42, {}) = 42
    /\ FoldBag(Add, 10, EmptyBag) = 10
    /\ MapThenFoldSet(Add, 7, Id, PickOne, {}) = 7
====
