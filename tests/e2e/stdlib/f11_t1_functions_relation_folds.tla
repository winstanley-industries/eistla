---- MODULE f11_t1_functions_relation_folds ----
EXTENDS Functions, Relation, Folds, TLC, Naturals

VARIABLE x

Add(a, b) == a + b
Id(e) == e
PickOne(s) == CHOOSE e \in s : TRUE

F == (1 :> 10) @@ (2 :> 20)
R == [p \in {1, 2} \X {1, 2} |-> p[1] = p[2]]

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ Range(F) = {10, 20}
    /\ IsInjective(F)
    /\ FoldFunction(Add, 0, F) = 30
    /\ FoldFunctionOnSet(Add, 0, F, {1}) = 10
    /\ IsReflexive(R, {1, 2})
    /\ IsSymmetric(R, {1, 2})
    /\ IsTransitive(R, {1, 2})
    /\ MapThenFoldSet(Add, 0, Id, PickOne, {1, 2, 3}) = 6
====
