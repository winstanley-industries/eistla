---- MODULE F6_Iter17l_TupleKBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5000000 : (k = 1) \/ (m1 = <<k, k + 1>>)}
Next ==
    /\ x' = x
    /\ IF 2 \in A THEN A' = A ELSE A' = A
====
