---- MODULE F6_Iter17l_AtomEqIfNestedBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5000000 : (k = 1) \/ (m1 = IF k > 1 THEN <<k, 1>> ELSE [a |-> k])}
Next ==
    /\ x' = x
    /\ IF 2 \in A THEN A' = A ELSE A' = A
====
