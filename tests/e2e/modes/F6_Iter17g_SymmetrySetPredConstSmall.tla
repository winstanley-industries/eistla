---- MODULE F6_Iter17g_SymmetrySetPredConstSmall ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init == x \in S /\ A = {k \in 1..3 : (k = 1 /\ x = m1) \/ k > 1}
Next == \E nx \in S : x' = nx /\ (A' = {k \in 1..3 : (k = 1 /\ x' = m1) \/ k > 1} \/ UNCHANGED A)
====
