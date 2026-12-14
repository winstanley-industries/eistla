---- MODULE F6_Iter17g_SymmetrySetPredConstBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init == x \in S /\ A = {k \in 1..5000000 : (k = 1 /\ x = m1) \/ k > 1}
Next == \E nx \in S : x' = nx /\ (A' = {k \in 1..5000000 : (k = 1 /\ x' = m1) \/ k > 1} \/ UNCHANGED A)
====
