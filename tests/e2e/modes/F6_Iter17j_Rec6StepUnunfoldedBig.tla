---- MODULE F6_Iter17j_Rec6StepUnunfoldedBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
RECURSIVE R(_, _)
R(k, v) == IF k <= 0 THEN v ELSE R(k - 1, v)
Init == x \in S /\ A = {k \in 1..5000000 : (k = 1 /\ R(6, x) = m1) \/ k > 1}
Next == \E nx \in S : x' = nx /\ (A' = {k \in 1..5000000 : (k = 1 /\ R(6, x') = m1) \/ k > 1} \/ UNCHANGED A)
====
