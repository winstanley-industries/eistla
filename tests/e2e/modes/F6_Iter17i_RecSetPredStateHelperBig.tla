---- MODULE F6_Iter17i_RecSetPredStateHelperBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
StateHelper == x
RECURSIVE R(_)
R(k) == IF k <= 1 THEN StateHelper ELSE R(1)
Init == x \in S /\ A = {k \in 1..5000000 : (k = 1 /\ R(k) = m1) \/ k > 1}
Next == \E nx \in S : x' = nx /\ (A' = ({k \in 1..5000000 : (k = 1 /\ R(k) = m1) \/ k > 1})' \/ A' = {k \in 1..5000000 : (k = 1 /\ StateHelper = m1) \/ k > 1})
====
