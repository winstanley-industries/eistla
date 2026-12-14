---- MODULE F6_Iter17h_RecSetPredMultiHopBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
RECURSIVE R(_, _)
R(k, v) == IF k <= 1 THEN v ELSE R(1, v)
Hop(k, v) == R(k, v)
Init == x \in S /\ A = {k \in 1..5000000 : (k = 1 /\ Hop(k, x) = m1) \/ k > 1}
Next == \E nx \in S : x' = nx /\ (A' = {k \in 1..5000000 : (k = 1 /\ Hop(k, x') = m1) \/ k > 1} \/ A' = ({k \in 1..5000000 : (k = 1 /\ Hop(k, x) = m1) \/ k > 1})')
====
