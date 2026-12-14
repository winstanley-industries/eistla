---- MODULE F6_Iter17h_RecLazyConstMultiHopBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
RECURSIVE R(_, _)
R(k, v) == IF k <= 1 THEN v ELSE R(1, v)
Hop(k, v) == R(k, v)
Init == x \in S /\ f = [k \in 1..5000000 |-> Hop(k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [k \in 1..5000000 |-> Hop(k, x')] \/ f' = ([k \in 1..5000000 |-> Hop(k, x)])' \/ UNCHANGED f)
====
