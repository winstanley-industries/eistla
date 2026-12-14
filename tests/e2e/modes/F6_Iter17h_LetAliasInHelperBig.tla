---- MODULE F6_Iter17h_LetAliasInHelperBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
Helper(k, v) == LET u == k IN IF u = 1 THEN v ELSE m1
Init == x \in S /\ f = [k \in 1..5000000 |-> Helper(k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [f EXCEPT ![1] = x'] \/ f' = [k \in 1..5000000 |-> Helper(k, x')])
====
