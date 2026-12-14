---- MODULE F6_Iter17h_LetShadowFreshenBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
Inner(a, b) == IF a = 1 THEN b ELSE m1
Helper(k, v) == LET u == k + 0 IN IF u = 1 THEN v ELSE Inner(u, v)
Init == x \in S /\ f = [k \in 1..5000000 |-> Helper(k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [f EXCEPT ![1] = x'] \/ f' = [k \in 1..5000000 |-> Helper(k, x')])
====
