---- MODULE F6_Iter17d_NestedSetPredGt1MBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
Sub == {n \in 1..5000000 : n <= 2}
Dom == S \X Sub
VARIABLES x, f
Init == x \in S /\ f = [q \in Dom |-> IF q[1] = x THEN 1 ELSE 0]
Next == \E y \in S : x' = y /\ f' = [f EXCEPT ![<<y, 1>>] = 2]
====
