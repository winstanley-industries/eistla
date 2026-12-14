---- MODULE F6_Iter17c_Sym3BoundedBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
Dom == (1..5000000) \X (S \X {1, 2})
VARIABLES f, x

Init == x \in S /\ f = [p \in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]

Next == \E y \in S : x' = y /\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = f[<<1, <<x, 2>>>>], ![<<1, <<x, 2>>>>] = y]
====
