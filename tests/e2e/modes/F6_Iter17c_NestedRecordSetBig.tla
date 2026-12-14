---- MODULE F6_Iter17c_NestedRecordSetBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
Dom == (1..5000000) \X [a: S, b: {1, 2}]
VARIABLES f, x

Init == x \in S /\ f = [p \in Dom |-> IF p[1] = 1 THEN p[2].a ELSE x]

Next == \E y \in S : x' = y /\ f' = [f EXCEPT ![<<1, [a |-> x, b |-> 1]>>] = y]
====
