---- MODULE F6_Iter17b_Adv2cBig ----
EXTENDS Naturals, TLC
CONSTANT A
Sym == Permutations(A)
VARIABLES f, x

Init == x \in A /\ f = [p \in (1..5000000) \X A |-> IF p[1] = 1 THEN p[2] ELSE x]

Next == \E y \in A, z \in A : x' = y /\ f' = [[f EXCEPT ![<<1, z>>] = y] EXCEPT ![<<1, y>>] = z]
====
