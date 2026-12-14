---- MODULE F6_Iter17b_Adv2eBig ----
EXTENDS Naturals
VARIABLES f, x

Init == x = 1 /\ f = [p \in (1..5000000) \X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]

Next ==
    x' = 2
    /\ (   f' = [[f EXCEPT ![<<1, 1>>] = 2] EXCEPT ![<<1, 2>>] = 1]
        \/ f' = [[f EXCEPT ![<<1, 2>>] = 1] EXCEPT ![<<1, 1>>] = 2])
====
