---- MODULE F6_Iter16_ChooseSub25 ----
EXTENDS Naturals
VARIABLE x

Init == x = 0
Next == x < 1 /\ x' = x + 1

Inv ==
    /\ (CHOOSE s \in SUBSET (1..25) : s = {}) = {}
    /\ (CHOOSE s \in SUBSET (1..25) : 1 \in s) = {1}
====
