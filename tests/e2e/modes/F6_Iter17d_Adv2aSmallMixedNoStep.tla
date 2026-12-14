---- MODULE F6_Iter17d_Adv2aSmallMixedNoStep ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
VARIABLES k, x, f
Init == k \in {1, 2, 3} /\ x \in S /\ f = [n \in 1..3 |-> IF n = 1 THEN x ELSE k]
Next == k' = k /\ FALSE
====
