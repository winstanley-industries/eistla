---- MODULE M41RandomSubsetParity ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x = 0 /\ s = {}
Next == x < 1 /\ x' = x + 1 /\ s' = RandomSubset(3, 1..10)
Inv == s # {2, 3, 5}
====
