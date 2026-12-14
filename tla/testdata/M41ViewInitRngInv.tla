---- MODULE M41ViewInitRngInv ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x \in 1..4 /\ s = RandomSubset(3, 1..10)
Next == x = 4 /\ x' = x + 1 /\ s' = RandomSubset(2, 1..10)
V == <<x, RandomSubset(2, 1..10)>>
Inv == x < 5
====
