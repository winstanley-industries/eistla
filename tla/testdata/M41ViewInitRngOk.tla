---- MODULE M41ViewInitRngOk ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x \in 1..4 /\ s = RandomSubset(3, 1..10)
Next == x = 4 /\ x' = x + 1 /\ s' = s
V == <<x, RandomSubset(2, 1..10)>>
Inv == (x = 4) => (s = {2, 4, 10})
====
