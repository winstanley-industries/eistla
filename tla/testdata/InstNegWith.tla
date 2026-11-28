---- MODULE InstNegWith ----
EXTENDS Integers
VARIABLE x
M == INSTANCE InstNegMid WITH c <- -1
P(v) == INSTANCE InstNegMid WITH c <- -v
Init == x = 0
Next == x' = 1 - x
Inv == x \in {0, 1} /\ M!Get = -1 /\ P(2)!Get = -2
=============================================================================
