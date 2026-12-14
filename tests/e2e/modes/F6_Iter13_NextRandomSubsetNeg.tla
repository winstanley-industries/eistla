---- MODULE F6_Iter13_NextRandomSubsetNeg ----
EXTENDS Integers, Randomization

VARIABLE x

Init == x = {}

Next == x' = RandomSubset(-1, {1})
====
