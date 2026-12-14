---- MODULE F6_Iter13_BoxPrimeRandomSubset ----
EXTENDS Integers, Randomization

VARIABLE x

Init == x = 0

Next == x' = x

Prop == [][RandomSubset(-1, {1})' = {}]_x
====
