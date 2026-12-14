---- MODULE F13_TypeViol ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == (x < 3 /\ x' = x + 1) \/ (x = 3 /\ x' = 3)
TypeStrict == x \in 0..1
====
