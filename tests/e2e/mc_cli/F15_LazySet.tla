---- MODULE F15_LazySet ----
EXTENDS Integers
VARIABLE x

Init == x \in 1..5
Next == x' = x
Safe == x \in 1..5
====
