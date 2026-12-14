---- MODULE F6_Iter10_SlowLn256 ----
EXTENDS Integers, FiniteSets
VARIABLE x
Init == x = 0
Next == x < 300 /\ Cardinality({i \in 1..5000 : i > 0}) = 5000 /\ x' = x + 1
Inv == x < 280
Live == <>(x = 999)
====
