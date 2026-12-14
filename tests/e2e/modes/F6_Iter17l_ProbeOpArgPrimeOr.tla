---- MODULE F6_Iter17l_ProbeOpArgPrimeOr ----
EXTENDS Integers
VARIABLES x, y

Op(a) == (x' = 1 /\ a' = 1) \/ (x' = 2 /\ a' = 2)

Init == x = 0 /\ y = 0

Next == Op(y)
====
