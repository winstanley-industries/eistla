---- MODULE F6_Iter9_InvDepth2VsLive ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 2) \/ (x = 2 /\ x' = 2)
Inv == x < 2
Live == <>(x = 99)
====
