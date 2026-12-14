---- MODULE F6_Iter9_LnDefaultVsDeadlock ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Live == <>(x = 99)
====
