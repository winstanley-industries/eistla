---- MODULE F6_Iter18b_ContRemoteInvActionProp ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x < 5 /\ x' = x + 1) \/ (x = 5 /\ x' = 5)
Inv == x < 3
AP == [][x' >= x]_x
====
