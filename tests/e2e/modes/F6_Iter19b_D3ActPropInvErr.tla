---- MODULE F6_Iter19b_D3ActPropInvErr ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x = 0 /\ x' \in 1..3
Inv == x /= 1 \/ ({1} \in {2, 3})
Prop == [][x' /= 2]_x
====
