---- MODULE F6_Iter18b_ContinueInvTypeErrTwoTrans ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' \in {1, 2}
Inv == (x = 0) \/ ({1} \in {2, 3})
====
