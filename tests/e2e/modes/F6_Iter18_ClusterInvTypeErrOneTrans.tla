---- MODULE F6_Iter18_ClusterInvTypeErrOneTrans ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = 1
Inv == (x = 0) \/ ({1} \in {2, 3})
====
