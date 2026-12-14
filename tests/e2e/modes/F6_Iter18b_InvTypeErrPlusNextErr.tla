---- MODULE F6_Iter18b_InvTypeErrPlusNextErr ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x' = 1) \/ (x' = (1 \div 0))
Inv == (x = 0) \/ ({1} \in {2, 3})
====
