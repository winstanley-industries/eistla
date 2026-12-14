---- MODULE F6_Iter16_BagToSetEmptyCrossErr ----
EXTENDS Naturals, Bags
ASSUME BagToSet([n \in ({} \X Nat) |-> 1]) = {}
VARIABLE x

Init == x = 0
Next == x' = x
====
