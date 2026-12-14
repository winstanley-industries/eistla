---- MODULE F6_Iter12_ExternRealsRoot ----
EXTENDS Naturals, F6_Iter12_ExtReal
VARIABLE x
Init == x = 0
Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)
Inv == (x = 0) \/ (Half < 1 /\ 1 < Inf /\ Half + Half = 1)
====
