---- MODULE F6_Iter7_PrintTSubset30TersePass ----
EXTENDS Integers, TLC
ASSUME PrintT(SUBSET (1..30))
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
