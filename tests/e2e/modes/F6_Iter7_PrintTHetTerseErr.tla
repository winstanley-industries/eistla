---- MODULE F6_Iter7_PrintTHetTerseErr ----
EXTENDS Integers, TLC
ASSUME PrintT({"a", 1})
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
