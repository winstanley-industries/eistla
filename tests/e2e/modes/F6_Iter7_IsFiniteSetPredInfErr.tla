---- MODULE F6_Iter7_IsFiniteSetPredInfErr ----
EXTENDS Integers, FiniteSets
ASSUME ~IsFiniteSet({x \in Nat : x < 5})
VARIABLE y
Init == y = 0
Next == UNCHANGED y
Inv == TRUE
====
