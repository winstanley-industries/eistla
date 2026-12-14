---- MODULE F6_Iter15_EmptyCrossFuncSetCardErr ----
EXTENDS Naturals, FiniteSets
VARIABLE x

ASSUME Cardinality([({} \X Nat) -> {1, 2}]) = 1

Init == x = 0

Next == x' = x
====
