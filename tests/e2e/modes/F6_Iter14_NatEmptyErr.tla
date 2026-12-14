---- MODULE F6_Iter14_NatEmptyErr ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = x

Inv == [Nat -> {}] = {}
====
