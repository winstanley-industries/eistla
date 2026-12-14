---- MODULE M13BadModSubConflict ----
EXTENDS Integers
VARIABLE x
Init == x = (10 - 7 % 4)
Next == x' = x
====
