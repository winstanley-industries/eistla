---- MODULE M13BadMinusMinusConflict ----
EXTENDS Integers
VARIABLE x
a (-) b == a - b
Init == x = (1 - 2 (-) 3)
Next == x' = x
====
