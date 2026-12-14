---- MODULE F6_ZeroPowZero ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x' = x
Inv == (0 ^ 0) = 1
====
