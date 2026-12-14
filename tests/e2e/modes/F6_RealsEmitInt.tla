---- MODULE F6_RealsEmitInt ----
EXTENDS Reals
VARIABLE x

Init == x = 1
Next == x' = x
Inv == ((1 .. ((x / 2) + (x / 2))) = {1}) /\ ((1 .. ((x / 2) ^ (-1))) = {1, 2})
====
