---- MODULE F6_Iter19_ChkPass ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Inv == x < 10
====
