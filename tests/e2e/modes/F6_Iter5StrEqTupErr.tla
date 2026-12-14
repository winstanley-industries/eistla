---- MODULE F6_Iter5StrEqTupErr ----
EXTENDS Integers, Sequences
ASSUME "a" = <<"a">>
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
