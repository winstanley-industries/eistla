---- MODULE F6_Iter10_ExcEmptySeqField ----
VARIABLE x
Init == x = [<<>> EXCEPT !.a = 1]
Next == x' = x
====
