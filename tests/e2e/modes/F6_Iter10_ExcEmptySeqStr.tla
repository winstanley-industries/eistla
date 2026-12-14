---- MODULE F6_Iter10_ExcEmptySeqStr ----
VARIABLE x
Init == x = [<<>> EXCEPT !["a"] = 1]
Next == x' = x
====
