---- MODULE F6_Iter8b_UnchIf ----
VARIABLE x
Init == x = 1
Next == x' = 2 /\ UNCHANGED (IF x = 1 THEN 1 ELSE "a")
====
