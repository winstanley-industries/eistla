---- MODULE F6_Iter8b_UnchProp ----
VARIABLE c, x, y
Init == c = FALSE /\ x = 1 /\ y = "a"
Next == c' = TRUE /\ x' = 1 /\ y' = "a"
Prop == [][UNCHANGED (IF c THEN y ELSE x) \/ TRUE]_<<c, x, y>>
====
