---- MODULE F6_Iter8_ReflStutterTypeErr ----
VARIABLE x
Init == x = "hello"
Next == x' = x
Prop == [][(x' = 1 /\ x' = 2) => TRUE]_x
====
