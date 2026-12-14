---- MODULE F6_Iter7_UseThmConstErr ----
VARIABLE x
Init == x = 0
Next == UNCHANGED x
I(k) == INSTANCE F6_Iter7_ThmSub WITH C <- k
Prop == I(0)!T
====
