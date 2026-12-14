---- MODULE F6_UsedTempThmMain ----
EXTENDS Integers
VARIABLE y
I(C) == INSTANCE F6_PassObvBase
Init == y = 0
Next == UNCHANGED y
Prop == I(y)!T
====
