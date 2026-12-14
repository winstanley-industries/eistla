---- MODULE F6_PassUnrelTempMain ----
EXTENDS Integers
VARIABLE y
I(C) == INSTANCE F6_PassUnrelTempBase
Init == y = 0
Next == UNCHANGED y
Inv == I(y)!Foo = 0
====
