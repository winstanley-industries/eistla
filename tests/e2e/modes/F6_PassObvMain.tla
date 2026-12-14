---- MODULE F6_PassObvMain ----
EXTENDS Integers
VARIABLE y
I(C) == INSTANCE F6_PassObvBase
Init == y = 0
Next == UNCHANGED y
Inv == I(y)!Foo = 0
====
