---- MODULE F6_PassByDefMain ----
EXTENDS Integers
VARIABLE y
I(C) == INSTANCE F6_PassByDefBase
Init == y = 0
Next == UNCHANGED y
Inv == I(y)!Foo = 0
====
