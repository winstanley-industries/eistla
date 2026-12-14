---- MODULE F6_PassMain ----
EXTENDS Integers
VARIABLE y

M == INSTANCE F6_PassMid
Init == y = 0
Next == y' = y
Inv == M!I(y)!Foo = 0
====
