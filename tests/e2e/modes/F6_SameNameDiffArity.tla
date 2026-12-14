---- MODULE F6_SameNameDiffArity ----
CONSTANT C(_)

I == INSTANCE F6_ArityBase WITH C <- 0
Inv == I!Foo = 0
====
