---- MODULE f07_t1_explicit_stdlib_set ----
EXTENDS TLC, Naturals, Sequences, FiniteSets

VARIABLE x

Init == x = Len(<<1, 2>>) + Cardinality({1, 2})

Next == x' = x

Inv == Assert(x = 4, "sum")
====
