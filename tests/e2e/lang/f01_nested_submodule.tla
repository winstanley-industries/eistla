---- MODULE f01_nested_submodule ----
EXTENDS Naturals

VARIABLE x

---- MODULE Inner ----
Inc(a) == a + 1
====

I == INSTANCE Inner

Init == x = 0

Next == x' = IF x < 2 THEN I!Inc(x) ELSE 0

Inv == x \in 0..2
====
