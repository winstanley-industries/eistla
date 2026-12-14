---- MODULE f01_nested_lexical_scope ----
EXTENDS Naturals

OuterStep == 5

---- MODULE Inner ----
NextVal(a) == (a + OuterStep) % 10
====

I == INSTANCE Inner

VARIABLE x

Init == x = 0

Next == x' = I!NextVal(x)

Inv == x \in {0, 5}
====
