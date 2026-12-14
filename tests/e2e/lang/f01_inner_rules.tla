---- MODULE f01_inner_rules ----
EXTENDS Naturals

----

VARIABLE c

----------------

Init == c = 0

----

Next == c' = (c + 1) % 3

----------------

Inv == c \in 0..2
====
