---- MODULE f10_t1_toolbox ----
EXTENDS Toolbox, Naturals

VARIABLE x

MyTrace == <<[x |-> 0], [x |-> 1]>>

Init == x = 0 /\ _TEPosition = 1

Next == x = 0 /\ x' = 1 /\ _TEPosition = 2

Inv == x \in {0, 1}
====
