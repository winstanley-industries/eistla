---- MODULE f09_t1_tlcset_exit ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = 0

Next == x' = x + 1 /\ TLCSet("exit", TRUE)

Inv == x \in Nat
====
