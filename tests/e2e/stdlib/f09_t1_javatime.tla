---- MODULE f09_t1_javatime ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = JavaTime

Next == UNCHANGED x

Inv ==
    /\ x \in Nat
    /\ x >= 0
    /\ x <= 2147483647
    /\ JavaTime \in Nat
    /\ JavaTime >= x
    /\ JavaTime <= 2147483647
====
