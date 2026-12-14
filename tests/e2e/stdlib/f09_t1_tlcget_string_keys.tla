---- MODULE f09_t1_tlcget_string_keys ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = 0

Next ==
    IF x < 2
    THEN x' = x + 1
    ELSE UNCHANGED x

Inv ==
    /\ x \in 0..2
    /\ TLCGet("level") \in Nat
    /\ TLCGet("diameter") >= 1
    /\ TLCGet("distinct") \in Nat
    /\ TLCGet("queue") \in Nat
    /\ TLCGet("duration") \in Nat
====
