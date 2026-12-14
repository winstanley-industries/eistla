---- MODULE f09_t1_tlcget_tlcset_int ----
EXTENDS TLC, Naturals

VARIABLE x

ASSUME TLCSet(0, 10) /\ TLCSet(1, <<1, 2>>)

Init == x = 0

Next ==
    IF x < 3
    THEN x' = x + 1 /\ TLCSet(0, TLCGet(0) + 1)
    ELSE UNCHANGED x

Inv ==
    /\ x \in 0..3
    /\ TLCGet(0) >= 10
    /\ TLCGet(1) = <<1, 2>>
====
