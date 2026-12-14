---- MODULE f11_t1_tlcext ----
EXTENDS TLCExt, Sequences, Naturals

VARIABLE x

Init == x = 0

Next ==
    IF x < 2
    THEN x' = x + 1
    ELSE UNCHANGED x

Inv ==
    /\ AssertEq(1 + 2, 3)
    /\ TLCDefer(1 + 1) = TRUE
    /\ TLCNoOp(5) = 5
    /\ Len(Trace) = x + 1
    /\ Trace[Len(Trace)].x = x
====
