---- MODULE f11_t2_tlcext_asserteq_fail ----
EXTENDS TLCExt, TLC

VARIABLE x

Init == Assert(AssertEq(1, 2), "mismatch") /\ x = 0

Next == UNCHANGED x

Inv == TRUE
====
