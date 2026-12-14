---- MODULE f09_t2_tlcget_unset_error ----
EXTENDS TLC

VARIABLE x

Init == x = TLCGet(99)

Next == UNCHANGED x

Inv == TRUE
====
