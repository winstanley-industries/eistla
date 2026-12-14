---- MODULE f09_t2_tlcget_bad_key_error ----
EXTENDS TLC

VARIABLE x

Init == x = TLCGet("nonexistent_key")

Next == UNCHANGED x

Inv == TRUE
====
