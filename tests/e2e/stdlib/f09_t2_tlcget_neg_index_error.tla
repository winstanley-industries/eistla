---- MODULE f09_t2_tlcget_neg_index_error ----
EXTENDS TLC, Integers

VARIABLE x

Init == x = TLCGet(-1)

Next == UNCHANGED x

Inv == TRUE
====
