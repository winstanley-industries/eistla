---- MODULE f07_t2_tlc_no_seq ----
EXTENDS TLC

VARIABLE x

Init == x = Len(<<1, 2>>)

Next == x' = x
====
