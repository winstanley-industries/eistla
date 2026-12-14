---- MODULE f07_t2_tlc_no_nat ----
EXTENDS TLC

VARIABLE x

Init == x = 1 + 2

Next == x' = x
====
