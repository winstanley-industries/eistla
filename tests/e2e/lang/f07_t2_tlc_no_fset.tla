---- MODULE f07_t2_tlc_no_fset ----
EXTENDS TLC

VARIABLE x

Init == x = Cardinality({1, 2})

Next == x' = x
====
