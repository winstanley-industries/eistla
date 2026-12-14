---- MODULE f07_t2_naturals_no_uminus ----
EXTENDS Naturals

VARIABLE x

Init == x = -1

Next == x' = x
====
