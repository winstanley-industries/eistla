---- MODULE f06_t2_unbounded_choose_inv2 ----
VARIABLE x

Init == x = 0

Next == x' = 1

Inv == (x = 0) \/ ((CHOOSE v : TRUE) = 0)
====
