---- MODULE f06_t2_unbounded_quant_next ----
VARIABLE x

Init == x = 0

Next == (\E v : v = 1) /\ x' = x
====
