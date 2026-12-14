---- MODULE f06_t2_unbounded_quant_init ----
VARIABLE x

Init == (\A v : v = v) /\ x = 0

Next == x' = x
====
