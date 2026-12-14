---- MODULE f08_t2_cfg_missing_eq ----
CONSTANT N

VARIABLE x

Init == x = N

Next == x' = x
====
