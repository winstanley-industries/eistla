---- MODULE f08_t1_cfg_check_deadlock_false ----
VARIABLE x

Init == x = 0

Next == x = 1 /\ x' = 1
====
