---- MODULE f08_t2_cfg_spec_and_init_conflict ----
VARIABLE x

Init == x = 0

Next == x' = x

Spec == Init /\ [][Next]_x
====
