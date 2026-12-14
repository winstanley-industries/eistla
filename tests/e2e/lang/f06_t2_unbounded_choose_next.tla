---- MODULE f06_t2_unbounded_choose_next ----
VARIABLE x

Init == x = 0

Next == x' = (CHOOSE v : TRUE)
====
