---- MODULE f06_t2_unbounded_choose_init ----
VARIABLE x

Init == x = (CHOOSE v : TRUE)

Next == x' = x
====
