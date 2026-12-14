---- MODULE f06_t2_ee_bounded_syntax_err ----
VARIABLE x

Bad == \EE t \in {0, 1} : [](t = t)

Init == x = 0

Next == x' = x
====
