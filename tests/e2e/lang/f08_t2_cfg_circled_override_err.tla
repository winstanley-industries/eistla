---- MODULE f08_t2_cfg_circled_override_err ----
EXTENDS Naturals

a (+) b == a + b
T(a, b) == a * b

VARIABLE x

Init == x = (2 (+) 3)

Next == x' = x
====
