---- MODULE f05_t2_malformed_oct ----
VARIABLE x

Init == x = \o8

Next == x' = x
====
