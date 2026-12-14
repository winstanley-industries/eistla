---- MODULE f09_t2_random_element_empty_error ----
EXTENDS TLC

VARIABLE x

Init == x = RandomElement({})

Next == UNCHANGED x

Inv == TRUE
====
