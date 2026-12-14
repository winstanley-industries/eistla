---- MODULE f09_t1_random_element_sim ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = 0

Next == x' = RandomElement({1, 2, 3})

Inv == x \in 0..3
====
