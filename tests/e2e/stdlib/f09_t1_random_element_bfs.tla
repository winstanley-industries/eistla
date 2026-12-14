---- MODULE f09_t1_random_element_bfs ----
EXTENDS TLC, Naturals

VARIABLE x

Init == x = 0

Next == x' = IF x = 0 THEN RandomElement({1, 2, 3}) ELSE x

Inv == x \in 0..3
====
