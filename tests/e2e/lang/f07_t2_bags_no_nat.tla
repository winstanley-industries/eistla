---- MODULE f07_t2_bags_no_nat ----
EXTENDS Bags

VARIABLE x

Init == x = 1 + 2

Next == x' = x
====
