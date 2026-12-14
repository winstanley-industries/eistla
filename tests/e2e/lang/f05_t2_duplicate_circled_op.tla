---- MODULE f05_t2_duplicate_circled_op ----
EXTENDS Bags

a (+) b == a

VARIABLE x

Init == x = (1 :> 1)

Next == x' = x
====
