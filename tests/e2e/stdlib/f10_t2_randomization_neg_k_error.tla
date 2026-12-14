---- MODULE f10_t2_randomization_neg_k_error ----
EXTENDS Randomization, Integers

VARIABLE x

Init == x = RandomSetOfSubsets(-1, 1, {1, 2})

Next == UNCHANGED x

Inv == TRUE
====
