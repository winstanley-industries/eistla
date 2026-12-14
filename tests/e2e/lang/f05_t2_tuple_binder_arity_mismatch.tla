---- MODULE f05_t2_tuple_binder_arity_mismatch ----
EXTENDS Naturals

VARIABLE x

Init == x = 1

Next == x' = x

Inv == \E <<a, b>> \in {<<1, 2, 3>>} : a = 1
====
