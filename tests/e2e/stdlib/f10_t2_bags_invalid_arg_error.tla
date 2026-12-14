---- MODULE f10_t2_bags_invalid_arg_error ----
EXTENDS Bags

VARIABLE x

Init == x = BagCardinality(42)

Next == UNCHANGED x

Inv == TRUE
====
