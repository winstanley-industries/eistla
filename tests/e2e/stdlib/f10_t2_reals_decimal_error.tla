---- MODULE f10_t2_reals_decimal_error ----
EXTENDS Reals

VARIABLE x

Init == x = 1.5

Next == UNCHANGED x

Inv == x > 1
====
