---- MODULE f10_t2_reals_div_zero_error ----
EXTENDS Reals

VARIABLE x

Init == x = (1 / 0)

Next == UNCHANGED x

Inv == TRUE
====
