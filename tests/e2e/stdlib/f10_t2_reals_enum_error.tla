---- MODULE f10_t2_reals_enum_error ----
EXTENDS Reals

VARIABLE x

Init == x \in Real

Next == UNCHANGED x

Inv == TRUE
====
