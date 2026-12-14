---- MODULE f09_t2_any_enum_error ----
EXTENDS TLC

VARIABLE x

Init == x \in Any

Next == UNCHANGED x

Inv == TRUE
====
