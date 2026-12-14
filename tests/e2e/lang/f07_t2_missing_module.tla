---- MODULE f07_t2_missing_module ----
EXTENDS NonExistentModule

VARIABLE x

Init == x = 0

Next == x' = x
====
