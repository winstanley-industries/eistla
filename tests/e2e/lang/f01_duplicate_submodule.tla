---- MODULE f01_duplicate_submodule ----
VARIABLE x

---- MODULE Sub ----
A == 1
====

---- MODULE Sub ----
B == 2
====

Init == x = 0

Next == x' = x
====
