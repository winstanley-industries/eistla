---- MODULE f01_submodule_visibility ----
VARIABLE x

---- MODULE Inner ----
Secret == 1
====

Init == x = Secret

Next == x' = x
====
