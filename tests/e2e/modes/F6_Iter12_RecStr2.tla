---- MODULE F6_Iter12_RecStr2 ----
EXTENDS Naturals, Sequences
RECURSIVE Rep2(_)
Rep2(n) == "b" \o (IF n = 0 THEN "" ELSE Rep2(n - 1))
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 2
Inv == Rep2(x) = IF x = 0 THEN "b" ELSE "bb"
====
