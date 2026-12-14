---- MODULE F6_Iter12_RecStr1 ----
EXTENDS Naturals, Sequences
RECURSIVE Rep(_, _)
Rep(s, n) == IF n = 0 THEN "" ELSE s \o Rep(s, n - 1)
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 2
Inv == Rep("a", x + 1) = IF x = 0 THEN "a" ELSE "aa"
====
