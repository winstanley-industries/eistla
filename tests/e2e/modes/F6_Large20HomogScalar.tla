---- MODULE F6_Large20HomogScalar ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == 25 \in ((0..19) \cup {25})
====
