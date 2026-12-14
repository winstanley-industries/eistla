---- MODULE M17_B5_Main ----
EXTENDS Naturals, M17_B5_Extern

VARIABLE x

Init == x = 0
Next == x' = IF x < ExtLimit THEN x + 1 ELSE 0
Inv == x \in 0..ExtLimit
====
