---- MODULE F6_UnderspecDyn ----
EXTENDS Naturals
VARIABLE x, y
Init == x = 0 /\ y = 0
Step == IF x = 0 THEN x' = 1 ELSE (x' = 1 /\ y' = 0)
Next == Step
====
