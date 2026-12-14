---- MODULE F15_ViewViol ----
EXTENDS Integers
VARIABLES x, y

Init == x = 0 /\ y = 10
Next == (x < 2 /\ x' = x + 1 /\ y' = y + 10) \/ (x = 2 /\ x' = 2 /\ y' = y)
Safe == x < 2
ViewOnlyX == x
====
