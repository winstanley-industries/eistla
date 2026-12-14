---- MODULE F13_TypeTerminal ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 2)
DeadlockNext == x < 2 /\ x' = x + 1

TypeOK == x \in 0..2
BoundOK == x < 4
IsDone == x = 2
IsNever == x = 5
SafeInv == x <= 2
BadNonBool == x + 1
====
