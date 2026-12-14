---- MODULE F12_AliasDeadlock ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x < 2 /\ x' = x + 1
AliasDead == [phase |-> IF x = 2 THEN "halted" ELSE "running"]
====
