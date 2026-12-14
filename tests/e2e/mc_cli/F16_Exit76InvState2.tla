---- MODULE F16_Exit76InvState2 ----
EXTENDS Integers, Sequences
VARIABLE x

Init == x = 0
Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)
Inv == IF x = 0 THEN TRUE ELSE Head(<<>>) = 1
====
