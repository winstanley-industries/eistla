---- MODULE F16_Exit77Tautology ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x /\ WF_x(Next)
PropTaut == TRUE \/ <>(x = 1)
====
