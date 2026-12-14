---- MODULE F16_LiveFail ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Never == <>(x = 9)
====
