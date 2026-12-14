---- MODULE F14_ActionTemporal ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Inc == x = 0 /\ x' = 1
Dec == x = 1 /\ x' = 0
Next == Inc \/ Dec
Spec == Init /\ [][Next]_x /\ WF_x(Next)

PropInfOften == []<><<Inc /\ x = 0>>_x
====
