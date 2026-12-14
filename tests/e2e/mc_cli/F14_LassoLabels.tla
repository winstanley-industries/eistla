---- MODULE F14_LassoLabels ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Step1 == x = 0 /\ x' = 1
Step2 == x = 1 /\ x' = 2
Loop == x = 2 /\ x' = 1
Next == Step1 \/ Step2 \/ Loop
Spec == Init /\ [][Next]_x /\ WF_x(Next)

NeverReach == <>(x = 9)
====
