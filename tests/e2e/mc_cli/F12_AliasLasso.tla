---- MODULE F12_AliasLasso ----
EXTENDS Integers
VARIABLE x

Init == x = 0
StepA == x = 0 /\ x' = 1
StepB == x = 1 /\ x' = 2
LoopB == x = 2 /\ x' = 1
Next == StepA \/ StepB \/ LoopB
Spec == Init /\ [][Next]_x /\ WF_x(Next)
LiveGoal == <>(x = 99)
AliasLasso == [pos |-> x, doubled |-> x * 2]
====
