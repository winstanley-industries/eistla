---- MODULE Pair03b_ActionComp ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

StepOne == x = 0 /\ x' = 1
StepTwo == x = 1 /\ x' = 2
Reset == x = 2 /\ x' = 0

Next == (StepOne \cdot StepTwo) \/ Reset

Spec == Init /\ [][Next]_x /\ WF_x(Next)

Prop == (x = 0) -+-> <>(x = 2)

====
