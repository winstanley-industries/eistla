---- MODULE F14_EistlaExtended ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Step == x = 0 /\ x' = 1
Stay == x = 1 /\ x' = 1
Next == Step \/ Stay
Spec == Init /\ [][Next]_x /\ WF_x(Step)

PropBoxImp == [][Next]_x => <>(x = 1)
PropTempQuant == (\EE y : ([](y = x) /\ <>(y = 1))) /\ (\AA z : (x \in {0, 1})) /\ ((x >= 0) -+-> (x \in {0, 1}))
====
