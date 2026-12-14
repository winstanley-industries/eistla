---- MODULE F6_Iter18_TempAAWitnessCheck ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Prop == \AA y : ([](y = 0) => []<>(y = 1))
====
