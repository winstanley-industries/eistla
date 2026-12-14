---- MODULE F6_Iter18_TempEEUnsoundWitness ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Prop == \EE y : (y = 0 /\ []<>(x = y))
====
