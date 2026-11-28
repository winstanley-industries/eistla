---- MODULE R18MixedBoxLive ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == IF x < 2 THEN x' = x + 1 ELSE x' = x
Spec == Init /\ [][Next]_x /\ WF_x(x < 2 /\ x' = x + 1)
Prop == [][x' >= x]_x /\ <>(x = 2)
====
