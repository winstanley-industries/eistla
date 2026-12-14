---- MODULE F14_PropErrors ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Up == x < 2 /\ x' = x + 1
Down == x > 0 /\ x' = x - 1
Next == Up \/ Down
Spec == Init /\ [][Next]_x

Safe == x < 2
PropAlwaysSafe == []Safe
PropBoxUp == [][Up]_x
PropInitOne == x = 1
====
