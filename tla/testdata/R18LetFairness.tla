---- MODULE R18LetFairness ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Inc == x < 2 /\ x' = x + 1
Next == Inc \/ x' = x
Spec == Init /\ [][Next]_x /\ (LET L(a) == x IN WF_L(1)(Inc))
Prop == <>(x = 2)
====
