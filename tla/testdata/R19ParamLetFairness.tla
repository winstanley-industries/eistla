---- MODULE R19ParamLetFairness ----
EXTENDS Naturals
VARIABLE x

Init == x = 0
Step(a) == x = 0 /\ x' = a
Step2(a, b) == x = 1 /\ x' = a + b
Next == Step(1) \/ Step2(1, 1) \/ (x = 2 /\ x' = 2)

Fair(a) == WF_x(Step(a))
Fair2(a, b) == WF_x(Step2(a, b))

Spec ==
    /\ Init
    /\ [][Next]_x
    /\ Fair(1)
    /\ (\A i \in {1} : LET k == 1 IN Fair2(i, k))
    /\ (LET F == WF_x(Next) IN F)
    /\ (LET G(a) == WF_x(Step(a)) IN G(1))

Live == <>(x = 2)
====
