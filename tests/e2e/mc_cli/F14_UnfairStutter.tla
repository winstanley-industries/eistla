---- MODULE F14_UnfairStutter ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Step(i) == x = 0 /\ x' = i
Next == Step(1) \/ (x = 1 /\ x' = 1)
SpecUnfair == Init /\ [][Next]_x
SpecVacuous == Init /\ [][Next]_x /\ (\A i \in {} : WF_x(Step(i)))

LiveOne == <>(x = 1)
====
