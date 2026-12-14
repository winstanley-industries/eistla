---- MODULE F6_Iter19_DfidCont ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x = 0 /\ x' \in 1..3) \/ (x /= 0 /\ x' = x + 10)
Inv == x = 0 \/ x = 1 \/ (x = 2 /\ ({1} \in {2, 3}))
====
