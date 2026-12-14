---- MODULE F6_Iter16_QuantStreamBig ----
EXTENDS Naturals, FiniteSets
VARIABLE x

Init == x = 0

Next ==
    \/ (x = 0 /\ \E <<a, b>> \in (1..200) \X (1..200) : a = 1 /\ b = 2 /\ x' = a + b)
    \/ (x = 3 /\ x' = 3)

Inv ==
    /\ (\E a \in 1..5000000, b \in 1..5000000 : a = 1 /\ b = 2)
    /\ (\E s \in SUBSET (1..30) : s = {})
    /\ (\E s \in SUBSET (1..30) : s = {1})
    /\ (\E r \in [a : 1..5000000, b : 1..5000000] : r.a = 1 /\ r.b = 2)
    /\ (\E p \in (1..5000000) \X (1..5000000) : p[1] = 1 /\ p[2] = 2)
    /\ (\E q \in ((1..2000) \X (1..2000)) \X {1} : q[1][1] = 1 /\ q[1][2] = 2 /\ q[2] = 1)
    /\ (\E f \in [1..10 -> 1..10] : f[1] = 1)
    /\ ~(\A s \in SUBSET (1..30) : s # {})
    /\ ~(\A <<a, b>> \in (1..5000000) \X (1..5000000) : a < 0)
====
