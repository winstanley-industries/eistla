---- MODULE F6_Iter17m_ActionComposeEvalBool ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    x' = 2 /\ IF (LET t == x IN (x < 2 /\ x' = x + 1) \cdot (x' = 2 /\ t' = 2 /\ t = 1)) THEN TRUE ELSE FALSE
====
