---- MODULE F6_Iter17m_EnabledActionComposeLet ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Next ==
    x < 2 /\ LET t == x IN IF ENABLED ((x < 2 /\ x' = x + 1) \cdot (x' = 2 /\ t' = 2 /\ t = 1)) THEN x' = x + 1 ELSE x' = x
====
