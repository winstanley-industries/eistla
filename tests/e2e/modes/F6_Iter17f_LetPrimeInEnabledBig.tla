---- MODULE F6_Iter17f_LetPrimeInEnabledBig ----
EXTENDS Integers
VARIABLES x, f
Act == x = 0 /\ x' = 1
Init == x = 0 /\ f = [k \in 1..2000000 |-> ENABLED Act]
Next == x' \in {0, 1} /\
    f' = [k \in 1..2000000 |-> LET t == x' IN (ENABLED Act) /\ (t = 1)]
====
