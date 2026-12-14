---- MODULE F6_Iter17f_ExceptPrimeUnchangedBig ----
EXTENDS Integers
VARIABLES x, f
Init == x \in {1, 2} /\ f = [k \in 1..2000000 |-> IF k = 1 THEN x ELSE k]
Next == x' \in {1, 2} /\
    (  f' = [f EXCEPT ![1] = x']
    \/ f' = [k \in 1..2000000 |-> IF k = 1 THEN x' ELSE k])
====
