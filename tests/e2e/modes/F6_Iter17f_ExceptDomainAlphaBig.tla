---- MODULE F6_Iter17f_ExceptDomainAlphaBig ----
EXTENDS Integers
VARIABLES x, f
Base1 == [p \in 1..2000000 |-> p]
Base2 == [q \in 1..2000000 |-> q]
Init == x = 0 /\ f = [k \in DOMAIN ([Base1 EXCEPT ![1] = @ + x]) |-> x]
Next == x' \in {0, 1} /\
    (  f' = [k \in DOMAIN ([Base1 EXCEPT ![1] = @ + x']) |-> x']
    \/ f' = [k \in DOMAIN ([Base2 EXCEPT ![1] = @ + x']) |-> x'])
====
