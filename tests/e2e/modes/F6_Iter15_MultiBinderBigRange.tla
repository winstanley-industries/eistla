---- MODULE F6_Iter15_MultiBinderBigRange ----
EXTENDS Naturals
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

Inv ==
    LET F == [a \in 1..5000000, b \in {1} |-> 1]
        G == [a \in 1..5000000, <<b, c>> \in {<<1, 2>>} |-> x + 1]
    IN /\ F \in [DOMAIN F -> {1}]
       /\ G \in [DOMAIN G -> {x + 1}]
       /\ x \in 0..1
====
