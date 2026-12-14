---- MODULE F6_Iter15_TupleBinderCrossBig ----
EXTENDS Naturals
VARIABLE x

Init == x = 0

Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 1)

Inv ==
    LET H == [<<a, b>> \in (1..5000000) \X {1} |-> 1]
    IN /\ H \in [DOMAIN H -> {1}]
       /\ x \in 0..1
====
