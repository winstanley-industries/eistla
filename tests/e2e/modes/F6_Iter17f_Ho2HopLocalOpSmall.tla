---- MODULE F6_Iter17f_Ho2HopLocalOpSmall ----
EXTENDS Integers
VARIABLES x, f
H1(Op(_), v) == Op(v)
H2(Op(_), v) == H1(Op, v)
Helper(a) == LET t == a IN t'
Init == x = 1 /\ f = [k \in 1..4 |-> 1]
Next == x' \in {1, 2} /\
    (  f' = [k \in 1..4 |-> H2(Helper, x)]
    \/ f' = [k \in 1..4 |-> x'])
====
