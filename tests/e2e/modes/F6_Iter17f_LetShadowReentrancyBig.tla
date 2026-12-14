---- MODULE F6_Iter17f_LetShadowReentrancyBig ----
EXTENDS Integers
VARIABLES x, y, f
Outer(a, b) == LET x_loc == a IN x_loc + b
Init == x = 0 /\ y = 1 /\ f = [k \in 1..2000000 |-> 1]
Next == x' \in {0, 1} /\ y' \in {1, 2} /\
    (  f' = [k \in 1..2000000 |-> LET x_loc == 100 IN Outer(x', y')]
    \/ f' = [k \in 1..2000000 |-> x' + y'])
====
