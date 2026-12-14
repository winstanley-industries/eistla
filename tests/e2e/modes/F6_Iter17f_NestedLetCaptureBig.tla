---- MODULE F6_Iter17f_NestedLetCaptureBig ----
EXTENDS Integers
VARIABLES x, f
Init == x = 1 /\ f = [k \in 1..2000000 |-> {1}]
Next == x' \in {1, 2} /\ f' = [k \in 1..2000000 |->
    LET a == x' + 1 IN
    LET g(u) == a + u + (k % 2) IN
    {j \in {1, 2} : g(j) >= 4}]
====
