---- MODULE F6_Iter17f_LetAtomPrimeFoldBig ----
EXTENDS Integers
CONSTANTS A, B
VARIABLES x, f
Init == x = A /\ f = [k \in 1..2000000 |-> A]
Next == x' \in {A, B} /\
    (  f' = [k \in 1..2000000 |-> LET m == x' IN LET r == m IN r]
    \/ f' = [k \in 1..2000000 |-> x'])
====
