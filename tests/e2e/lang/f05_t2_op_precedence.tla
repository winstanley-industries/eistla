---- MODULE f05_t2_op_precedence ----
EXTENDS Naturals

a^+ == a * 10
a (+) b == a + b
a (.) b == a * b

VARIABLE x

Init == x = 0

Next == x' = x

Inv ==
    /\ ((2^+ + 3) = 23)
    /\ ((2 (+) 3 (.) 4) = 14)
====
