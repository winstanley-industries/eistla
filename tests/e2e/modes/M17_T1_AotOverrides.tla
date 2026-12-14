---- MODULE M17_T1_AotOverrides ----
EXTENDS Naturals

CONSTANT Op(_, _)

VARIABLE x, y

a \oplus b == a + b + 10

MyOp(a, b) == a + b
MyPlus(a, b) == (a * 2) + b

Init == x = 0 /\ y = 0

Next ==
    /\ x' = (x + 1) % 3
    /\ y' = Op(x, 1) \oplus 1

Inv ==
    /\ x \in 0..2
    /\ y \in {0, 3, 5, 7}
====
