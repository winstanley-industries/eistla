---- MODULE f08_t1_cfg_op_overrides ----
EXTENDS Naturals

I == INSTANCE f08_helper

Op(a) == a + 1
a (+) b == a + b

T_Op(a) == a * 10
T_Plus(a, b) == a * 100 + b
T_H(a) == a + 50
T_Local(a) == a * 1000

VARIABLE x

Init == x = 0

Next == x' = x

Inv ==
    /\ (Op(3) = 30)
    /\ ((2 (+) 5) = 205)
    /\ (I!H(4) = 54)
    /\ (I!ExportedFromHelper(6) = 6000)
====
