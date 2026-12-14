------------------------------ MODULE CfgParity ------------------------------
EXTENDS Integers, Sequences, FiniteSets

CONSTANT C, D, F(_, _), G(_), _ \oplus _
VARIABLE x

M == INSTANCE CfgParityMid
Sub == INSTANCE CfgParitySub
PSub(q) == INSTANCE CfgParitySub

Common == 1
DefOp == 42

One == 1
Two == 2

MyPlus(a, b) == (a - (0 - b)) - (0 - 10)
MyNeg(a) == 0 - a - 1
MyConcat(a, b) == <<b[1], a[1]>>
MyLeq(a, b) == a = b
MyOplus(a, b) == a * b
MyLen(s) == 99
MyCard(s) == 88
MyMidOp == 15
MySubOp == 20
MyCommon == 200
MyTen == 10
MyTwenty == 20

Init == x = 0

Next ==
    \/ (x = 0 /\ x' = 1)
    \/ (x = 1 /\ x' = 1)

Inv ==
    /\ C = 2
    /\ D = 2
    /\ DefOp = 5
    /\ (1 + 2) = 13
    /\ (-3) = (0 - 4)
    /\ (<<1>> \o <<2>>) = <<2, 1>>
    /\ (3 <= 3)
    /\ ~(2 <= 3)
    /\ (2 =< 2)
    /\ ~(2 \leq 3)
    /\ (2 \oplus 3) = 6
    /\ Len(<<1, 2>>) = 99
    /\ Cardinality({1, 2}) = 88
    /\ F(10, 3) = 7
    /\ G(<<6, 7>>) = 6
    /\ M!MidOp = 15
    /\ M!S!SubOp = 20
    /\ Common = 1
    /\ Sub!Common = 200
    /\ Sub!InternalA = 10
    /\ Sub!InternalB = 12
    /\ M!S!InternalA = 10
    /\ M!S!InternalB = 12
    /\ M!MidUseA = 1
    /\ M!MidUseB = 12
    /\ Sub!ScopedA = 20
    /\ Sub!ScopedB = 31
    /\ M!S!ScopedA = 20
    /\ M!S!ScopedB = 31
    /\ PSub(1)!ScopedB = 31
    /\ M!BaseA = 10
    /\ M!BaseB = 21
    /\ M!MidBaseUse = 120
=============================================================================
