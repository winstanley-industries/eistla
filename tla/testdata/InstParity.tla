---------------------------- MODULE InstParity -----------------------------
EXTENDS Naturals

CONSTANT H(_)

VARIABLE x

Double(a) == 2 * a
AddOne(a) == a + 1

Sub(v) == INSTANCE InstParitySub WITH Base <- v, F <- Double
DefaultSub(Base) == INSTANCE InstParitySub WITH F <- H

CheckHygiene ==
    LET u == 999
        v == 5
    IN /\ Sub(u)!Hygiene(1) = 100 + 999 + 2 * 1
       /\ Sub(v)!Hygiene(v) = 100 + 5 + 2 * 5

CheckInner ==
    /\ Sub(3)!Helper0 = 3 + 6
    /\ Sub(1)!SumDown(2) = (1 + 2) + 4 + 2
    /\ DefaultSub(2)!SumDown(1) = (2 + H(2)) + H(1)

Init == x = 0
Next == x' = 1 - x
Inv == x \in {0, 1} /\ CheckHygiene /\ CheckInner

R4ActStep(v) == x' = 1 - v
R4NextWithH == x' \in {0, 1} /\ H(x)
R4InvH == x \in {0, 1}
============================================================================
