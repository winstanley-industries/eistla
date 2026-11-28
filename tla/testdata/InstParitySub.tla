--------------------------- MODULE InstParitySub ---------------------------
EXTENDS Naturals

CONSTANT Base, F(_)

Helper0 == Base + F(Base)

RECURSIVE SumDown(_)
SumDown(k) == IF k = 0 THEN Helper0 ELSE F(k) + SumDown(k - 1)

Hygiene(u) ==
    LET v == 100
    IN v + Base + F(u)
============================================================================
