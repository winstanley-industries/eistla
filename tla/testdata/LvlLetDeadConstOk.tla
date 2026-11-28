--------------------------- MODULE LvlLetDeadConstOk ----------------------
EXTENDS Naturals
VARIABLE x
PrimeOp(v) == v' = v
Test(F(_), a) == LET G(y) == F(y) IN TRUE
Init == x = 0
Next == Test(PrimeOp, x') /\ x' = 1 - x
============================================================================
