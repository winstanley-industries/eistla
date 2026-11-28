--------------------------- MODULE LvlLetHoDepsBad ------------------------
VARIABLE x
PrimeOp(v) == v' = v
Test(F(_), a) == LET G(y) == F(y) IN G(a)
Init == x = 0
Next == Test(PrimeOp, x')
============================================================================
