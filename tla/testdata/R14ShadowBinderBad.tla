------------------------- MODULE R14ShadowBinderBad ------------------------
EXTENDS Naturals
VARIABLE x
F(a) == \E a \in {1} : a = 1
Init == x = 0
Next == x' = x
Inv == F(1)
============================================================================
