------------------------ MODULE R14DupTupleBinderBad ------------------------
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
Inv == \E <<a, a>> \in {<<1, 2>>} : a = 1
============================================================================
