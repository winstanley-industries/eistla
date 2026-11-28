------------------------- MODULE R15ImplicitPlus ---------------------------
EXTENDS Naturals
VARIABLE x
M == INSTANCE R15ImplicitPlusSub
Init == x = M!Add(1, 2)
Next == x' = x
Inv == x = 3
============================================================================
