------------------------ MODULE R15WithPrefixPlus --------------------------
EXTENDS Naturals
VARIABLE x
M == INSTANCE R15WithPrefixPlusSub WITH c <- +(1, 2)
Init == x = M!Val
Next == x' = x
Inv == x = 3
============================================================================
