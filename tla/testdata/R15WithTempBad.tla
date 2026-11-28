-------------------------- MODULE R15WithTempBad ---------------------------
VARIABLE x
M == INSTANCE R15WithPrefixPlusSub WITH c <- [](x' = 1)
Init == x = 0
Next == x' = x
============================================================================
