--------------------- MODULE InstQualArityUnusedBad -------------------------
VARIABLE x
M2 == INSTANCE InstQualSub WITH c <- 1
Sub == INSTANCE InstQualSub WITH c <- M2!Two
Init == x = 0
Next == Sub!Ok /\ x' = x
=============================================================================
