-------------------------- MODULE InstWithCrossBad --------------------------
EXTENDS Naturals
VARIABLE x
MyPlus(a, b) == a + b
S == INSTANCE InstUserInfixSub WITH \X <- MyPlus
Init == x = 0
Next == x' = x
============================================================================
