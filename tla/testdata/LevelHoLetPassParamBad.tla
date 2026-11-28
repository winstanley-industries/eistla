----------------------- MODULE LevelHoLetPassParamBad -----------------------
VARIABLE x
Outer(G(_)) == LET Apply(F(_)) == IF FALSE THEN F(x') ELSE x' = x IN Apply(G)
H(a) == a' = 1
Init == x = 0
Next == Outer(H)
============================================================================
