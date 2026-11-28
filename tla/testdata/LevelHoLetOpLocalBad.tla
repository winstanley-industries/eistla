------------------------ MODULE LevelHoLetOpLocalBad ------------------------
VARIABLE x
Op(F(_)) == IF FALSE THEN F(x') ELSE x' = x
Init == x = 0
Next == LET H(a) == a' = 1 IN Op(H)
============================================================================
