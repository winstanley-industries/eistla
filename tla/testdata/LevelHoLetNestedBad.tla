------------------------- MODULE LevelHoLetNestedBad ------------------------
VARIABLE x
Init == x = 0
Next ==
    LET A(F(_)) == IF FALSE THEN F(x') ELSE x' = x
    IN LET B(a) == a' = 1 IN A(B)
============================================================================
