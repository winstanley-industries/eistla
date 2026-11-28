------------------------ MODULE LevelHoLetIfFalseBad ------------------------
VARIABLE x
Id(a) == a' = 1
Init == x = 0
Next == LET Apply(G(_)) == IF FALSE THEN G(x') ELSE x' = x IN Apply(Id)
============================================================================
