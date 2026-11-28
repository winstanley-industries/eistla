------------------------ MODULE LevelHoLetIndirectBad -----------------------
VARIABLE x
Id(a) == a' = 1
Wrap(G(_), v) == IF FALSE THEN G(v) ELSE TRUE
Init == x = 0
Next == LET Apply(F(_)) == Wrap(F, x') IN Apply(Id) /\ x' = x
============================================================================
