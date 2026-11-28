----------------------- MODULE LevelBoxActTemporalBad -----------------------
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\ [][ [](x >= 0) ]_x
============================================================================
