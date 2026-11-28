------------------------ MODULE LevelAssumeStateBad -------------------------
EXTENDS Naturals
VARIABLE x
ASSUME TRUE \/ x = 0
Init == x = 0
Next == x' = x
============================================================================
