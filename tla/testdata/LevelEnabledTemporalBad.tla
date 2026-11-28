---------------------- MODULE LevelEnabledTemporalBad -----------------------
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == FALSE /\ ENABLED ([](x = 0))
============================================================================
