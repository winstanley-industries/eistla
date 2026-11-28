--------------------------- MODULE R14ChainTop ---------------------------
EXTENDS Naturals
VARIABLE w
Bad(a) == a
Mid == INSTANCE R14ChainMid WITH v <- w, F <- Bad
Init == w = 0
Next == w' = w
============================================================================
