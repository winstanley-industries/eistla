--------------------------- MODULE R14ChainMid ---------------------------
EXTENDS Naturals
CONSTANT F(_, _)
VARIABLE v
Sub == INSTANCE R14ChainSub WITH u <- v, F <- F
============================================================================
