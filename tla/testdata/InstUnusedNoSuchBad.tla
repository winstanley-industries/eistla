--------------------------- MODULE InstUnusedNoSuchBad --------------------
VARIABLE x
I == INSTANCE InstUnusedSub WITH F <- NoSuchOp
Init == x = 0
Next == x' = 0
============================================================================
