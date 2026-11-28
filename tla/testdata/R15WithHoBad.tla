--------------------------- MODULE R15WithHoBad ----------------------------
EXTENDS Sequences
VARIABLE x
M == INSTANCE R15WithPrefixPlusSub WITH c <- SelectSeq(<<1>>, 1)
Init == x = 0
Next == x' = x
============================================================================
