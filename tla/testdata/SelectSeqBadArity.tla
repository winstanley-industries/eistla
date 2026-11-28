------------------------- MODULE SelectSeqBadArity -------------------------
EXTENDS Sequences
VARIABLE x
Init == x = SelectSeq(<<>>, LAMBDA a, b : TRUE)
Next == x' = x
=============================================================================
