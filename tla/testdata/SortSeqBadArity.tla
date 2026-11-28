-------------------------- MODULE SortSeqBadArity --------------------------
EXTENDS Sequences, TLC
VARIABLE x
Init == x = SortSeq(<<>>, LAMBDA a : TRUE)
Next == x' = x
=============================================================================
