--------------------- MODULE R15SelectSeqDoublePrimeBad --------------------
EXTENDS Sequences, Naturals
VARIABLE x
Init == x = 0
Next == x' = x /\ Len(SelectSeq(<<x'>>, LAMBDA a : a' = 1)) >= 0
============================================================================
