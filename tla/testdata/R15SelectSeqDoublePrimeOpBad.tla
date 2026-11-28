-------------------- MODULE R15SelectSeqDoublePrimeOpBad -------------------
EXTENDS Sequences, Naturals
VARIABLE x
P(z) == z' = 1
Init == x = 0
Next == x' = x /\ Len(SelectSeq(<<x'>>, P)) >= 0
============================================================================
