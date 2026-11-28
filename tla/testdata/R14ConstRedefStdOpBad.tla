----------------------- MODULE R14ConstRedefStdOpBad -----------------------
EXTENDS Sequences
CONSTANT Len
VARIABLE x
Init == x = 0
Next == x' = x
============================================================================
