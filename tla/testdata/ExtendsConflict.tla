---- MODULE ExtendsConflict ----
EXTENDS ExtConflictA, ExtConflictB
VARIABLE x
M == INSTANCE ExtConflictTop
Init == x = 0
Next == x' = 1 - x
Inv == x \in {0, 1} /\ Foo = 1 /\ Bar = 12 /\ M!Foo = 1 /\ M!Bar = 12
=============================================================================
