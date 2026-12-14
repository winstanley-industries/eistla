---- MODULE F6_Iter5bDiffSub26Sub25Err ----
EXTENDS Integers
ASSUME (SUBSET (1..26) \ SUBSET (1..25)) = {}
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
