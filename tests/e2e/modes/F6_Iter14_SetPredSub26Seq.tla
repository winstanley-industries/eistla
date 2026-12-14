---- MODULE F6_Iter14_SetPredSub26Seq ----
EXTENDS Naturals, SequencesExt

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv == SetToSeq({t \in SUBSET (1..26) : t = {}}) = <<{}>>
====
