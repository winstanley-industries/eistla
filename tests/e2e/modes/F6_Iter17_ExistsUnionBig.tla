---- MODULE F6_Iter17_ExistsUnionBig ----
EXTENDS Naturals
ASSUME (\E s \in (SUBSET (1..25)) \cup {{100}} : s = {})
    /\ (\E p \in ((1..5000) \X (1..5000)) \cup {<<1, 2>>} : p = <<1, 2>>)
VARIABLE x

Init == x = 0
Next == UNCHANGED x
====
