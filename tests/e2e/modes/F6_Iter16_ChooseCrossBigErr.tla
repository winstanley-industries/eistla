---- MODULE F6_Iter16_ChooseCrossBigErr ----
EXTENDS Naturals
ASSUME (CHOOSE <<a, b>> \in (1..5000000) \X (1..5000000) : a = 1 /\ b = 2) = <<1, 2>>
VARIABLE x

Init == x = 0
Next == x' = x
====
