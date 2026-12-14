---- MODULE F6_D1_BagAddErr ----
EXTENDS Bags, BagsExt, Naturals
VARIABLE b

Init == b = SetToBag({1})
Next == b' = BagAdd(b, 2 :> 1)
====
