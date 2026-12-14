---- MODULE F6_Iter6_BagsStrTupErr ----
EXTENDS Bags, Sequences
VARIABLE x
ASSUME BagIn("ab", SetToBag({<<"a", "b">>}))
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
