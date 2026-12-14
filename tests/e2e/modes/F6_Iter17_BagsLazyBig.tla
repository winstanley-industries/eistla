---- MODULE F6_Iter17_BagsLazyBig ----
EXTENDS Naturals, Bags
B == [n \in (1..5000000) \X {1} |-> 2]
ASSUME BagIn(<<1, 1>>, B) /\ CopiesIn(<<1, 1>>, B) = 2 /\ ~BagIn(<<0, 1>>, B) /\ CopiesIn(<<0, 1>>, B) = 0
VARIABLE x

Init == x = 0
Next == UNCHANGED x
====
