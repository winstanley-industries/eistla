---- MODULE f10_t1_bags_core ----
EXTENDS Bags, Naturals

VARIABLE b

DoubleKey(e) == e * 2

B0 == SetToBag({1, 2})
B1 == B0 (+) (1 :> 2)

ASSUME PrintT("bags_core_init")

Init == b = B0

Next ==
    IF b = B0
    THEN b' = B1
    ELSE b' = B0

Inv ==
    /\ IsABag(b)
    /\ IsABag(EmptyBag)
    /\ BagToSet(B1) = {1, 2}
    /\ BagIn(1, b)
    /\ ~BagIn(3, b)
    /\ CopiesIn(1, B1) = 3
    /\ CopiesIn(2, B1) = 1
    /\ CopiesIn(9, B1) = 0
    /\ (B1 (-) (1 :> 2)) = ((1 :> 1) @@ (2 :> 1))
    /\ BagUnion({B0, (2 :> 2)}) = ((1 :> 1) @@ (2 :> 3))
    /\ B0 \sqsubseteq B1
    /\ ~(B1 \sqsubseteq B0)
    /\ B0 \in SubBag(B1)
    /\ EmptyBag \in SubBag(B0)
    /\ BagOfAll(DoubleKey, B0) = ((2 :> 1) @@ (4 :> 1))
    /\ BagCardinality(b) \in {2, 4}
====
