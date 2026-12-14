---- MODULE f10_t2_bags_boundaries ----
EXTENDS Bags, Naturals

VARIABLE x

Id(e) == e
SelfOne(e) == e \div e

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ EmptyBag = SetToBag({})
    /\ EmptyBag = <<>>
    /\ BagCardinality(EmptyBag) = 0
    /\ CopiesIn("x", EmptyBag) = 0
    /\ SubBag(EmptyBag) = {EmptyBag}
    /\ (("a" :> 1) (-) ("a" :> 3)) = EmptyBag
    /\ IsABag([a |-> 0]) = FALSE
    /\ IsABag(<<10, 20>>) = TRUE
    /\ BagToSet([a |-> 0]) = {"a"}
    /\ BagOfAll(Id, EmptyBag) = EmptyBag
    /\ BagOfAll(SelfOne, SetToBag({1, 2})) = (1 :> 2)
====
