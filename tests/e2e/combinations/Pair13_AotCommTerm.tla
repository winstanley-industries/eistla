---- MODULE Pair13_AotCommTerm ----
EXTENDS Naturals, Bags, BagsExt, Bitwise, Folds

VARIABLE bag, mask, finished

AddOp(a, b) == a + b
IdOp(a) == a
PickOp(S) == CHOOSE y \in S : TRUE

IsFinished == finished = TRUE

Init ==
    /\ bag = SetToBag({1, 2})
    /\ mask = (3 & 6) | 1
    /\ finished = FALSE

Next ==
    \/ /\ ~finished
       /\ SumBag(bag) < 5
       /\ bag' = bag (+) (2 :> 1)
       /\ mask' = (mask | 4) & 7
       /\ finished' = FALSE
    \/ /\ ~finished
       /\ SumBag(bag) >= 5
       /\ bag' = bag
       /\ mask' = mask
       /\ finished' = TRUE

Inv ==
    /\ MapThenFoldSet(AddOp, 0, IdOp, PickOp, {1, 2, 3}) = 6
    /\ SumBag(bag) \in 3..5
    /\ mask \in 0..7

====
