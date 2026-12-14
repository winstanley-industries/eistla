---- MODULE Pair06_TlcOpsBags ----
EXTENDS Bags, Naturals

VARIABLE bag, stepCount

BaseBag == TLCEval(SetToBag({1, 2}))

Init ==
    /\ bag = BaseBag
    /\ stepCount = 0

Next ==
    /\ stepCount < 3
    /\ bag' = bag (+) (1 :> 1 @@ 3 :> 1)
    /\ stepCount' = stepCount + 1

Inv ==
    /\ IsABag(bag)
    /\ BagIn(1, bag)
    /\ bag \in Any
    /\ [k \in {1, 2} |-> k] \in [{1, 2} -> Any]
    /\ TLCGet("level") >= 0
    /\ stepCount \in 0..3

====
