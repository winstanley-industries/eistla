---- MODULE M21TlcAndBags ----
EXTENDS TLC, Bags, Sequences, Integers, FiniteSets

VARIABLE x

AddOne(v) == v + 1
Id(v) == v
MapToK(v) == IF v = v THEN "k" ELSE "k"

CheckTlcAndBags ==
    /\ 42 \in Any
    /\ Any \in Any
    /\ [a |-> 1] \in [ {"a"} -> Any ]
    /\ {1, 2} \in SUBSET Any
    /\ {1, 2} \subseteq Any
    /\ ~IsFiniteSet(Any)
    /\ ToString(Any) = "ANY"
    /\ (Any \cap {1, 2}) = {1, 2}
    /\ ({1, 2} \ Any) = {}
    /\ JavaTime \in 0..2147483647
    /\ TLCSet(0, "ok")
    /\ TLCGet(0) = "ok"
    /\ TLCEval({1, 2} \cup {3}) = {1, 2, 3}
    /\ RandomElement({10, 20, 30}) \in {10, 20, 30}
    /\ EmptyBag = <<>>
    /\ IsABag(EmptyBag)
    /\ IsABag((1 :> 2))
    /\ BagToSet(SetToBag({1, 2})) = {1, 2}
    /\ BagIn(2, SetToBag({1, 2}))
    /\ CopiesIn(2, (2 :> 3)) = 3
    /\ CopiesIn(2, ((2 :> 2) (+) (2 :> 1))) = 3
    /\ ((2 :> 3) (-) (2 :> 3)) = EmptyBag
    /\ ((2 :> 1) \sqsubseteq (2 :> 2))
    /\ BagCardinality(BagUnion({(1 :> 2), (2 :> 3)})) = 5
    /\ SetToBag({1, 2}) \in SubBag((1 :> 2) (+) (2 :> 2))
    /\ CopiesIn(2, BagOfAll(AddOne, (1 :> 3))) = 3
    /\ ~BagIn("a", [a |-> 0])
    /\ BagUnion({[a |-> 0]}) = [a |-> 0]
    /\ BagUnion({42}) = 42
    /\ BagUnion({[a |-> 1], [b |-> 0]}) = [a |-> 1, b |-> 0]
    /\ BagUnion({[a |-> 1], [a |-> 0]}) = [a |-> 1]
    /\ BagUnion({[a |-> 1], [b |-> -1]}) = [a |-> 1, b |-> -1]
    /\ BagUnion({[a |-> 1], [a |-> -1]}) = [a |-> 0]
    /\ ~BagIn({}, ({1} :> 1))
    /\ ~BagIn(<<1, 3>>, (<<2, "a">> :> 1))
    /\ ~BagIn([a |-> 1, b |-> 3], ([a |-> 2, b |-> "a"] :> 1))
    /\ BagOfAll(Id, [a |-> 0]) = [a |-> 0]
    /\ BagOfAll(Id, [a |-> -1]) = [a |-> -1]
    /\ BagOfAll(MapToK, [a |-> 1, b |-> -1]) = [k |-> 0]
    /\ BagOfAll(Id, <<0, -1>>) = <<0, -1>>
    /\ ([a |-> 0] (-) [b |-> 1]) = EmptyBag
    /\ ([a |-> 2] (-) [a |-> -1]) = [a |-> 3]
    /\ ([a |-> -1] (-) [a |-> -2]) = [a |-> 1]
    /\ ([a |-> 1] (-) [b |-> "z"]) = [a |-> 1]
    /\ ([a |-> 0] \sqsubseteq [b |-> 1])
    /\ ([a |-> -1] \sqsubseteq [b |-> 1])
    /\ ([a |-> -2] \sqsubseteq [a |-> -1])
    /\ ~([a |-> 1] \sqsubseteq [a |-> -1])
    /\ ([a |-> 0] \sqsubseteq [b |-> "z"])

ASSUME CheckTlcAndBags /\ TLCGet("diameter") = 1

Init ==
    /\ x = 0
    /\ TLCGet("level") = 0
    /\ TLCGet("diameter") = 1
    /\ TLCGet("distinct") = 0
    /\ TLCGet("queue") = 0

Next ==
    /\ x < 2
    /\ x' = x + 1
    /\ TLCGet("level") = x + 1
    /\ TLCGet("duration") >= 0

Inv ==
    /\ x \in 0..2
    /\ CheckTlcAndBags
    /\ TLCGet("distinct") >= 1

====
