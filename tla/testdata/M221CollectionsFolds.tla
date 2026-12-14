---- MODULE M221CollectionsFolds ----
EXTENDS Integers, Sequences, FiniteSets, TLC, Folds, FiniteSetsExt, Functions
BE == INSTANCE BagsExt

VARIABLE step

Init == step = 0
Next == step < 2 /\ step' = step + 1

Inv ==
    /\ MapThenFoldSet(LAMBDA a, b : a - b, 0, LAMBDA x : x * 2, LAMBDA s : CHOOSE e \in s : TRUE, 1..3) = 4
    /\ FoldSet(LAMBDA x, y : x + y, 0, 1..4) = 10
    /\ ReduceSet(LAMBDA x, y : x + y, 1..4, 0) = 10
    /\ SumSet(1..4) = 10
    /\ ProductSet(1..4) = 24
    /\ MapThenSumSet(LAMBDA x : x + 1, 1..3) = 9
    /\ Quantify(1..10, LAMBDA x : x % 2 = 0) = 5
    /\ Cardinality(kSubset(2, {1, 2, 3})) = 3
    /\ kSubset(5, {1, 2}) = {}
    /\ ChooseUnique(1..4, LAMBDA x : x = 3) = 3
    /\ Max({3, 1, 4}) = 4
    /\ Min({3, 1, 4}) = 1
    /\ SymDiff({1, 2}, {2, 3}) = {1, 3}
    /\ FlattenSet({{1}, {2, 3}}) = {1, 2, 3}
    /\ BE!BagAdd((1 :> 2), 1)[1] = 3
    /\ BE!SumBag((1 :> 2) @@ (2 :> 1)) = 4
    /\ BE!ProductBag((2 :> 2) @@ (3 :> 1)) = 12
    /\ BE!FoldBag(LAMBDA a, x : a + x, 0, (1 :> 2) @@ (2 :> 1)) = 4
    /\ BE!MapThenFoldBag(LAMBDA a, b : a + b, 0, LAMBDA x : x * 2, LAMBDA s : CHOOSE e \in s : TRUE, (1 :> 1) @@ (2 :> 1)) = 6
    /\ BE!MapThenFoldBag(LAMBDA a, b : a \o b, <<>>, LAMBDA e : <<e>>, LAMBDA S : Min(S), (1 :> 2) @@ (2 :> 1) @@ (3 :> 3)) = <<1, 1, 2, 3, 3, 3>>
    /\ BE!MapThenFoldBag(LAMBDA acc, fx : acc \o fx, <<>>, LAMBDA e : <<e * 10>>, LAMBDA S : Min(S), (1 :> 2) @@ (2 :> 1)) = <<10, 10, 20>>
    /\ BE!MapThenFoldBag(LAMBDA a, b : a \o b, <<>>, LAMBDA e : <<e>>, LAMBDA S : Min(S), <<>>) = <<>>
    /\ Restrict([x \in {1, 2, 3} |-> x * 10], {1, 2}) = [x \in {1, 2} |-> x * 10]
    /\ Range([x \in {1, 2} |-> x * 10]) = {10, 20}
    /\ IsInjective([a |-> 1, b |-> 2])
    /\ ~IsInjective([a |-> 1, b |-> 1])
    /\ AntiFunction([x \in {1, 2} |-> x * 10])[20] = 2
    /\ FoldFunctionOnSet(LAMBDA v, acc : v + acc, 0, [x \in {1, 2, 3} |-> x * 10], {1, 3}) = 40
    /\ SumFunction([x \in {1, 2} |-> x * 10]) = 30
    /\ step \in 0..2
====
