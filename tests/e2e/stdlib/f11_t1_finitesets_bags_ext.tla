---- MODULE f11_t1_finitesets_bags_ext ----
EXTENDS FiniteSetsExt, BagsExt, Bags, TLC, Naturals

VARIABLE x

Add(a, b) == a + b
IsEven(n) == n % 2 = 0

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ Min({3, 1, 5}) = 1
    /\ Max({3, 1, 5}) = 5
    /\ Quantify({1, 2, 3, 4}, IsEven) = 2
    /\ FoldSet(Add, 0, {1, 2, 3}) = 6
    /\ ReduceSet(Add, {1, 2, 3}, 10) = 16
    /\ BagAdd(BagAdd(EmptyBag, "a"), "a") = ("a" :> 2)
    /\ BagRemove(("a" :> 2), "a") = ("a" :> 1)
    /\ BagRemove(("a" :> 1), "a") = EmptyBag
    /\ FoldBag(Add, 0, ((1 :> 1) @@ (3 :> 1))) = 4
====
