--------------------------- MODULE FastParityR15 ---------------------------
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

VARIABLE v

Init == v = ("a" :> 0)
Next == v' = ("a" :> (1 - v["a"]))

NextNatStutter ==
    /\ v' = ("a" :> Nat)
    /\ \A b \in DOMAIN v' : ((v'[b] = 1 /\ v'[b] = 2) => FALSE)

InvOk ==
    /\ v = v
    /\ Seq(Nat) = Seq(Nat)
    /\ ~(Seq(Nat) = Seq(Int))
    /\ Seq({1}) = Seq({1})
    /\ ~(Seq({1}) = Seq({2}))
    /\ Cardinality({Seq(Nat), Seq(Nat)}) = 1
    /\ ((Seq(Nat) :> 1) @@ (Seq(Nat) :> 2))[Seq(Nat)] = 1
    /\ [Nat -> {1}] = [Nat -> {1}]
    /\ ~([Nat -> {1}] = [Int -> {1}])
    /\ (([Nat -> {1}] :> 1) @@ ([Nat -> {1}] :> 2))[[Nat -> {1}]] = 1
    /\ (([a |-> [Nat -> {1}]] :> 1) @@ ([a |-> [Nat -> {1}]] :> 2))[[a |-> [Nat -> {1}]]] = 1
    /\ [1..25 -> {0, 1}] = [1..25 -> {0, 1}]
    /\ ~([1..25 -> {0, 1}] = [1..25 -> {0, 2}])
    /\ Cardinality([1..25 -> {0, 1}]) = 33554432
    /\ IsFiniteSet([1..25 -> {0, 1}])
    /\ [1..25 -> {0}] \subseteq [1..25 -> {0, 1}]
    /\ [i \in 1..25 |-> 0] \in [1..25 -> {0, 1}]

InvBadLargeEqEmpty == (v = v) /\ ([1..25 -> {0, 1}] = {})
============================================================================
