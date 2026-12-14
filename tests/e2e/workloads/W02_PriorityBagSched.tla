---- MODULE W02_PriorityBagSched ----
EXTENDS Naturals, FiniteSets, Bags

CONSTANTS MaxLoad

VARIABLES pending, dispatched

vars == <<pending, dispatched>>

PrioWeight[p \in 1..2] ==
    IF p = 1 THEN 2 ELSE PrioWeight[p - 1] + 1

Init ==
    /\ pending = SetToBag({1, 2})
    /\ dispatched = 0

Enqueue(p) ==
    /\ dispatched < 2
    /\ BagCardinality(pending) < MaxLoad
    /\ pending' = pending (+) SetToBag({p})
    /\ UNCHANGED dispatched

Dispatch ==
    /\ pending # EmptyBag
    /\ LET top == IF BagIn(1, pending) THEN 1 ELSE 2
       IN /\ pending' = pending (-) SetToBag({top})
          /\ dispatched' = IF dispatched < 2 THEN dispatched + 1 ELSE dispatched

Next ==
    \/ \E p \in 1..2 : Enqueue(p)
    \/ Dispatch

Spec == Init /\ [][Next]_vars /\ WF_vars(Dispatch)

TypeOK ==
    /\ BagToSet(pending) \subseteq {1, 2}
    /\ BagCardinality(pending) <= MaxLoad
    /\ dispatched \in 0..2
    /\ PrioWeight[2] = 3

CapInvariant ==
    /\ CopiesIn(1, pending) <= MaxLoad
    /\ CopiesIn(2, pending) <= MaxLoad
    /\ pending \sqsubseteq ((1 :> MaxLoad) @@ (2 :> MaxLoad))

StrictCapBroken == BagCardinality(pending) < MaxLoad

QueueDrains == (pending # EmptyBag) ~> (pending = EmptyBag)

====
