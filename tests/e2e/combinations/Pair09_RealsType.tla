---- MODULE Pair09_RealsType ----
EXTENDS Reals

VARIABLE weight

TypeOK == weight \in Real /\ weight >= 0.0

TypeGuard == weight <= 3.0 /\ weight < Infinity

Init == weight = 1.5

Next ==
    \/ (weight = 1.5 /\ weight' = 3 / 2 + 0.5)
    \/ (weight = 2.0 /\ weight' = 1.5)

Inv == weight >= 1.5 /\ weight <= 2.0

====
