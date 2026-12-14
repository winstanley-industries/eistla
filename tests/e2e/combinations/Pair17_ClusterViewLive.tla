---- MODULE Pair17_ClusterViewLive ----
EXTENDS Naturals

VARIABLE phase, aux

vars == <<phase, aux>>

ViewProj == phase

Init ==
    /\ phase = 0
    /\ aux = 0

Advance ==
    /\ phase' = (phase + 1) % 3
    /\ aux' = (aux + 1) % 4

Spec == Init /\ [][Advance]_vars /\ WF_vars(Advance)

Inv == phase \in 0..2
Live == []<>(phase = 2)

====
