---- MODULE M18_T3_ClusterView ----
EXTENDS Naturals

VARIABLE pub, priv

Init == pub = 0 /\ priv = 0

Next ==
    /\ pub' = (pub + 1) % 3
    /\ priv' = (priv + 1) % 4

Proj == pub

Inv == pub \in 0..2 /\ priv \in 0..3
====
