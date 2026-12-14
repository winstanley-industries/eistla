---- MODULE M17_T4_AotRandomSim ----
EXTENDS Naturals, TLC

VARIABLE val

Init == val = 0

Next == val' = RandomElement(0..3)

Inv == val \in 0..3
====
