---- MODULE M21ExitParity ----
EXTENDS Naturals, TLC

VARIABLE x

Init ==
    /\ x = 0
    /\ TLCGet("diameter") = 1

Next ==
    /\ x < 5
    /\ x' = x + 1
    /\ (x = 0 => TLCSet("exit", TRUE))

Inv ==
    /\ x <= 5
    /\ TLCGet("distinct") >= 1
====
