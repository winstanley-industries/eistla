---- MODULE f08_eistla_cfg_terminal ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Done == x = 1

Inv == x \in {0, 1}
====
