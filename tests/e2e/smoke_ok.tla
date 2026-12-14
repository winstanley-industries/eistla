---- MODULE smoke_ok ----
EXTENDS Naturals

VARIABLE step

Init == step = 0

Next == IF step < 3 THEN step' = step + 1 ELSE step' = 0

Inv == step \in 0..3
====
