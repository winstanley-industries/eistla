---- MODULE f08_t1_cfg_constraints_and_type ----
EXTENDS Naturals

VARIABLE hist

Init == hist = 0

Next == hist' = hist + 1

Bound == hist < 3

ActBound == hist' < 2

TypeOK == hist \in 0..2

TypeC == hist >= 0
====
