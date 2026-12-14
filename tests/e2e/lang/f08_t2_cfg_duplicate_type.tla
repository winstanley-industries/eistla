---- MODULE f08_t2_cfg_duplicate_type ----
EXTENDS Naturals

VARIABLE x

TypeOK == x \in {0}

Init == x = 0

Next == x' = x
====
