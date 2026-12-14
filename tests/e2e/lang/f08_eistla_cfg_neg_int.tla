---- MODULE f08_eistla_cfg_neg_int ----
EXTENDS Integers

CONSTANT N

VARIABLE x

Init == x = N

Next == x' = x

Inv == x = -1
====
