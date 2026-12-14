---- MODULE f08_eistla_cfg_param_const ----
EXTENDS Naturals

CONSTANT F(_)

VARIABLE x

Init == x = F(1)

Next == x' = x

Inv == F(1) = 99
====
