---- MODULE f08_eistla_cfg_postcondition ----
VARIABLE x

Init == x = 0

Next == x' = x

PostOK == TRUE

Inv == x = 0
====
