---- MODULE f08_eistla_cfg_alias ----
VARIABLE x

Init == x = 0

Next == x' = x

ViewAlias == [val |-> x]

Inv == x = 0
====
