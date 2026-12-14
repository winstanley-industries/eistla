---- MODULE f08_eistla_cfg_tuple_record ----
EXTENDS Naturals

CONSTANTS T, R

VARIABLE x

Init == x = 0

Next == x' = x

Inv == (T[1] + R.a) = 2
====
