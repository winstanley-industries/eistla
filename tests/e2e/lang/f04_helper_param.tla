---- MODULE f04_helper_param ----
EXTENDS Naturals

CONSTANT base
VARIABLE val

Helper == 1
LOCAL Hidden == 99

Add(d) == val' = (val + base + d + Helper) % 5

InBound == val \in 0..4

UseHidden == Hidden + base
====
