---- MODULE f04_implicit_substitution ----
EXTENDS Naturals

CONSTANT base
VARIABLE val

Init == val = 0

Next ==
  LET M == INSTANCE f04_helper_param
  IN M!Add(1)

Inv ==
  LET M == INSTANCE f04_helper_param
  IN M!InBound
====
