---- MODULE f04_missing_substitution ----
EXTENDS Naturals

VARIABLE y

Init == y = 0

Next ==
  LET M == INSTANCE f04_helper_param WITH val <- y
  IN M!Add(1)
====
