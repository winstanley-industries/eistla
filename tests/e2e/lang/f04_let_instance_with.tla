---- MODULE f04_let_instance_with ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next ==
  LET M == INSTANCE f04_helper_counter WITH limit <- 3, val <- x
  IN M!Step

Inv ==
  LET M == INSTANCE f04_helper_counter WITH limit <- 3, val <- x
  IN M!InRange
====
