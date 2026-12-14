---- MODULE f04_parameterized_instance ----
EXTENDS Naturals

VARIABLE x

Inst(b) == INSTANCE f04_helper_param WITH base <- b, val <- x

Init == x = 0

Next ==
  LET LInst(b) == INSTANCE f04_helper_param WITH base <- b, val <- x
  IN LInst(1)!Add(1)

Inv == Inst(2)!InBound /\ Inst(2)!UseHidden = 101
====
