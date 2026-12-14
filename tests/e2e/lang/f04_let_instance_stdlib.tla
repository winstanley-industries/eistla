---- MODULE f04_let_instance_stdlib ----
VARIABLE q

Init == q = <<5>>

Next ==
  LET S == INSTANCE Sequences
  IN q' = IF S!Len(q) = 1 THEN S!Append(q, 6) ELSE <<5>>

Inv ==
  LET F == INSTANCE FiniteSets
  IN F!IsFiniteSet({5, 6}) /\ F!Cardinality({5, 6}) = 2 /\ q \in {<<5>>, <<5, 6>>}
====
