---- MODULE f04_local_alias_stdlib ----
LOCAL N == INSTANCE Naturals
LOCAL S == INSTANCE Sequences
LOCAL F == INSTANCE FiniteSets

VARIABLE q

Init == q = <<10>>

Next ==
  q' = IF S!Len(q) = 1 THEN S!Append(q, 20) ELSE <<10>>

Inv ==
  /\ F!IsFiniteSet({S!Len(q), 3})
  /\ F!Cardinality({10, 20}) = 2
  /\ S!Len(q) \in N!Nat
====
