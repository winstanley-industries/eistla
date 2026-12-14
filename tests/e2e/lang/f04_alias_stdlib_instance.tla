---- MODULE f04_alias_stdlib_instance ----
N == INSTANCE Naturals
S == INSTANCE Sequences

VARIABLE q

Init == q = <<1>>

Next ==
  q' = IF S!Len(q) = 1 THEN S!Append(q, 2) ELSE <<1>>

Inv ==
  /\ S!Head(q) = 1
  /\ S!Len(q) \in N!Nat
  /\ S!Len(q) \in {1, 2}
====
