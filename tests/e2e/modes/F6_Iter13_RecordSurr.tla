---- MODULE F6_Iter13_RecordSurr ----
EXTENDS Naturals, Sequences

VARIABLE r, n

Init == r = [k \in {"a"} |-> 0] /\ n = 0

Next ==
  /\ n < 4
  /\ n' = n + 1
  /\ r' = [k \in {Head("😀")} |-> n + 1]

Inv == (n = 0) \/ (n > 0 /\ r[Head("😀")] = n)
====
