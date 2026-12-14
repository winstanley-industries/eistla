---- MODULE f03_let_func_single ----
EXTENDS Naturals

VARIABLE v

Init == v = 0

Next ==
  LET sq[k \in 0..3] == k * k
  IN v' = (IF sq[v] < 9 THEN v + 1 ELSE 0)

Inv ==
  LET off[k \in 0..3] == k + 10
  IN off[v] = v + 10 /\ v \in 0..3
====
