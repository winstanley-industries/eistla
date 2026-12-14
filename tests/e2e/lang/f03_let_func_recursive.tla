---- MODULE f03_let_func_recursive ----
EXTENDS Naturals

VARIABLE v

Init ==
  LET sum[n \in 0..4] == IF n = 0 THEN 0 ELSE n + sum[n - 1]
  IN v = sum[0]

Next ==
  LET sum[n \in 0..4] == IF n = 0 THEN 0 ELSE n + sum[n - 1]
  IN v' = (IF sum[v] < 10 THEN v + 1 ELSE 0)

Inv ==
  LET sum[n \in 0..4] == IF n = 0 THEN 0 ELSE n + sum[n - 1]
  IN sum[4] = 10 /\ sum[v] >= v
====
