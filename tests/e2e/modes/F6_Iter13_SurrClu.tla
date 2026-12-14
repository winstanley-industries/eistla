---- MODULE F6_Iter13_SurrClu ----
EXTENDS Naturals, Sequences

VARIABLE s, n

Init == s = "" /\ n = 0

Next ==
  /\ n < 6
  /\ n' = n + 1
  /\ s' = IF n = 0 THEN Head("😀") ELSE Tail("😀")

Inv ==
  (n = 0) \/ (n > 0 /\ s \o s = IF n = 1 THEN Head("😀") \o Head("😀") ELSE Tail("😀") \o Tail("😀"))
====
