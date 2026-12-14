---- MODULE F6_Iter13_SurrChkRec ----
EXTENDS Naturals, Sequences

VARIABLE s, n

Init == s = Head("😀") /\ n = 0

Next == n < 2 /\ n' = n + 1 /\ UNCHANGED s

LiveS == <>(s = Head("😀"))
====
