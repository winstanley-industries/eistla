---- MODULE f10_t1_realtime ----
EXTENDS RealTime, Naturals

VARIABLE x

Init == x = 0 /\ now = 0

Next == x' = (x + 1) % 3 /\ UNCHANGED now

Spec == Init /\ [][Next]_<<x, now>> /\ RTBound(Next, <<x, now>>, 0, 1)

Inv == x \in 0..2 /\ now = 0
====
