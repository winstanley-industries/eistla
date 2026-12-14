---- MODULE M21RealTimeParity ----
EXTENDS RealTime, Naturals

VARIABLE x

Init == x = 0 /\ now = 0

Step == x' = (x + 1) % 3 /\ UNCHANGED now

Spec == Init /\ [][Step]_<<x, now>> /\ RTBound(Step, <<x, now>>, 0, 1)

Inv == x \in 0..2 /\ now >= 0

====
