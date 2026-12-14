---- MODULE f06_t1_while_plus_syntax ----
EXTENDS Naturals

VARIABLE x

WhileCond == (x = 0) -+-> (x = 1)

Init == x = 0

Next == x' = (x + 1) % 2

Spec == Init /\ [][Next]_x /\ WF_x(Next)

Prop == (x = 0) ~> (x = 1)
====
