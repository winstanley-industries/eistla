---- MODULE f06_t1_aa_syntax ----
EXTENDS Naturals

VARIABLE x

AllT == \AA t : [](t = t)
AllParam(P(_)) == \AA t : P(t)

Init == x = 0

Next == x' = (x + 1) % 2

Spec == Init /\ [][Next]_x

Prop == [](x \in {0, 1})
====
