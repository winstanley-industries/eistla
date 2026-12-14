---- MODULE f06_t1_ee_syntax ----
EXTENDS Naturals

VARIABLE x

ExistT == \EE t : (t = 0) /\ [][t' = t]_t
LetExist == LET e == \EE s : [](s = s) IN e

Init == x = 0

Next == x' = (x + 1) % 2

Spec == Init /\ [][Next]_x

Inv == x \in {0, 1}

Prop == []Inv
====
