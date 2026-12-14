---- MODULE f05_t1_circled_ops ----
EXTENDS Naturals

a (+) b == a + b
a (-) b == a - b
a (.) b == a * b
a (/) b == a \div b
a (\X) b == <<a, b>>

VARIABLE x

Init == x = 0

Next == x' = x

Inv ==
    /\ ((3 (+) 4) = 7)
    /\ ((9 (-) 4) = 5)
    /\ ((3 (.) 4) = 12)
    /\ ((9 (/) 2) = 4)
    /\ ((1 (\X) 2) = <<1, 2>>)
====
