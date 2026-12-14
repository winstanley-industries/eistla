---- MODULE M13Iter2PlusMinusOverride ----
EXTENDS Naturals, Sequences, TLC
VARIABLE x

a (+) b == <<1, a, b>>
a (-) b == <<2, a, b>>
MyPlus(a, b) == <<1, a, b>>
MyMinus(a, b) == <<2, a, b>>
MyConcat(a, b) == <<3, a, b>>
F(a, b) == a

ASSUME TLCSet(2, 99)

Init == x = <<(1 + 2 - 3), (1 (+) 2 - 3), (1 + 2 (-) 3), (1 - <<2>> \o <<3>>)>>
Next == x' = x
Inv ==
    /\ x[1] = MyPlus(1, MyMinus(2, 3))
    /\ x[2] = (1 (+) MyMinus(2, 3))
    /\ x[3] = MyPlus(1, (2 (-) 3))
    /\ x[4] = MyMinus(1, MyConcat(<<2>>, <<3>>))
    /\ TLCGet(2) = 99
====
