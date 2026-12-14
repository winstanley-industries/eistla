---- MODULE f11_t1_sequences_ext ----
EXTENDS SequencesExt, Naturals

VARIABLE x

GtFive(e) == e > 5

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ Cons(0, <<1, 2>>) = <<0, 1, 2>>
    /\ Snoc(3, <<1, 2>>) = <<1, 2, 3>>
    /\ Front(<<1, 2, 3>>) = <<1, 2>>
    /\ Last(<<1, 2, 3>>) = 3
    /\ Reverse(<<1, 2, 3>>) = <<3, 2, 1>>
    /\ RemoveAt(<<10, 20, 30>>, 2) = <<10, 30>>
    /\ ToSet(<<1, 2, 1>>) = {1, 2}
    /\ SelectInSeq(<<4, 7, 9>>, GtFive) = 2
    /\ InsertAt(<<1, 3>>, 2, 2) = <<1, 2, 3>>
====
