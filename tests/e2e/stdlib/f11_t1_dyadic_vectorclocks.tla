---- MODULE f11_t1_dyadic_vectorclocks ----
EXTENDS DyadicRationals, VectorClocks, Naturals

VARIABLE x

C1 == [p1 |-> 1, p2 |-> 0]
C2 == [p1 |-> 1, p2 |-> 1]

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ IsDyadicRational(Zero)
    /\ IsDyadicRational(One)
    /\ IsDyadicRational(Half(One))
    /\ Add(Half(One), Half(One)) = One
    /\ Add(Zero, One) = One
    /\ IsCausalOrder(<<C1, C2>>, LAMBDA c : c)
    /\ IsCausalOrder(
           CausalOrder(
               <<[node |-> "p2", vc |-> C2], [node |-> "p1", vc |-> C1]>>,
               LAMBDA e : e.vc,
               LAMBDA e : e.node,
               LAMBDA vc : DOMAIN vc
           ),
           LAMBDA e : e.vc
       )
====
