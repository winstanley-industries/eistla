---- MODULE M12OverrideParity ----
EXTENDS Naturals, Sequences
VARIABLE x

N == INSTANCE Naturals
S == INSTANCE Sequences
SI == INSTANCE M12ParitySub WITH K <- 10

MyAdd(a, b) == a * b
Pred(e) == e = (2 + 3)

Init == N!<(1, 2) /\ x = (2 + 3)
Next ==
    /\ N!<(1, 2)
    /\ (   (x = 6 /\ x' = (2 + 3) + 2)
        \/ (x = 5 /\ x' = (2 + 3) + 2))

Inv ==
    /\ x \in {6, 12}
    /\ 2 + 3 = 6
    /\ N!+(2, 3) = 5
    /\ N!+(2 + 3, 1) = 7
    /\ S!SelectSeq(<<5, 6>>, Pred) = <<6>>
    /\ SI!Val(2) = 20
    /\ (LET LN == INSTANCE Naturals IN LN!+(2, 3)) = 5

InvQualified ==
    /\ x \in {5, 7}
    /\ 2 + 3 = 5
    /\ N!+(2, 3) = 6
====
