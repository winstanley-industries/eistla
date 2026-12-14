---- MODULE Pair02_FuncLetInst ----
EXTENDS Naturals

VARIABLE state

N == INSTANCE Naturals
FS == INSTANCE FiniteSets

tri[n \in 0..3] ==
    IF n = 0 THEN 0 ELSE n + tri[n - 1]

Init == state = 0

Next ==
    LET M == INSTANCE Pair02_Sub WITH Cap <- tri[2], pos <- state
    IN  M!SubNext

Inv ==
    LET dbl[k \in 0..3] == k * 2
        M == INSTANCE Pair02_Sub WITH Cap <- tri[2], pos <- state
    IN  M!SubOk /\ state \in N!Nat /\ state <= dbl[FS!Cardinality({1, 2})]

LEMMA TriZero == tri[0] = 0
<1>a. tri[0] = 0
  OBVIOUS
<1>b. QED
  BY <1>a

====
