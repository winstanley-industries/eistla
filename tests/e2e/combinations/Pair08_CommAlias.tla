---- MODULE Pair08_CommAlias ----
EXTENDS Naturals, Sequences, FiniteSets, SequencesExt, FiniteSetsExt

VARIABLE seq

Init == seq = <<1, 2>>

Next ==
    /\ Len(seq) < 4
    /\ seq' = Snoc(Len(seq) + 1, seq)

Inv == Len(seq) <= 3

AliasView ==
    LET elems == Range(seq)
    IN  [
            seq |-> seq,
            rev |-> Reverse(seq),
            maxVal |-> Max(elems),
            total |-> SumSet(elems)
        ]

====
