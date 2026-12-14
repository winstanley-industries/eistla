---- MODULE M18_B5_ClusterStdlib ----
EXTENDS Naturals, Sequences, FiniteSets, Bags, SequencesExt

VARIABLE seq, bag

Init == seq = <<1>> /\ bag = SetToBag({1})

Next ==
    IF Len(seq) < 4
    THEN /\ seq' = Append(seq, Len(seq) + 1)
         /\ bag' = bag (+) SetToBag({Len(seq) + 1})
    ELSE /\ seq' = <<1>>
         /\ bag' = SetToBag({1})

Inv ==
    /\ BagCardinality(bag) = Len(seq)
    /\ Cardinality(ToSet(seq)) = Len(seq)
    /\ Len(seq) \in 1..4
====
