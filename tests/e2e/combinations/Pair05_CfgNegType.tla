---- MODULE Pair05_CfgNegType ----
EXTENDS Integers

CONSTANT Offset, Pair
VARIABLE pos, done

TypeOK ==
    /\ pos \in -2..4
    /\ done \in BOOLEAN

TypeBound == pos >= -1 /\ pos <= 3

IsTerminal == done = TRUE

Init ==
    /\ pos = Offset
    /\ done = FALSE

Next ==
    \/ /\ ~done
       /\ pos < Pair[2]
       /\ pos' = pos + Pair[1]
       /\ done' = FALSE
    \/ /\ ~done
       /\ pos >= Pair[2]
       /\ pos' = pos
       /\ done' = TRUE

Inv == Offset = -1 /\ Pair = <<1, 2>> /\ pos \in -1..2

====
