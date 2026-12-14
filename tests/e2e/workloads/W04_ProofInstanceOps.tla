Prose preamble before the main module header (exercises TLA+ module framing).
\begin{tla}
---- MODULE W04_ProofInstanceOps ----
EXTENDS Naturals

CONSTANTS Bound

VARIABLES pos, tag

vars == <<pos, tag>>

a (+) b == (a + b) % Bound

x^+ == (x + 1) % Bound

-. x == IF x = 0 THEN 0 ELSE Bound - x

--------------------------------------------------------------------------------

Init ==
    /\ pos = 0
    /\ tag = 0

StepWithLetInstance ==
    LET R == INSTANCE W04_RingCounter WITH Bound <- Bound, pos <- pos
    IN /\ R!SubAdvance
       /\ tag' = ((pos^+) (+) 1)

FlipTag ==
    /\ pos' = pos
    /\ tag' = - tag

Next ==
    \/ StepWithLetInstance
    \/ FlipTag

TypeOK ==
    /\ pos \in 0..(Bound - 1)
    /\ tag \in 0..(Bound - 1)

Safe ==
    LET R == INSTANCE W04_RingCounter WITH Bound <- Bound, pos <- pos
    IN R!SubSafe /\ TypeOK

THEOREM InitPreservesType == Init => TypeOK
PROOF
  <1>1. Init => TypeOK
    OBVIOUS
  <1>2. QED
    BY <1>1

LEMMA SafetyLemma == TypeOK => Safe
PROOF OMITTED

====
\end{tla}
Closing narrative commentary after the module terminator.
