---- MODULE W09_FairnessLassoReport ----
EXTENDS Naturals, FiniteSets

CONSTANTS Workers

VARIABLES req, ack, stalled

vars == <<req, ack, stalled>>

Init ==
    /\ req = [w \in Workers |-> TRUE]
    /\ ack = [w \in Workers |-> FALSE]
    /\ stalled = FALSE

AckWorker(w) ==
    /\ ~stalled
    /\ req[w]
    /\ ~ack[w]
    /\ ack' = [ack EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<req, stalled>>

ResetCycle ==
    /\ ~stalled
    /\ \A w \in Workers : ack[w]
    /\ ack' = [w \in Workers |-> FALSE]
    /\ UNCHANGED <<req, stalled>>

TriggerStall ==
    /\ ~stalled
    /\ stalled' = TRUE
    /\ UNCHANGED <<req, ack>>

Next ==
    \/ \E w \in Workers : AckWorker(w)
    \/ ResetCycle
    \/ TriggerStall

NextHealthy ==
    \/ \E w \in Workers : AckWorker(w)
    \/ ResetCycle

SpecLasso ==
    Init /\ [][Next]_vars /\ (\A w \in Workers : WF_vars(AckWorker(w)))

SpecHealthy ==
    Init /\ [][NextHealthy]_vars /\ (\A w \in Workers : WF_vars(AckWorker(w))) /\ WF_vars(ResetCycle)

SafetyInv ==
    /\ req \in [Workers -> BOOLEAN]
    /\ ack \in [Workers -> BOOLEAN]
    /\ stalled \in BOOLEAN

AllAcked == \A w \in Workers : ack[w]

WhilePlusProp == (\A w \in Workers : req[w]) -+-> (\E w \in Workers : req[w])

LassoBrokenProp == []<>(AllAcked)

HealthyLiveProp ==
    /\ []<>(AllAcked)

====
