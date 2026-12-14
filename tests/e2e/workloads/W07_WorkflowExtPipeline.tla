---- MODULE W07_WorkflowExtPipeline ----
EXTENDS Naturals, Sequences, FiniteSets, SequencesExt, FiniteSetsExt, Functions

CONSTANTS Stages

VARIABLES queue, done, weights

vars == <<queue, done, weights>>

Init ==
    /\ queue = <<"ingest">>
    /\ done = {}
    /\ weights = [s \in Stages |-> IF s = "ingest" THEN 1 ELSE IF s = "validate" THEN 2 ELSE 3]

EnqueueNext(s) ==
    /\ s \in Stages
    /\ s \notin done
    /\ s \notin ToSet(queue)
    /\ queue' = Snoc(s, queue)
    /\ UNCHANGED <<done, weights>>

CompleteHead ==
    /\ queue # <<>>
    /\ LET head == Head(queue)
       IN /\ queue' = Tail(queue)
          /\ done' = done \cup {head}
          /\ UNCHANGED weights

Next ==
    \/ \E s \in Stages : EnqueueNext(s)
    \/ CompleteHead

TypeOK ==
    /\ ToSet(queue) \subseteq Stages
    /\ done \subseteq Stages
    /\ weights \in [Stages -> 1..3]

TerminalDone ==
    /\ done = Stages
    /\ queue = <<>>

PipelineInv ==
    /\ ToSet(queue) \cap done = {}
    /\ SumSet({weights[s] : s \in done}) <= 6
    /\ Max(Range(weights)) = 3
    /\ DOMAIN Restrict(weights, done) = done
    /\ Quantify(Stages, LAMBDA s : s \in done) = Cardinality(done)
    /\ ToSet(Reverse(queue)) = ToSet(queue)

====
