---- MODULE W03_RingLeaderTlcState ----
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS RingNodes

VARIABLES stage, votes, elected

vars == <<stage, votes, elected>>

RingSym == Permutations(RingNodes)

Init ==
    /\ stage = [n \in RingNodes |-> "idle"]
    /\ votes = [n \in RingNodes |-> {}]
    /\ elected = {}

BecomeCandidate(n) ==
    /\ stage[n] = "idle"
    /\ elected = {}
    /\ stage' = [stage EXCEPT ![n] = "candidate"]
    /\ votes' = [votes EXCEPT ![n] = @ \cup {n}]
    /\ UNCHANGED elected

VoteFor(voter, cand) ==
    /\ stage[cand] = "candidate"
    /\ voter \notin votes[cand]
    /\ votes' = [votes EXCEPT ![cand] = @ \cup {voter}]
    /\ UNCHANGED <<stage, elected>>

WinElection(n) ==
    /\ stage[n] = "candidate"
    /\ elected = {}
    /\ Cardinality(votes[n]) * 2 > Cardinality(RingNodes)
    /\ stage' = [stage EXCEPT ![n] = "leader"]
    /\ elected' = elected \cup {n}
    /\ UNCHANGED votes

Next ==
    \/ \E n \in RingNodes : BecomeCandidate(n)
    \/ \E v, c \in RingNodes : VoteFor(v, c)
    \/ \E n \in RingNodes : WinElection(n)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

TlcStateSafeInv ==
    LET ok == TLCSet(0, Cardinality(elected))
    IN /\ ok \in BOOLEAN
       /\ TLCGet(0) = Cardinality(elected)
       /\ TLCGet("level") >= 0
       /\ TLCGet("distinct") >= 0
       /\ Assert(Cardinality(elected) <= 1, "At most one leader allowed")

EventuallyElected == <>(elected # {})

====
