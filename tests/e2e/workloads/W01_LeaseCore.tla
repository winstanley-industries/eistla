---- MODULE W01_LeaseCore ----
EXTENDS Naturals, FiniteSets

CONSTANTS Holders, Quorums, MaxEpoch

VARIABLES epoch, votes, owner

coreVars == <<epoch, votes, owner>>

InitCore ==
    /\ epoch = 1
    /\ votes = [h \in Holders |-> {}]
    /\ owner = "none"

CastVote(voter, cand) ==
    /\ owner = "none"
    /\ voter \notin votes[cand]
    /\ votes' = [votes EXCEPT ![cand] = @ \cup {voter}]
    /\ UNCHANGED <<epoch, owner>>

GrantLease(cand) ==
    /\ owner = "none"
    /\ \E q \in Quorums : q \subseteq votes[cand]
    /\ owner' = cand
    /\ UNCHANGED <<epoch, votes>>

ExpireLease ==
    /\ owner # "none"
    /\ epoch < MaxEpoch
    /\ epoch' = epoch + 1
    /\ owner' = "none"
    /\ votes' = [h \in Holders |-> {}]

NextCore ==
    \/ \E v, c \in Holders : CastVote(v, c)
    \/ \E c \in Holders : GrantLease(c)
    \/ ExpireLease

CoreTypeOK ==
    /\ epoch \in 1..MaxEpoch
    /\ votes \in [Holders -> SUBSET Holders]
    /\ owner \in Holders \cup {"none"}

AtMostOneOwner ==
    Cardinality({h \in Holders : owner = h}) <= 1

====
