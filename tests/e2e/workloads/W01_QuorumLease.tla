---- MODULE W01_QuorumLease ----
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS ClientNodes, MaxEpoch

VARIABLES epoch, votes, owner, auditTick

vars == <<epoch, votes, owner, auditTick>>

SetSize[S \in SUBSET ClientNodes] ==
    IF S = {} THEN 0
    ELSE LET pick == CHOOSE x \in S : TRUE
         IN 1 + SetSize[S \ {pick}]

Quorums == {q \in SUBSET ClientNodes : SetSize[q] * 2 > SetSize[ClientNodes]}

Core == INSTANCE W01_LeaseCore WITH
    Holders <- ClientNodes,
    Quorums <- Quorums,
    MaxEpoch <- MaxEpoch,
    epoch <- epoch,
    votes <- votes,
    owner <- owner

Init ==
    /\ Core!InitCore
    /\ auditTick = 0

StepCore ==
    /\ Core!NextCore
    /\ auditTick' = 1 - auditTick

Next ==
    \/ StepCore
    \/ (owner # "none" /\ auditTick' = 1 - auditTick /\ UNCHANGED <<epoch, votes, owner>>)

Spec == Init /\ [][Next]_vars /\ WF_vars(StepCore)

LeaseView == <<epoch, votes, owner>>

NodeSym == Permutations(ClientNodes)

TypeOK == Core!CoreTypeOK /\ auditTick \in 0..1

LeaseSafety == Core!AtMostOneOwner

LeaseEventuallyGranted == <>(owner # "none")

====
