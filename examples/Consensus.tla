---- MODULE Consensus ----
EXTENDS ConsensusTypes, Sequences, FiniteSets, TLC

CONSTANTS FaultAllowDualLeader, HaltOnCommit

VARIABLES term, role, votedFor, leaders, committed

Base == INSTANCE ConsensusBase

Roles == {"follower", "candidate", "leader"}

RECURSIVE LeaderCount(_)
LeaderCount(S) ==
    IF S = {} THEN 0
    ELSE LET n == CHOOSE x \in S : TRUE
             add == IF role[n] = "leader" THEN 1 ELSE 0
         IN add + LeaderCount(S \ {n})

TypeOK ==
    /\ term \in [Nodes -> Terms]
    /\ role \in [Nodes -> Roles]
    /\ votedFor \in [Nodes -> Nodes \cup {"none"}]
    /\ leaders \subseteq [term : Terms, node : Nodes]
    /\ committed \subseteq [term : Terms, val : Values]

Init ==
    /\ term = [n \in Nodes |-> 1]
    /\ role = [n \in Nodes |-> "follower"]
    /\ votedFor = [n \in Nodes |-> "none"]
    /\ leaders = {}
    /\ committed = {}

NotHalted == ~(HaltOnCommit /\ committed # {})

StartElection(n) ==
    /\ NotHalted
    /\ term[n] < MaxTerm
    /\ role' = [role EXCEPT ![n] = "candidate"]
    /\ term' = [term EXCEPT ![n] = term[n] + 1]
    /\ votedFor' = [votedFor EXCEPT ![n] = n]
    /\ UNCHANGED <<leaders, committed>>

Vote(voter, cand) ==
    /\ NotHalted
    /\ role[cand] = "candidate"
    /\ term[voter] <= term[cand]
    /\ (term[voter] < term[cand] \/ votedFor[voter] = "none" \/ votedFor[voter] = cand)
    /\ term' = [term EXCEPT ![voter] = term[cand]]
    /\ votedFor' = [votedFor EXCEPT ![voter] = cand]
    /\ role' = IF term[voter] < term[cand]
               THEN [role EXCEPT ![voter] = "follower"]
               ELSE role
    /\ UNCHANGED <<leaders, committed>>

BecomeLeader(cand) ==
    /\ NotHalted
    /\ role[cand] = "candidate"
    /\ (FaultAllowDualLeader \/ Base!CanWinQuorum(term, votedFor, cand))
    /\ role' = [role EXCEPT ![cand] = "leader"]
    /\ leaders' = leaders \cup {[term |-> term[cand], node |-> cand]}
    /\ UNCHANGED <<term, votedFor, committed>>

CommitValue(n, v) ==
    /\ NotHalted
    /\ role[n] = "leader"
    /\ \A prev \in committed : prev.term = term[n] => prev.val = v
    /\ committed' = committed \cup {[term |-> term[n], val |-> v]}
    /\ UNCHANGED <<term, role, votedFor, leaders>>

Next ==
    \E n \in Nodes :
        \/ StartElection(n)
        \/ BecomeLeader(n)
        \/ \E voter \in Nodes : Vote(voter, n)
        \/ \E v \in Values : CommitValue(n, v)

Spec == Init /\ [][Next]_<<term, role, votedFor, leaders, committed>>

SingleLeaderPerTerm ==
    \A a, b \in leaders : a.term = b.term => a.node = b.node

SingleCommittedPerTerm ==
    \A a, b \in committed : a.term = b.term => a.val = b.val

WitnessCommitted == committed = {}

====
