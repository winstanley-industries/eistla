---- MODULE W05_FaultyMutexAlias ----
EXTENDS Naturals

CONSTANTS Procs

VARIABLES pc, flag, turn

vars == <<pc, flag, turn>>

Other(p) == CHOOSE q \in Procs : q # p

Init ==
    /\ pc = [p \in Procs |-> "idle"]
    /\ flag = [p \in Procs |-> FALSE]
    /\ turn \in Procs

RaiseFlag(p) ==
    /\ pc[p] = "idle"
    /\ flag' = [flag EXCEPT ![p] = TRUE]
    /\ pc' = [pc EXCEPT ![p] = "wait"]
    /\ UNCHANGED turn

BuggyYield(p) ==
    /\ pc[p] = "wait"
    /\ turn' = p
    /\ pc' = [pc EXCEPT ![p] = "check"]
    /\ UNCHANGED flag

EnterCrit(p) ==
    /\ pc[p] = "check"
    /\ (~flag[Other(p)] \/ turn = p)
    /\ pc' = [pc EXCEPT ![p] = "crit"]
    /\ UNCHANGED <<flag, turn>>

ExitCrit(p) ==
    /\ pc[p] = "crit"
    /\ flag' = [flag EXCEPT ![p] = FALSE]
    /\ pc' = [pc EXCEPT ![p] = "idle"]
    /\ UNCHANGED turn

Next == \E p \in Procs :
    \/ RaiseFlag(p)
    \/ BuggyYield(p)
    \/ EnterCrit(p)
    \/ ExitCrit(p)

MutualExclusion ==
    \A p, q \in Procs : (p # q) => ~(pc[p] = "crit" /\ pc[q] = "crit")

TraceAlias ==
    [
        pc |-> pc,
        flag |-> flag,
        turn |-> turn,
        bothCrit |-> (\A p \in Procs : pc[p] = "crit")
    ]

====
