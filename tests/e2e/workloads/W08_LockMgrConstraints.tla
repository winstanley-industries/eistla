---- MODULE W08_LockMgrConstraints ----
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Txns, Resources

VARIABLES locks, txnStep

vars == <<locks, txnStep>>

Init ==
    /\ locks = [r \in Resources |-> "free"]
    /\ txnStep = [t \in Txns |-> 0]

AcquireLock(t, r) ==
    /\ locks[r] = "free"
    /\ txnStep[t] < 3
    /\ locks' = [locks EXCEPT ![r] = t]
    /\ txnStep' = [txnStep EXCEPT ![t] = @ + 1]

ReleaseLock(t, r) ==
    /\ locks[r] = t
    /\ txnStep[t] < 3
    /\ locks' = [locks EXCEPT ![r] = "free"]
    /\ txnStep' = [txnStep EXCEPT ![t] = @ + 1]

RollbackStep(t) ==
    /\ txnStep[t] > 0
    /\ txnStep' = [txnStep EXCEPT ![t] = @ - 1]
    /\ UNCHANGED locks

Next ==
    \/ \E t \in Txns, r \in Resources : AcquireLock(t, r) \/ ReleaseLock(t, r)
    \/ \E t \in Txns : RollbackStep(t)

StateBound == \A t \in Txns : txnStep[t] <= 2

StepMonotone == \A t \in Txns : txnStep'[t] >= txnStep[t]

ExclusiveLockInv ==
    \A r \in Resources : locks[r] \in Txns \cup {"free"}

NoStepJump ==
    [][\A t \in Txns : txnStep'[t] <= txnStep[t] + 1]_vars

PostCheck == TLCGet("distinct") >= 2

====
