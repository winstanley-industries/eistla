---- MODULE R17FairnessOpCall ----
EXTENDS Naturals
VARIABLES x, y

Init == x = 0 /\ y = 0
StepX == x = 0 /\ x' = 1 /\ y' = y
StepY == y' = (y + 1) % 2 /\ x' = x
Next == StepX \/ StepY

Pick(a) == IF a = 1 THEN x ELSE y
M == INSTANCE R17FairnessOpCallSub WITH v <- x
P(k) == INSTANCE R17FairnessOpCallMid WITH k <- k, v <- x

SpecPass ==
    /\ Init
    /\ [][Next]_<<x, y>>
    /\ WF_Pick(1)(StepX)
    /\ SF_Pick(1)(StepX)
    /\ WF_M!Op(1)(StepX)
    /\ SF_M!Op(1)(StepX)
    /\ WF_P(1)!N(2)!Op(3)(StepX)

SpecFail ==
    /\ Init
    /\ [][Next]_<<x, y>>
    /\ WF_Pick(2)(StepX)

LiveProp == <>(x = 1)
====
