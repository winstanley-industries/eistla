---- MODULE M42ParityViewLive ----
EXTENDS Integers, TLC

VARIABLES x, aux

vars == <<x, aux>>
View == x

ASSUME TLCSet(1, 0)

Init ==
    /\ x = 0
    /\ aux \in {0, 1}

Inc ==
    /\ x < 3
    /\ x' = x + 1
    /\ aux' = 1 - aux
    /\ TLCSet(1, TLCGet(1) + 1)

Stay ==
    /\ x = 3
    /\ UNCHANGED vars

Next == Inc \/ Stay

Spec == Init /\ [][Next]_vars /\ WF_vars(Inc)

LiveOk == <>(x = 3)
LiveFail == <>(x = 4)
PostCheck == TLCGet(1) > 0
AliasView == [x |-> x, sum |-> x + aux]

====
