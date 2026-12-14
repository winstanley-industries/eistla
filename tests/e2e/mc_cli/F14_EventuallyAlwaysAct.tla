---- MODULE F14_EventuallyAlwaysAct ----
EXTENDS Integers
VARIABLES x, y

vars == <<x, y>>
Init == x = 0 /\ y = 0
Wobble == x = 0 /\ y' = 1 - y /\ UNCHANGED x
MoveToOne == x = 0 /\ x' = 1 /\ UNCHANGED y
Stay == x = 1 /\ UNCHANGED vars
Next == Wobble \/ MoveToOne \/ Stay
Spec == Init /\ [][Next]_vars /\ WF_vars(MoveToOne)

PropEA == <>[][Stay]_vars
====
