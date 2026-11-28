---- MODULE R16SubscriptModCall ----
EXTENDS Naturals
VARIABLE x

Init == x = 0
Next == x' = (x + 1) % 2
M(k) == INSTANCE R16SubscriptModCallSub WITH v <- x
P(k) == INSTANCE R16SubscriptModCallMid WITH k <- k, v <- x

Spec == Init /\ [][Next]_M(1)!w /\ WF_M(1)!w(Next)
Prop == [][Next]_P(1)!N(2)!w
====
