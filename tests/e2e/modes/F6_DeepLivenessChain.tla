---- MODULE F6_DeepLivenessChain ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x < 45000 /\ x' = x + 1
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Prop == <>(x = 45000)
====
