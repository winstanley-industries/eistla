---- MODULE FastParityR16 ----
VARIABLE x

Init == x = [a |-> {}, b |-> 1]
Next == x' = x

S == { r \in [b : {1, 2}, a : SUBSET {10, 20, 30}] : x.b # 99 }
ExpectedS == { [a |-> a, b |-> b] : a \in SUBSET {10, 20, 30}, b \in {1, 2} }

Inv1 == S = ExpectedS
Inv2 == \A a \in SUBSET {10, 20, 30}, b \in {1, 2} : [a |-> a, b |-> b] \in S
F == [k \in S |-> k.b]
InvFunc == F[[a |-> {10}, b |-> 1]] = 1 /\ DOMAIN F = S

SInter == { r \in ([b : {1, 2}, a : SUBSET {10, 20}] \cap [b : {1, 2}, a : SUBSET {10, 20}]) : r.b = 1 }
ExpectedInter == { [a |-> a, b |-> 1] : a \in SUBSET {10, 20} }
SDiff == { r \in ([b : {1, 2}, a : SUBSET {10, 20}] \ {[a |-> {}, b |-> 2]}) : TRUE }
ExpectedDiff == ExpectedInter \cup { [a |-> a, b |-> 2] : a \in (SUBSET {10, 20}) \ {{}} }

InvWrappers ==
    /\ SInter = ExpectedInter
    /\ SDiff = ExpectedDiff
    /\ [a |-> {10}, b |-> 1] \in SInter
    /\ [a |-> {}, b |-> 2] \notin SDiff
====
