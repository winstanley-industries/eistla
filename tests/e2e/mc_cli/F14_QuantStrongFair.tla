---- MODULE F14_QuantStrongFair ----
EXTENDS Integers
VARIABLE f

S == {1, 2}
Init == f = [i \in S |-> 0]
Toggle(i) == f[i] \in {0, 1} /\ f' = [f EXCEPT ![i] = 1 - f[i]]
Advance(i) == f[i] = 1 /\ f' = [f EXCEPT ![i] = 2]
Done == (\A i \in S : f[i] = 2) /\ UNCHANGED f
Next == (\E i \in S : Toggle(i) \/ Advance(i)) \/ Done
Spec == Init /\ [][Next]_f /\ (\A i \in S : WF_f(Toggle(i)) /\ SF_f(Advance(i)))

GoalProp == \A i \in S : <>(f[i] = 2)
====
