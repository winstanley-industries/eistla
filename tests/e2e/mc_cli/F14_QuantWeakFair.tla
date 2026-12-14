---- MODULE F14_QuantWeakFair ----
EXTENDS Integers
VARIABLE f

S == {1, 2}
Init == f = [i \in S |-> 0]
Flip(i) == f' = [f EXCEPT ![i] = 1 - f[i]]
Next == \E i \in S : Flip(i)
Spec == Init /\ [][Next]_f /\ (\A i \in S : WF_f(Flip(i)))

LiveProp == \A i \in S : []<>(f[i] = 1)
====
