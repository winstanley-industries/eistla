---- MODULE F6_Iter17e_FnInitNextBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
VARIABLES x, y, z, f

Fn(a, b) == [p \in (1..5000000) \X S |-> IF p[1] = 1 THEN a ELSE IF p[1] = 2 THEN b ELSE p[2]]

Init == x \in S /\ y \in S /\ z \in S /\ f = Fn(x, y)
Next == \E nx \in S, ny \in S : x' = nx /\ y' = ny /\ z' = z /\ f' = Fn(x', y')
====
