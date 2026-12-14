---- MODULE F6_Iter17d_SetPredCapSymSmall ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
VARIABLES x, y, sp, f
ReadX(v) == x = v
Sp == {p \in (1..3) \X S : ReadX(p[2]) /\ p[1] = 1}
Fn(v) == [p \in (1..3) \X S |-> IF p[1] = 1 THEN v ELSE p[2]]
Init ==
  /\ x \in S
  /\ y \in S
  /\ sp = Sp
  /\ f = Fn(x)
Next ==
  \E nx \in S, ny \in S :
    /\ x' = nx
    /\ y' = ny
    /\ sp' = Sp
    /\ f' = Fn(x)
====
