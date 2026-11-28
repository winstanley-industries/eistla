------------------- MODULE SpeculativeSlowDeadBranch ---------------------
EXTENDS Naturals, FiniteSets

VARIABLE x

Pick(c, v) == IF c THEN v ELSE 0
Slow == Cardinality({i \in 1..5000000 : i = 1})
RECURSIVE SlowF(_)
SlowF(n) == IF n <= 0 THEN 0 ELSE SlowF(n - 1) + 1

Init == x = Pick(FALSE, Slow)
          + Pick(FALSE, SlowF(100000))
          + (LET s == Slow IN Pick(FALSE, s))
          + (LET r == SlowF(100000) IN Pick(FALSE, r))
Next == x' = x
=============================================================================
