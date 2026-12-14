---- MODULE f03_multi_arg ----
EXTENDS Naturals

VARIABLE v

grid[x \in 1..2, y \in 1..3] == x * 10 + y

Init == v = 1

Next == v' = (v % 3) + 1

Inv ==
  LET lg[a \in {1, 2}, b \in {10, 20}] == a + b
  IN /\ grid[1, v] = 10 + v
     /\ grid[<<2, v>>] = 20 + v
     /\ lg[2, 20] = 22
====
