---- MODULE f05_t1_prefix_postfix ----
EXTENDS Naturals

-. a == a + 100
a^+ == a + 1
a^* == a * 2
a^# == a + 10

VARIABLE x

Init == x = 0

Next == x' = x

Inv == (-5 = 105) /\ (2^+ = 3) /\ (3^* = 6) /\ (4^# = 14)
====
