---- MODULE f03_recursive_base_case ----
EXTENDS Naturals

VARIABLE v

fib[n \in 0..5] ==
  CASE n = 0 -> 0
    [] n = 1 -> 1
    [] OTHER -> fib[n - 1] + fib[n - 2]

Init == v = 0

Next == v' = (v + 1) % 6

Inv ==
  /\ DOMAIN fib = 0..5
  /\ fib[5] = 5
  /\ fib[v] >= 0
====
