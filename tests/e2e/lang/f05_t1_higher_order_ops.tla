---- MODULE f05_t1_higher_order_ops ----
EXTENDS Naturals

Apply2(F(_, _), p, q) == F(p, q)
Apply1(G(_), p) == G(p)

a (+) b == a * 10 + b
Inc(p) == p + 1

VARIABLE x

Init == x = Apply2((+), Apply1(Inc, 1), 3)

Next == x' = x

Inv == x = 23
====
