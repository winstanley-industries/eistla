---- MODULE f05_t2_ho_arity_mismatch ----
EXTENDS Naturals

Apply2(F(_, _), p, q) == F(p, q)
Inc(p) == p + 1

VARIABLE x

Init == x = Apply2(Inc, 1, 2)

Next == x' = x
====
