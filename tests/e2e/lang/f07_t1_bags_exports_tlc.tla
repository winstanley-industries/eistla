---- MODULE f07_t1_bags_exports_tlc ----
EXTENDS Bags

VARIABLE x

Init == x = (1 :> 2) @@ (3 :> 4)

Next == x' = x

Inv == Assert(IsABag(x), "bag")
====
