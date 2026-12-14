---- MODULE f04_local_instance_ok ----
EXTENDS f04_helper_exporter

VARIABLE q

Init == q = <<10>>

Next == q' = IF PublicLen(q) = 1 THEN <<10, 20>> ELSE <<10>>

Inv == PublicLen(q) \in {1, 2}
====
