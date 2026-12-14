---- MODULE f04_local_instance_hidden ----
EXTENDS f04_helper_exporter

VARIABLE q

Init == q = <<1, 2>> /\ S!Len(q) = 2

Next == q' = q
====
