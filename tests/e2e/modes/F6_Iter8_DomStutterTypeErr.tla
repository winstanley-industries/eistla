---- MODULE F6_Iter8_DomStutterTypeErr ----
VARIABLE v
Init == v = [k \in {1} |-> "hello"]
Next == v' = v /\ (\A b \in DOMAIN v' : ((v'[b] = 1 /\ v'[b] = 2) => TRUE))
====
