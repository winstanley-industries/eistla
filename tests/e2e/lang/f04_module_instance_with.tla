---- MODULE f04_module_instance_with ----
EXTENDS Naturals

VARIABLE x

C == INSTANCE f04_helper_counter WITH limit <- 3, val <- x

Init == x = 0

Next == C!Step

Inv == C!InRange /\ C!SecretVal = 7
====
