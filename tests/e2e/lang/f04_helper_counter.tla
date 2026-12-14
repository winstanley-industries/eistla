---- MODULE f04_helper_counter ----
EXTENDS Naturals

CONSTANT limit
VARIABLE val

LOCAL Secret == 7

Step == val' = (val + 1) % limit

InRange == val \in 0..(limit - 1)

SecretVal == Secret
====
