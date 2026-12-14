---- MODULE f02_proof_bad_step ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

THEOREM Bad == TRUE
<1>a. NoSuchOp
  OBVIOUS
<1> QED
  OBVIOUS
====
