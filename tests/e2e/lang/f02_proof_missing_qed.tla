---- MODULE f02_proof_missing_qed ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

THEOREM Bad == TRUE
PROOF
<1>1. TRUE
  OBVIOUS
====
