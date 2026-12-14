(* Leading block comment before a long module header delimiter *)
-------------------- MODULE f01_long_delimiters ----
VARIABLE b

Init == b = FALSE

Next == b' = ~b

Inv == b \in {FALSE, TRUE}
================================
