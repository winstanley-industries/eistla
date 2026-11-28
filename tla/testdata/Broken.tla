------------------------------- MODULE Broken -------------------------------
(* Deliberately does not parse; used by a negative self-test.                *)
VARIABLE n
Init == n = 
Spec == Init /\ [][UNCHANGED n]_n
=============================================================================
