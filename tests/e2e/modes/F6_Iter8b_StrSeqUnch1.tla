---- MODULE F6_Iter8b_StrSeqUnch1 ----
VARIABLE x
Init == x = "ab"
Next == x' = <<"a", "b">> /\ UNCHANGED x
====
