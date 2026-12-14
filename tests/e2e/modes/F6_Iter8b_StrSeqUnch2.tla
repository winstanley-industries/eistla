---- MODULE F6_Iter8b_StrSeqUnch2 ----
VARIABLE x
Init == x = <<"a", "b">>
Next == x' = "ab" /\ UNCHANGED x
====
