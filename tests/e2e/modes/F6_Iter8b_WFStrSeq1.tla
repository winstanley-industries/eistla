---- MODULE F6_Iter8b_WFStrSeq1 ----
VARIABLE c, x
Init == c = FALSE /\ x = "ab"
Next == c' = TRUE /\ x' = <<"a", "b">>
Spec == Init /\ [][Next]_<<c, x>> /\ WF_x(Next)
Prop == <>(c = TRUE)
====
