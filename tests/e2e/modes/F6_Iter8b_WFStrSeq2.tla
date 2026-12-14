---- MODULE F6_Iter8b_WFStrSeq2 ----
VARIABLE c, x
Init == c = FALSE /\ x = <<"a", "b">>
Next == c' = TRUE /\ x' = "ab"
Spec == Init /\ [][Next]_<<c, x>> /\ WF_x(Next)
Prop == <>(c = TRUE)
====
