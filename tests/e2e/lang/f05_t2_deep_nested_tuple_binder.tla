---- MODULE f05_t2_deep_nested_tuple_binder ----
EXTENDS Naturals

S == {<<1, <<2, <<3, 4>>>>>>}

VARIABLE x

Init == x = CHOOSE <<a, <<b, <<c, d>>>>>> \in S : a + b + c + d = 10

Next == x' = x

Inv ==
    /\ (\E <<a, <<b, <<c, d>>>>>> \in S : a + b + c + d = 10)
    /\ ([<<a, <<b, <<c, d>>>>>> \in S |-> a * 1000 + b * 100 + c * 10 + d][<<1, <<2, <<3, 4>>>>>>] = 1234)
    /\ (x = <<1, <<2, <<3, 4>>>>>>)
====
