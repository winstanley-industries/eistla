---- MODULE f05_t1_nested_tuple_binders ----
EXTENDS Naturals

S == {<<1, <<2, 3>>>>}

VARIABLE x

Init == x = CHOOSE <<a, <<b, c>>>> \in S : a + b + c = 6

Next == x' = x

Inv ==
    /\ (\E <<a, <<b, c>>>> \in S : a + b + c = 6)
    /\ (\A <<a, <<b, c>>>> \in S : a < b /\ b < c)
    /\ ([<<a, <<b, c>>>> \in S |-> a + b + c][<<1, <<2, 3>>>>] = 6)
    /\ ({a + b + c : <<a, <<b, c>>>> \in S} = {6})
    /\ (x = <<1, <<2, 3>>>>)
====
