---- MODULE f11_t2_json_empty_nested ----
EXTENDS Json, Integers

VARIABLE x

Payload == [ok |-> TRUE, empty |-> <<>>, nested |-> [k |-> -5]]

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ JsonSerialize("nested.json", Payload)
    /\ JsonDeserialize("nested.json") = Payload
====
