---- MODULE F6_Iter5cFindingsPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x

Init == x = 0
Next == x = 0 /\ x' = 1

f == [<<a, b>> \in ({"a", "c"} \X {"b"}) |-> a \o b]
g == [f EXCEPT !["ab"] = "xy"]
g2 == [f EXCEPT !["cb"] = "zw"]
g3 == [f EXCEPT !["ab"] = "xy", !["cb"] = "zw"]
g4 == [g EXCEPT !["zz"] = "pq"]

Inv ==
    /\ (DOMAIN g = {"ab", <<"c", "b">>})
    /\ (Cardinality(DOMAIN g) = 2)
    /\ ("ab" \in DOMAIN g)
    /\ (<<"a", "b">> \in DOMAIN g)
    /\ ("cb" \in DOMAIN g)
    /\ (<<"c", "b">> \in DOMAIN g)
    /\ (g["ab"] = "xy")
    /\ (g["cb"] = "cb")
    /\ (DOMAIN g2 = {"cb", <<"a", "b">>})
    /\ ("ab" \in DOMAIN g2)
    /\ (<<"a", "b">> \in DOMAIN g2)
    /\ ("cb" \in DOMAIN g2)
    /\ (<<"c", "b">> \in DOMAIN g2)
    /\ (g2["ab"] = "ab")
    /\ (g2["cb"] = "zw")
    /\ (DOMAIN g3 = {"ab", "cb"})
    /\ (g3["ab"] = "xy")
    /\ (g3["cb"] = "zw")
    /\ (g4["ab"] = "xy")
    /\ (g4["cb"] = "cb")
    /\ ({"ab", <<"c", "b">>} = {"ab", <<"c", "b">>})
    /\ (Cardinality({"ab", <<"a", "b">>}) = 1)
====
