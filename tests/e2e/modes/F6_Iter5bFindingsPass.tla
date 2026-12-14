---- MODULE F6_Iter5bFindingsPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x

Init == x = 0
Next ==
    /\ x = 0
    /\ x' = IF ([a \in {"a"}, b \in {"b"} |-> a \o b]["ab"] = "ab") THEN 1 ELSE 0

Inv ==
    /\ ((SUBSET (1..25) \ SUBSET (1..25)) = {})
    /\ (SUBSET (SUBSET (1..25) \ SUBSET (1..25)) = {{}})
    /\ (Cardinality(SUBSET (1..25) \ SUBSET (1..25)) = 0)
    /\ ((SUBSET (1..26) \ SUBSET (1..26)) = {})
    /\ (SUBSET (SUBSET (1..26) \ SUBSET (1..26)) = {{}})
    /\ (Cardinality(SUBSET (1..26) \ SUBSET (1..26)) = 0)
    /\ (([1..25 -> {1, 2}] \ [1..25 -> {1, 2}]) = {})
    /\ (Cardinality([1..25 -> {1, 2}] \ [1..25 -> {1, 2}]) = 0)
    /\ (LET f == [<<a, b>> \in ({"a"} \X {"b"}) |-> a \o b] IN [f EXCEPT !["ab"] = "xy"]["ab"] = "xy")
    /\ (LET f == [<<a, b>> \in ({"a"} \X {"b"}) |-> a \o b] IN [f EXCEPT !["ab"] = @ \o "z"]["ab"] = "abz")
    /\ (LET f == [<<a, b>> \in ({"a"} \X {"b"}) |-> [<<c, d>> \in ({"c"} \X {"d"}) |-> 1]]
            g == [f EXCEPT !["ab"]["cd"] = 99]
        IN g["ab"]["cd"] = 99)
    /\ (LET f[<<a, b>> \in (STRING \X {"b"})] == a \o b IN [f EXCEPT ![<<"a", "b">>] = "xy"]["ab"] = "xy")
    /\ (LET f[a \in STRING, b \in {"b"}] == a \o b IN [f EXCEPT !["a", "b"] = "xy"]["ab"] = "xy")
    /\ ([<<a, b>> \in ({"a"} \X {"b"}) |-> 1] = [s \in {"ab"} |-> 1])
    /\ ([x0 \in {<<>>} |-> 1] = [s \in {""} |-> 1])
====
