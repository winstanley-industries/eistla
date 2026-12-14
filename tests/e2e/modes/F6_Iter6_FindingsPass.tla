---- MODULE F6_Iter6_FindingsPass ----
EXTENDS Integers, Sequences, FiniteSets, Bags, TLC
VARIABLE x

Init == x = 0
Next == x = 0 /\ x' = 1

f == [s \in {"ab"} |-> 1]
g == [<<a, b>> \in ({"a"} \X {"b"}) |-> 2]
h == [k \in {<<"a", "b">>} \cup DOMAIN f |-> IF k = <<"a", "b">> THEN 2 ELSE f[k]]

Inv ==
    /\ Cardinality({<<"a", "b">>} \cup {"ab"}) = 1
    /\ ("a" \in {"a", 1})
    /\ ({"a"} \subseteq {"a", 1})
    /\ (({"a"} \cap {"a", 1}) = {"a"})
    /\ (CHOOSE <<a, b>> \in {"ab"} : a = "a") = "ab"
    /\ ([<<a, b>> \in {"ab"} |-> a \o b]["ab"] = "ab")
    /\ ("ab" \in {<<a, b>> \in ({"a"} \X {"b"}) : a = "a"})
    /\ (CopiesIn("ab", SetToBag({"ab"}) (+) SetToBag({<<"a", "b">>})) = 2)
    /\ BagIn(<<"a", "b">>, SetToBag({"ab"}))
    /\ (SetToBag({<<"a", "b">>}) \sqsubseteq SetToBag({"ab"}))
    /\ ((f @@ g) = f)
    /\ (Cardinality(DOMAIN (f @@ g)) = 1)
    /\ (h["ab"] = 2 /\ Cardinality(DOMAIN h) = 1)
    /\ (LET fl == [a \in {"a"}, b \in {"b"} |-> a \o b] gl == [fl EXCEPT !["ab"] = "xy"] IN gl["ab"] = "xy")
====
