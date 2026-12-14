---- MODULE F6_Iter5FindingsPass ----
EXTENDS Integers, Sequences
VARIABLE x

Init == x = 0
Next == x = 0 /\ x' = 1

Inv ==
    /\ (({} \X Nat) \subseteq 1)
    /\ ([b : {}, a : Nat] \subseteq 1)
    /\ (({1} \X {} \X Nat) \subseteq 1)
    /\ ([{1} -> ({} \X Nat)] \subseteq 1)
    /\ ({y \in (1..2000000) : y < 0} \subseteq 1)
    /\ ({y \in SUBSET (1..20) : FALSE} \in SUBSET 1)
    /\ ((SUBSET (1..25) \ SUBSET (1..25)) \subseteq 1)
    /\ (({} \cap 1) = {})
    /\ ((1 \cap {}) = {})
    /\ (({} \ 1) = {})
    /\ ((1 \cap {y \in (1..2000000) : FALSE}) = {})
    /\ (({y \in (1..2000000) : FALSE} \ 1) = {})
    /\ ("" \in Seq({}))
    /\ ("ab" \in Seq({"a", "b"}))
    /\ (Head("ab") = "a")
    /\ (Tail("ab") = "b")
    /\ (Append("ab", "c") = "abc")
    /\ (SelectSeq("aba", LAMBDA c : c = "a") = <<"a", "a">>)
    /\ ("a" \in {<<"a">>})
    /\ ("ab" \in {<<a, b>> \in ({"a"} \X {"b"}) : a = "a"})
    /\ (<<"a">> = "a")
    /\ ({<<"a">>} = {"a"})
    /\ (LET f[<<a, b>> \in ({"a"} \X {"b"})] == a \o b IN f["ab"] = "ab")
====
