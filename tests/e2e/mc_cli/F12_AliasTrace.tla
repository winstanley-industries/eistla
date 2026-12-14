---- MODULE F12_AliasTrace ----
EXTENDS Integers, Sequences
VARIABLES x, y, req

Init ==
    /\ x = 0
    /\ y = 1
    /\ req = [id |-> 1, ok |-> TRUE]

Next ==
    \/ (x < 3 /\ x' = x + 1 /\ y' = y + 1 /\ req' = [id |-> x' + 1, ok |-> (x' < 2)])
    \/ (x = 3 /\ UNCHANGED <<x, y, req>>)

SafeSum == x + y <= 3
SafeX == x < 2
SafeReq == req.ok
SafePass == x <= 3

AliasDerived == [sum |-> x + y, diff |-> y - x]
AliasPrimed == [curr |-> x, nxt |-> x']
AliasRec == [id |-> req.id, tag |-> IF req.ok THEN "ok" ELSE "err"]
AliasOk == [val |-> x]
AliasBad == [bad |-> Head(<<>>)]
AliasArg(a) == [v |-> a]
====
