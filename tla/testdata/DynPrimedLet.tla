--------------------------- MODULE DynPrimedLet -----------------------------
EXTENDS Naturals

VARIABLE x

(* Force dynamic evaluation of `LET v == x' IN ...` across candidate successors. *)
ApplyF(F(_), y) == F(y)

Init == x = 0
Next ==
    /\ x' \in {1, 2}
    /\ ApplyF(LAMBDA y : LET v == x' + y IN v > 2, 1)
=============================================================================
