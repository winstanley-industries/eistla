--------------------------- MODULE FastParityR13 ---------------------------
(* Parity suite exercising Round 13 semantics across both TLC v1.7.4 and    *)
(* the compiled native Rust engine (`--engine=both`).                       *)
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

VARIABLE x

With(f, k, v) == [y \in {k} \cup DOMAIN f |-> IF y = k THEN v ELSE f[y]]
Without(f, d) == [k \in DOMAIN f \ {d} |-> f[k]]

DummyInv == "a" = "a"

CyclicAct(v) ==
    LET RECURSIVE loop
        loop == IF FALSE THEN loop ELSE (x' = v)
    IN loop

Init == x = 0
NextCyclic == (x = 0 /\ CyclicAct(1)) \/ (x = 1 /\ CyclicAct(0))
NextToggle == x' = 1 - x

InvCyclicOk == DummyInv /\ x \in {0, 1}
InvFuncWithPrint ==
    (x = x) /\
    LET p == PrintT("KEY2_EVAL")
        q == PrintT("WITHOUT_EVAL")
        r == PrintT("INLINE_WITH_EVAL")
        s == PrintT("INLINE_WITHOUT_EVAL")
        f0 == [k \in {1} |-> 10]
        w == With(f0, 2, p \/ TRUE)
        wo == Without(w, IF (q \/ TRUE) THEN 1 ELSE 0)
        iw == [y \in {2} \cup DOMAIN f0 |-> IF y = 2 THEN (r \/ TRUE) ELSE f0[y]]
        iwo == [y \in DOMAIN iw \ {IF (s \/ TRUE) THEN 1 ELSE 0} |-> iw[y]]
    IN (w[2] = TRUE) /\ (wo[2] = TRUE) /\ (DOMAIN wo = {2})
       /\ (iw[2] = TRUE) /\ (iwo[2] = TRUE) /\ (DOMAIN iwo = {2})

InvRecSetPass == (x = x) /\ DummyInv /\ ([b : {}, a : Nat] = {})
InvRecSetErr == (x = x) /\ ([f1 : Nat, f2 : {}] = {})

ConstFalse == FALSE
Inc == x' = 1 - x
PropBoxDiamAngle == []<><<Inc>>_x
PropDiamBox == <>[][Inc]_x
ParamBox(i) == [][x' = i]_x
PropParamDiamBox == <>ParamBox(0)
PropDiamAngleBad == <><<Inc>>_x
PropBoxDiamBoxBad == [](<>[][Inc]_x)
============================================================================
