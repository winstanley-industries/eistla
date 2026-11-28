--------------------------- MODULE FastParityR11 ---------------------------
(* Parity suite exercising Round 11 semantics across both TLC v1.7.4 and    *)
(* the compiled native Rust engine (`--engine=both`).                       *)
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

VARIABLE x

1a == 1
0_foo == 2
Px == x'

With(f, k, v) == [d \in DOMAIN f \cup {k} |-> IF d = k THEN v ELSE f[d]]

Init == x = 0
Next ==
    /\ (x = 0 => (Px = 1))
    /\ (x = 1 => ((x' = 0 /\ x' = 2) \/ (x' = 0 /\ x' = 0)))

InvOk ==
    /\ x \in {0, 1}
    /\ 1a + 0_foo = 3
    /\ (1 - -1) = 2
    /\ ({} \X Nat) = {}
    /\ {k \in ({} \X Nat) : TRUE} = {}
    /\ {k : k \in ({} \X Nat)} = {}
    /\ UNION ({} \X Nat) = {}
    /\ (({} \X Nat) \cup {1}) = {1}
    /\ [({} \X Nat) -> {1}] = {<<>>}

InvFuncWithNonFunc ==
    (x = x) /\ (With(1, 2, Assert(FALSE, "VAL_SHOULD_NOT_RUN"))[2] = 0)

InvFuncWithIncompKey ==
    (x = x) /\ (With([k \in {1} |-> 0], Nat, Assert(FALSE, "VAL_SHOULD_NOT_RUN"))[1] = 0)

InvEmptyCrossFuncCtor ==
    (x = x) /\ (([k \in ({} \X Nat) |-> k]) = <<>>)

InvEmptyCrossUnionFuncCtor ==
    (x = x) /\ (([k \in (({} \X Nat) \cup {}) |-> k]) = <<>>)

InvEmptyFuncSetFuncCtor ==
    (x = x) /\ (([f \in [{} -> Nat] |-> 1]) = <<>>)

InvEmptyRecSetFuncCtor ==
    (x = x) /\ (([r \in [a : {}, b : Nat] |-> 1]) = <<>>)

InitFalse == x = 0 /\ x = 1
InitTwo == x \in {0, 1}
ConstrGt5 == x > 5
============================================================================
