------------------------------ MODULE Counter ------------------------------
(* Throwaway spec that exists only to self-test //tla:defs.bzl.        *)
(* A counter that climbs from 0 to Max and then wraps around to 0. Most of   *)
(* the invariants and properties below are wrong on purpose: each provokes   *)
(* one particular kind of TLC error.                                         *)
EXTENDS Naturals, TLC

CONSTANT Max

ASSUME MaxIsPositive == Max \in Nat /\ Max > 0

VARIABLE n

Init == n = 0

Incr == n < Max /\ n' = n + 1

Wrap == n = Max /\ n' = 0

Next == Incr \/ Wrap

\* No fairness: the counter may stutter forever.
Spec == Init /\ [][Next]_n

\* Weak fairness: the counter keeps moving.
FairSpec == Spec /\ WF_n(Next)

\* Climbs to Max and stays there: a deadlock, if TLC is asked to look for one.
StopSpec == Init /\ [][Incr]_n

\* Trips a TLC assertion in the next-state relation when n reaches 3.
CheckedIncr == n < Max /\ Assert(n < 3, "counter reached 3") /\ n' = n + 1

AssertSpec == Init /\ [][CheckedIncr]_n

----------------------------------------------------------------------------
\* Invariants.

\* Holds.
TypeOK == n \in 0..Max

\* Holds.
NonNegative == n >= 0

\* Violated once Max >= 3.
BelowThree == n < 3

\* Violated by the initial state.
StartsAtOne == n >= 1

\* Fails to evaluate, rather than evaluating to FALSE, when n reaches 3.
AssertBelowThree == Assert(n < 3, "counter reached 3")

----------------------------------------------------------------------------
\* Temporal properties.

\* Action property. Holds.
StepsByOneOrWraps == [][n' = n + 1 \/ n' = 0]_n

\* Action property. Violated by Wrap. TLC reports it by name.
NeverDecreases == [][n' >= n]_n

\* Violated by Wrap as well, but the action formula is now a conjunct of a
\* larger property, as in a refinement check, and TLC reports its location
\* instead of a name.
MonotoneSpec == Init /\ [][n' >= n]_n

\* Violated once Max >= 3. Although it is listed under PROPERTY, TLC checks
\* and reports a property of the form []P as an invariant.
AlwaysBelowThree == [](n < 3)

\* Liveness. Holds under FairSpec, violated under Spec by stuttering.
EventuallyMax == <>(n = Max)

\* Liveness. Holds under FairSpec.
AlwaysEventuallyZero == []<>(n = 0)
=============================================================================
