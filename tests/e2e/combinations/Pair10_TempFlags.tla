---- MODULE Pair10_TempFlags ----
EXTENDS Naturals, FiniteSets

VARIABLE done, cycle

Procs == {1, 2}
vars == <<done, cycle>>

Init ==
    /\ done = {}
    /\ cycle = 0

Mark(p) ==
    /\ p \notin done
    /\ done' = done \cup {p}
    /\ cycle' = cycle

Reset ==
    /\ done = Procs
    /\ done' = {}
    /\ cycle' = (cycle + 1) % 2

Stall ==
    /\ done = {}
    /\ UNCHANGED vars

Next ==
    \/ (\E p \in Procs : Mark(p))
    \/ Reset
    \/ Stall

SpecPass ==
    /\ Init
    /\ [][Next]_vars
    /\ \A p \in Procs : WF_vars(Mark(p))
    /\ WF_vars(Reset)

SpecFail ==
    /\ Init
    /\ [][Next]_vars
    /\ \A p \in {1} : WF_vars(Mark(p))

Live ==
    /\ []<>(done = Procs)
    /\ (done = {}) ~> (1 \in done)

====
