---- MODULE W06_CacheCoherenceSim ----
EXTENDS Naturals, FiniteSets, Randomization

CONSTANTS Cores

VARIABLES lineState, owner

vars == <<lineState, owner>>

Init ==
    /\ lineState = [c \in Cores |-> "I"]
    /\ owner = "none"

ReadMiss(c) ==
    /\ lineState[c] = "I"
    /\ IF owner = "none" THEN
           /\ lineState' = [lineState EXCEPT ![c] = "S"]
           /\ UNCHANGED owner
       ELSE
           /\ lineState' = [x \in Cores |-> IF x = owner \/ x = c THEN "S" ELSE lineState[x]]
           /\ owner' = "none"

WriteUpgrade(c) ==
    /\ lineState[c] \in {"I", "S"}
    /\ lineState' = [x \in Cores |-> IF x = c THEN "M" ELSE "I"]
    /\ owner' = c

RandomEvict ==
    \E subset \in {RandomSubset(1, Cores)} :
        /\ subset \subseteq Cores
        /\ lineState' = [x \in Cores |-> IF x \in subset THEN "I" ELSE lineState[x]]
        /\ owner' = IF owner \in subset THEN "none" ELSE owner

Next ==
    \/ \E c \in Cores : ReadMiss(c)
    \/ \E c \in Cores : WriteUpgrade(c)
    \/ RandomEvict

CoherenceInv ==
    /\ Cardinality({c \in Cores : lineState[c] = "M"}) <= 1
    /\ (owner # "none") =>
           (/\ lineState[owner] = "M"
            /\ \A c \in Cores : (c # owner) => lineState[c] = "I")

====
