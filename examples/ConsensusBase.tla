---- MODULE ConsensusBase ----
EXTENDS ConsensusTypes

RECURSIVE CountInSet(_, _)
CountInSet(S, f) ==
    IF S = {} THEN 0
    ELSE LET x == CHOOSE y \in S : TRUE
         IN f[x] + CountInSet(S \ {x}, f)

CanWinQuorum(term, votes, candidate) ==
    \E Q \in SUBSET Nodes :
        /\ IsQuorum(Q)
        /\ \A n \in Q : term[n] = term[candidate] /\ votes[n] = candidate

====
