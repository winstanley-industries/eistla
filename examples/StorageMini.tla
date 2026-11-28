---- MODULE StorageMini ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MaxEntries, Values

VARIABLES disk, flushed, crashed

RECURSIVE ChainFrom(_, _)
ChainFrom(log, idx) ==
    IF idx > Len(log) THEN <<>>
    ELSE <<log[idx]>> \o ChainFrom(log, idx + 1)

TypeOK ==
    /\ Len(disk) <= MaxEntries
    /\ flushed <= Len(disk)
    /\ crashed \in BOOLEAN

Init ==
    /\ disk = <<>>
    /\ flushed = 0
    /\ crashed = FALSE

AppendPending(v) ==
    /\ ~crashed
    /\ Len(disk) < MaxEntries
    /\ disk' = Append(disk, v)
    /\ UNCHANGED <<flushed, crashed>>

Sync ==
    /\ ~crashed
    /\ flushed < Len(disk)
    /\ flushed' = Len(disk)
    /\ UNCHANGED <<disk, crashed>>

Crash ==
    /\ ~crashed
    /\ crashed' = TRUE
    /\ disk' = SubSeq(disk, 1, flushed)
    /\ UNCHANGED flushed

Recover ==
    /\ crashed
    /\ crashed' = FALSE
    /\ UNCHANGED <<disk, flushed>>

Next ==
    \/ \E v \in Values : AppendPending(v)
    \/ Sync
    \/ Crash
    \/ Recover

Spec == Init /\ [][Next]_<<disk, flushed, crashed>>

FlushedPrefixValid ==
    /\ flushed <= Len(disk)
    /\ ChainFrom(disk, 1) = disk

====
