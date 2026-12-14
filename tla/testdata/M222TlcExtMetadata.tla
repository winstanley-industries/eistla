------------------------ MODULE M222TlcExtMetadata ------------------------
EXTENDS Integers, Sequences, TLC, TLCExt

CONSTANT MV
VARIABLES x

Init ==
    /\ x = 1
    /\ AssertEq(1, 1)
    /\ ~AssertEq(1, 2)
    /\ AssertError("The first argument of Assert evaluated to FALSE; the second argument was:\nm222_boom", Assert(FALSE, "m222_boom"))
    /\ ~AssertError("wrong", Assert(FALSE, "m222_boom"))
    /\ ~AssertError("m222_boom", 1 + 1)
    /\ TLCNoOp(42) = 42
    /\ TLCCache(10 + 20, {}) = 30
    /\ TLCGetOrDefault("m222_unset", 99) = 99
    /\ Len("😀") = 2
    /\ Len(SubSeq("😀", 1, 1)) = 1
    /\ (SubSeq("😀", 1, 1) \o SubSeq("😀", 2, 2)) = "😀"

Inc ==
    /\ x < 3
    /\ x' = x + 1
    /\ PickSuccessor(TRUE)

Stay ==
    /\ x = 99
    /\ UNCHANGED x

Next == Inc \/ Stay

ActionCons ==
    /\ TLCGet("action").name \in {"Initial predicate", "Inc"}
    /\ TLCGet("action")'.name = "Inc"

Inv ==
    /\ x \in 1..3
    /\ Len(Trace) = x
    /\ Trace[x].x = x
    /\ TLCGet("config").mode \in {"bfs", "generate", "simulate"}
    /\ "worker" \in DOMAIN TLCGet("config")
    /\ "depth" \in DOMAIN TLCGet("config")
    /\ "deadlock" \in DOMAIN TLCGet("config")
    /\ "traces" \in DOMAIN TLCGet("config")
    /\ "install" \in DOMAIN TLCGet("config")
    /\ TLCGet("-Dtlc2.tool.impl.Tool.cdot") \in {"true", "false"}
    /\ "diameter" \in DOMAIN TLCGet("stats")
    /\ "traces" \in DOMAIN TLCGet("stats")
    /\ "behavior" \in DOMAIN TLCGet("stats")
    /\ "actions" \in DOMAIN TLCGet("stats").behavior
    /\ "timestamp" \in DOMAIN TLCGet("revision")
    /\ TLCGet("revision").timestamp > 0
    /\ LET dyn == TLCModelValue("dyn_mv_m222")
       IN dyn # MV

===============================================================================
