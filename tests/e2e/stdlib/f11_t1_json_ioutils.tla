---- MODULE f11_t1_json_ioutils ----
EXTENDS Json, IOUtils, Naturals

VARIABLE x

Payload == [a |-> 1, b |-> <<2, 3>>]

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ ToJson([a |-> 1]) \in STRING
    /\ JsonSerialize("out.json", Payload)
    /\ JsonDeserialize("out.json") = Payload
    /\ IOSerialize([k |-> "v"], "state.bin", FALSE)
    /\ IODeserialize("state.bin", FALSE) = [k |-> "v"]
    /\ IOEnv.EISTLA_E2E_ENV = "stdlib_ok"
    /\ IOExec(<<"/bin/sh", "-c", "echo hi">>).exitValue = 0
====
