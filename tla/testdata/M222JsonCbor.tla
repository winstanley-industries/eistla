-------------------------- MODULE M222JsonCbor ----------------------------
EXTENDS Integers, Sequences, TLC, TLCExt, Json, CBOR

CONSTANT MV
VARIABLES step

Init == step = 0
Next == step < 2 /\ step' = step + 1

Inv ==
    /\ step \in 0..2
    /\ ToJson([a |-> step, b |-> {2, 1}]) = "{\"a\":" \o ToString(step) \o ",\"b\":[1,2]}"
    /\ ToJson(SUBSET {2, 1}) = "[[],[1],[2],[1,2]]"
    /\ ToJson({}) = "[]"
    /\ ToJson(<<>>) = "[]"
    /\ ToJsonArray(1..3) = "[1,2,3]"
    /\ ToJsonObject(1 :> "b" @@ 0 :> "c") = "{\"0\":\"c\",\"1\":\"b\"}"
    /\ JsonSerialize("m222_out/state.json", [s |-> step, arr |-> <<1, 2>>])
    /\ JsonDeserialize("m222_out/state.json") = [s |-> step, arr |-> <<1, 2>>]
    /\ ndJsonSerialize("m222_out/lines.ndjson", <<[x |-> step], [y |-> TRUE]>>)
    /\ ndJsonDeserialize("m222_out/lines.ndjson") = <<[x |-> step], [y |-> TRUE]>>
    /\ FromCBOR(ToCBOR({100, -1, 10})) = {-1, 10, 100}
    /\ ToCBOR({100, -1, 10}) = <<217, 1, 2, 131, 10, 24, 100, 32>>
    /\ FromCBOR(ToCBOR({{}, {1}, {1, 2}, {2}})) = {{}, {1}, {1, 2}, {2}}
    /\ LET dyn == TLCModelValue("C_dyn_1")
       IN FromCBOR(ToCBOR({MV, dyn, step})) = {MV, dyn, step}
    /\ FromCBOR(ToCBOR(-1 :> "m" @@ 10 :> "t" @@ 100 :> "h")) = (-1 :> "m" @@ 10 :> "t" @@ 100 :> "h")
    /\ CBORSerialize("m222_out/data.cbor", [k |-> step, v |-> {MV}])
    /\ CBORDeserialize("m222_out/data.cbor") = [k |-> step, v |-> {MV}]
    /\ ~AssertError("ToCBOR cannot encode a string that contains an unpaired UTF-16 surrogate.",
                    ToCBOR("ok"))
    /\ AssertError("ToCBOR cannot encode a string that contains an unpaired UTF-16 surrogate.",
                   ToCBOR(SubSeq(FromCBOR(<<100, 240, 159, 152, 128>>), 1, 1)))
    /\ AssertError("FromCBOR: the model value undeclared_mv is not defined in the model at byte 0. Declare it in the .cfg or create it with TLCExt!TLCModelValue(\"undeclared_mv\").",
                   FromCBOR(<<216, 39, 109, 117, 110, 100, 101, 99, 108, 97, 114, 101, 100, 95, 109, 118>>))

===============================================================================
