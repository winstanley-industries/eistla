-------------------------- MODULE M222StdlibOps ---------------------------
EXTENDS Integers, Sequences, TLC, TLCExt, SVG, IOUtils, CSV, GraphViz, Statistics, ShiViz

VARIABLES n

MyTrace == << [n |-> 0, Host |-> "h0", Clock |-> 1] >>

Init == n = 0
Next == n < 2 /\ n' = n + 1

Inv ==
    /\ n \in 0..2
    /\ atoi("-42") = -42
    /\ zeroPadN(7, 3) = "007"
    /\ DOMAIN IOEnv \subseteq STRING
    /\ IOSerialize([n |-> n, tag |-> "m222"], "m222_out/io.bin", TRUE)
    /\ IODeserialize("m222_out/io.bin", TRUE) = [n |-> n, tag |-> "m222"]
    /\ Serialize("hello", "m222_out/plain.txt", [format |-> "TXT"]).exitValue = 0
    /\ CSVWrite("%1$s#%2$s", <<n, "row">>, "m222_out/data.csv")
    /\ CSVRecords("m222_out/data.csv") >= 1
    /\ SVGElemToString(Circle(1, 2, 3, <<>>)) = "<circle cx='1' cy='2' r='3'></circle>"
    /\ PointOnLine([x |-> 0, y |-> 0], [x |-> 10, y |-> 10], 5) = [x |-> 2, y |-> 2]
    /\ NodeOfRingNetwork(10, 10, 6, 0, 3) = [x |-> 16, y |-> 10]
    /\ DOMAIN NodesOfDirectedMultiGraph({1, 2}, {<<1, 2>>}, <<>>) = {1, 2}
    /\ DotDiGraph([node |-> {1}, edge |-> {}], LAMBDA v : ToString(v), LAMBDA e : "") # ""
    /\ ChiSquare(<<10, 10>>, <<10, 10>>, "0.05")
    /\ DOMAIN ([x \in {_TEPosition} |-> x]) = {_TEPosition}

===============================================================================
