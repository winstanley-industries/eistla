---- MODULE M221MathGraphsQuorum ----
EXTENDS Integers, Sequences, FiniteSets, Relation, DyadicRationals, VectorClocks, HTML, Quorum
Gr == INSTANCE Graphs
UGr == INSTANCE UndirectedGraphs

VARIABLE step

Init == step = 0
Next == step < 2 /\ step' = step + 1

E1 == [nd |-> 1, clk |-> [k \in {1} |-> 2]]
E2 == [nd |-> 2, clk |-> [k \in {1} |-> 1]]

Inv ==
    /\ LET lt == [p \in {1, 2, 3} \X {1, 2, 3} |-> p[1] < p[2]]
           le == [p \in {1, 2} \X {1, 2} |-> p[1] <= p[2]]
           tc == TransitiveClosure([p \in {1, 2, 3} \X {1, 2, 3} |-> p \in {<<1, 2>>, <<2, 3>>}], {1, 2, 3})
       IN /\ IsStrictlyPartiallyOrdered(lt, {1, 2, 3})
          /\ IsTotallyOrdered(le, {1, 2})
          /\ tc[<<1, 3>>]
    /\ Add(Half(One), Half(One)) = One
    /\ IsDyadicRational(Half(One))
    /\ IsCausalOrder(<<E2, E1>>, LAMBDA e : e.clk)
    /\ ~IsCausalOrder(<<E1, E2>>, LAMBDA e : e.clk)
    /\ Gr!IsDirectedGraph(Gr!EmptyGraph)
    /\ Gr!Transpose([node |-> {1, 2}, edge |-> {<<1, 2>>}]).edge = {<<2, 1>>}
    /\ Gr!Successors([node |-> {1, 2}, edge |-> {<<1, 2>>}], 1) = {2}
    /\ Gr!Roots([node |-> {1, 2}, edge |-> {<<1, 2>>}]) = {1}
    /\ Gr!Leaves([node |-> {1, 2}, edge |-> {<<1, 2>>}]) = {2}
    /\ Gr!AllSuccessors([node |-> {1, 2, 3}, edge |-> {<<1, 2>>, <<2, 3>>}], {1}) = {2}
    /\ Gr!AllPredecessors([node |-> {1, 2, 3}, edge |-> {<<1, 2>>, <<2, 3>>}], {3}) = {2}
    /\ [node |-> {1, 2}, edge |-> {<<1, 2>>}] \in Gr!Graphs({1, 2})
    /\ ~([node |-> {1}, edge |-> {}] \in Gr!Graphs({1, 2}))
    /\ ~Gr!IsDirectedGraph([node |-> {1}, edge |-> {}, extra |-> 1])
    /\ Gr!IsBipartiteWithPartitions([node |-> {1}, edge |-> {}], {1, 2}, {3})
    /\ [node |-> {1, 2}, edge |-> {{1, 2}}] \in UGr!UndirectedGraphs({1, 2})
    /\ ~([node |-> {1}, edge |-> {}] \in UGr!UndirectedGraphs({1, 2}))
    /\ UGr!IsLoopFreeUndirectedGraph([node |-> {1, 2}, edge |-> {{1, 2}}])
    /\ [node |-> {1}, edge |-> {}] \in UGr!UndirectedSubgraph([node |-> {1, 2}, edge |-> {{1, 2}}])
    /\ ~IsCausalOrder(<<E2, E2>>, LAMBDA e : e.clk)
    /\ PrettyPrint([num |-> 0, den |-> 2]) = "0/2"
    /\ PrettyPrint(Zero) = "0"
    /\ PrettyPrint(One) = "1"
    /\ HTMLFill("test %num%", << <<"%num%", "12">> >>) = "test 12"
    /\ HTMLAttribute("color", "red") = "color: red;"
    /\ HTMLClass(".c", <<HTMLAttribute("color", "red")>>) = ".c {\ncolor: red;\n}"
    /\ HTMLNewLine = "<br>"
    /\ HTMLSize("10", "20") = "width: 10; height: 20;"
    /\ HTMLBody("hi") = "<body>\nhi\n</body>"
    /\ HTMLScriptFile("app.js") = "<script src=\"app.js\"></script>"
    /\ HTMLLink("s.css", "stylesheet") = "<link href=\"s.css\" rel=\"stylesheet\"/>"
    /\ HTMLJSLineElems("a", "b") = "document.getElementById(\"a\"), document.getElementById(\"b\")"
    /\ HTMLJSLine("a", "b", "red", "2") = "new LeaderLine(document.getElementById(\"a\"), document.getElementById(\"b\"), {color: 'red', size: 2})"
    /\ HTMLJSLineDash("a", "b", "blue", "3") = "new LeaderLine(document.getElementById(\"a\"), document.getElementById(\"b\"),  {color: 'blue', size: 3, dash: true})"
    /\ HTMLJSNavigationKey("N", "next.html") = "if(key == 'N'){\nwindow.location.replace(\"next.html\");\n}"
    /\ HTMLJSKeyListener(<<HTMLJSNavigationKey("N", "next.html")>>) = "window.onkeyup = function(event) {\nlet key = event.key.toUpperCase();\nif(key == 'N'){\nwindow.location.replace(\"next.html\");\n}\n}"
    /\ HTMLText("t", "hi") = "<span id=\"t\">\nhi\n</span>"
    /\ HTMLSVG("s", "0 0 10 10", "fill:none", "<rect/>") = "<svg id=\"s\" viewBox=\"0 0 10 10\" style=\"fill:none\">\n<rect/>\n</svg>"
    /\ HTMLFrame("f", <<HTMLText("t", "hi")>>) = "<div id=\"f\">\n<span id=\"t\">\nhi\n</span>\n</div>"
    /\ HTMLGridContainer("g", <<"c1">>, <<HTMLNewLine>>) = "<div id=\"g\" class=\"default_grid c1\">\n<br>\n</div>"
    /\ HTMLBox("b", <<"c1">>, "color:red;", <<HTMLNewLine>>) = "<div id=\"b\" class=\"default_box c1\" style=\"color:red;\">\n<br>\n</div>"
    /\ HTMLCircle("ci", <<"c1">>, "color:red;", <<HTMLNewLine>>) = "<div id=\"ci\" class=\"default_box default_circle c1\" style=\"color:red;\">\n<br>\n</div>"
    /\ HTMLScript(<<"let x = 1;">>) = "<script>\nlet x = 1;\n</script>"
    /\ HTMLFlexCenterAttributes = "display: flex;\nalign-items: center;\njustify-content: center;"
    /\ Len(HTMLDefaultStyle) > 0
    /\ Len(HTMLStyleSheet(<<".x {\ncolor: red;\n}">>)) > 0
    /\ Len(HTMLHeader("T", <<HTMLLink("a.css", "stylesheet")>>, <<>>)) > 0
    /\ Len(HTMLDocument(HTMLHeader("T", <<>>, <<>>), HTMLBody("hi"), <<HTMLScriptFile("a.js")>>)) > 0
    /\ QuorumSystem({1, 2}) = {{{1, 2}}, {{1}, {1, 2}}, {{2}, {1, 2}}}
    /\ ~({} \in QuorumSystem({1, 2}))
    /\ {{1, 2}, {1, 3}, {2, 3}, {1, 2, 3}} \in QuorumSystem({1, 2, 3})
    /\ step \in 0..2
====
