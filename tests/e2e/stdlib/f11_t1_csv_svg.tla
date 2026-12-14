---- MODULE f11_t1_csv_svg ----
EXTENDS CSV, SVG, Naturals

VARIABLE x

Elem ==
    SVGDoc(
        Group(
            <<Line(0, 0, 10, 10, <<>>),
              Rect(1, 1, 5, 5, <<>>),
              Circle(5, 5, 2, <<>>),
              Text(2, 2, "hi", <<>>)>>,
            <<>>
        ),
        0,
        0,
        100,
        100,
        <<>>
    )

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ CSVWrite("%1$s,%2$s", <<"step", 1>>, "metrics.csv")
    /\ SVGElemToString(Elem) \in STRING
====
