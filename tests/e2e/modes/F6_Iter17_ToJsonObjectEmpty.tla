---- MODULE F6_Iter17_ToJsonObjectEmpty ----
EXTENDS Naturals, Json
ASSUME ToJsonObject({}) = "{}"
VARIABLE x

Init == x = 0
Next == UNCHANGED x
====
