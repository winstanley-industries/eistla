---- MODULE f04_helper_exporter ----
LOCAL S == INSTANCE Sequences

LOCAL PrivateConst == 42

PublicLen(seq) == S!Len(seq)
====
