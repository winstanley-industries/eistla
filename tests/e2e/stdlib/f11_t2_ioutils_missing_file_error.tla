---- MODULE f11_t2_ioutils_missing_file_error ----
EXTENDS IOUtils

VARIABLE x

Init == x = IODeserialize("does_not_exist_m2.bin", FALSE)

Next == UNCHANGED x

Inv == TRUE
====
