------------------------------- MODULE Limits -------------------------------
(* Throwaway module used only to self-test //tla:defs.bzl. It lives in *)
(* a different Bazel package from the root module that EXTENDS it, to prove  *)
(* that tlc_test stages modules from several packages into one flat dir.     *)
EXTENDS Naturals

Limit == 4

InRange(x) == x \in 0..Limit
=============================================================================
