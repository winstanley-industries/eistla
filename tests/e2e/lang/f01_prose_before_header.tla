\documentclass{article}
% Leading LaTeX comment and prose before the TLA+ module header.
This document introduces a simple modulo-3 counter specification.
Everything before the four-dash module header must be ignored by the parser.

---- MODULE f01_prose_before_header ----
EXTENDS Naturals

VARIABLE c

Init == c = 0

Next == c' = (c + 1) % 3

Inv == c \in 0..2
====
