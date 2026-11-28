---- MODULE InstParityHO ----
CONSTANT G(_)
LocalApp(H(_), z) == H(z)
HOVal == G(41)
CallG(z) == G(z)
ApplyLocal(v) == LocalApp(G, v)
=============================================================================
