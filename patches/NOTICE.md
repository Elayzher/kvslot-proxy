# Patches: cross-topology session reshape for Strata

`0001-cross-topology-session-reshape.patch` modifies files from
[Strata](https://github.com/Niko1221/Strata), which is distributed under the MIT License
(see `../LICENSE-Strata`, Copyright (c) 2026 Niko1221 and the Strata contributors).

These modifications are therefore distributed under the same MIT License. They are provided
as a patch (not as copies of Strata's files) and only touch Strata's own conversation-cache
code; no ggml code is modified.

What it does, in one paragraph: a saved session file stores per-layer KV state. When it is
restored on a different card layout (single GPU vs. two-GPU layer split), the engine merges the
per-stage pieces on the host, re-slices them for the layout that is actually running, and then
runs the normal per-carve validation. The log line to look for is
`strata serve: session file re-carved for this runtime: <from> -> <to>`.

Base: Strata 0.2.31 (engine 0.1.74), Linux, CUDA build. Only that combination was built and
tested. Other builds / newer Strata versions may need a rebase.
