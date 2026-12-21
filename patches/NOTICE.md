# Patches: session reshape and batch slots for Strata

`0001-cross-topology-session-reshape.patch` and `0002-batch-slot-session.patch` modify files from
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

What `0002` does, in one paragraph: the batch scheduler in `generate.cpp` only ever kept one
conversation session, so session SAVE/RESTORE declined under `--batch`. This patch stores the
KV checkpoint state per batch slot (`BSlot`), so a session line may name its slot —
`SAVE <slot> <path>` / `RESTORE <slot> <path>` (the two-argument form is unchanged). On the
server side `server.py` gains per-slot session file calls (`session_file(..., slot=)`), lets
`/slots/<n>?action=save|restore` target any batch slot while it is idle (a busy slot answers
409), and accepts an optional `id_slot` in a chat request so a slot prepared by the proxy is the
one that gets generated in; `session_save_retry.py` passes the slot through. Log lines to look
for: `strata serve: slot N session saved/restored ...`. Saves are refused while a request is
decoding in that slot, and a restore that fails validation prints `FATAL` and ends the pass
rather than leaving a half-filled slot.
