# kvslot-proxy

An OpenAI-compatible proxy for a local `llama-server` / [Strata](https://github.com/Niko1221/Strata)
engine that keeps the KV cache of past conversations as reusable **slots** and restores the right
one automatically: **hot** in GPU memory, **warm** in RAM (`/dev/shm`), **cold** on SSD.

## Background and design rationale

This runs on a home server: Ubuntu, two V100 16GB GPUs, an old X99 board, 125 GB of cheap DDR3
RAM, one local model at a time under Strata 0.2.31. It serves an agent harness (long system
prompt and tool definitions, conversations that grow to hundreds of thousands of tokens,
occasional sub-agents and small side requests such as titles) plus a few smaller clients.

On hardware like this you cannot have everything a datacenter serving stack has. Three things
matter at once:

- **a large context window** — agent sessions are long, and cutting them short costs quality;
- **output speed** — a token stream has to stay usable for a person or an agent loop;
- **the feel of concurrent conversations** — a main conversation, a sub-agent and a title
  request arrive interleaved and should not wait for each other's prefill.

A batching engine (vLLM and similar) gets concurrency by keeping several sequences in VRAM at
once. That multiplies KV memory — the first resource to run out on this class of hardware — and
shrinks the context window that still fits. This setup takes the other trade: the engine serves
**one sequence at a time** at full speed with the whole context window in VRAM, and concurrency
is handled at the session level instead. A conversation that is not generating is not using the
GPU: its KV cache is parked as a slot in RAM (or on SSD) and comes back in 0.4–0.8 s for the
slot sizes measured below when its next turn arrives. Agent traffic is naturally bursty — a model call, then tool
execution or a user reply, then the next call — so swapping slots (~0.5–0.8 s) instead of
re-prefilling (seconds to minutes) makes interleaved conversations feel close to a batching
server, while the VRAM stays dedicated to one long context. The RAM tier is where an X99 box is
especially good: DDR3 is very cheap, so a 125 GB machine can keep many long-context slots
parked in `/dev/shm` — capacity that would be prohibitive as VRAM.

The engine itself can save a session to a file and restore it later, but it leaves the policy to
the caller: nothing decides when to save, which saved session a new prompt should resume from, or
where session files should live. Without that layer, every switch between conversations or
agents — and every restart — drops the live KV cache and the next request prefills its whole
prompt again (a 10K-token prompt takes about 6 seconds to prefill from scratch versus about 0.7
seconds to restore a saved session; for a 650K-token conversation the gap is minutes). The proxy
sits between the clients and the engine (clients only see an OpenAI endpoint) and adds that
policy layer:

- derives a key for every request: model fingerprint + an explicit session id if the client sends
  one, otherwise the request's stable prefix (everything up to and including the first user
  message);
- saves the live session when it sits idle, when another session takes the slot, or on request;
- picks the saved slot to restore for an incoming request (exact key first, otherwise prefix
  similarity);
- places session files in three tiers, each with its own budget and cleanup rules.

### Tiers

| Tier | Where | What it holds | Survives |
|---|---|---|---|
| **HOT** | GPU memory | the engine's live session (one slot; requests are handled serially) | nothing — replaced on a session switch, gone on restart |
| **WARM** | RAM (`/dev/shm`, tmpfs) | saved session files | engine and proxy restarts; lost on reboot |
| **COLD** | SSD | saved session files | reboot; bounded by size, slot count and TTL |

Warm is where slots normally live. Nothing is written to the SSD while the service is running:
warm slots are moved to cold once, by `POST /v1/slots/archive`, before the service stops or the
machine shuts down (or earlier if the RAM budget is exceeded).

## Card layouts: single GPU vs two-GPU layer split

The server has two GPUs, and presets use them in two different ways:

- **two-card layout**: the model is split across both GPUs (`--layer-split`), used for the larger
  models and long contexts;
- **single-card layout**: the model fits on one GPU, used for smaller models or when one GPU is
  needed for something else.

The engine writes the GPU layout into every saved session file and refuses to restore a file
whose layout does not match the running process. Because the same machine switches between
presets (and the same model can be run either way), a slot saved under one layout was unusable
under the other. `patches/0001-cross-topology-session-reshape.patch` changes the engine so that
on restore it merges the per-stage pieces on the host and re-slices them for the layout that is
actually running; a session saved on one GPU can then be restored on two GPUs and vice versa.
The proxy itself does not care about the layout — the patch is only needed for that cross-layout
restore (the "two-card → single-card" rows in the numbers below).

## What it does on its own

| Situation | What happens |
|---|---|
| A request arrives | Exact match on model fingerprint + key (session id or stable prefix); otherwise the best warm/cold slot with ≥65% longest-common-prefix similarity is restored. |
| The hot session is idle for 120 s | It is saved into WARM automatically. |
| The service stops / the machine shuts down | `POST /v1/slots/archive` saves the hot slot, then moves every warm slot to COLD. |
| The warm RAM budget is exceeded | Least-recently-used warm slots move to COLD. |
| Another session takes the hot slot | The previous session is saved into WARM first (switch), then the best matching slot is restored. |
| You switch model / preset | Slots are kept per model fingerprint, so another model's cache is never restored. |

## Matching, restore, and what "reuse" actually means

Matching is a char-level longest-common-prefix test against a text snapshot of the saved prompt:

- exact key match wins outright (similarity 1.0);
- otherwise warm/cold slots of the same model fingerprint are compared: `lcp_chars(snapshot, new
  prompt) / len(new prompt)` must be at least `KV_MATCH_RATIO` (0.65), and the prompt must be at
  least `KV_MIN_MATCH_CHARS` (512) characters long; the highest ratio wins.

A matched slot is restored through the engine's session file, and **what a restore can reuse is
limited by checkpoints, not by the 65% threshold**:

- The engine's state has a positional part (attention KV, per token position) and a recurrent
  part (recurrence and convolution history that describes "everything so far" and cannot be
  rewound). A checkpoint is a copy of the recurrent part — about 118 MB of host RAM each.
- Checkpoints are written only at boundaries while the prompt is read (the end of the system
  prompt / tool block, turn boundaries, and every `--prompt-cache-every` tokens). A restore can
  only resume from a checkpoint that is a prefix of the new prompt. Everything after that
  checkpoint is re-read even though its positional KV is still in the file.
- A saved session file carries **one** checkpoint (the deepest one). So a cross-slot restore is
  either an exact continuation or it falls back to that single checkpoint; if the file's
  checkpoint lies past the point where the new prompt diverges, the engine reuses nothing.
  Measured here: slots matched at 74% and 70% still restored with `0 reused`.
- Within a live session, the number of checkpoints the engine keeps is `--prompt-cache N`
  (default 6), evicted LRU by default. In a long conversation the middle checkpoints are
  evicted, so a request that rewrites the history N tokens back — a compaction pass, for example
  — finds no checkpoint at or before its end, falls back to the root checkpoint, and re-reads
  almost the whole conversation. For sessions that are compacted or rewritten, start the engine
  with `--prompt-cache 24 --prompt-cache-spread`: it keeps checkpoints spread back from the end
  of the conversation (dense near it, thinner further back), so rewinding N tokens re-reads about
  N instead of the whole thing. Each checkpoint costs ~118 MB of host RAM; this affects only
  host memory and GPU-to-host copies, not model throughput.

Lowering `KV_MATCH_RATIO` does not work around this — it only changes which slot is picked, not
how much of it can be reused.

## Quick start

Requirements: Python 3.8+ (standard library only) and an engine that supports session
save/restore. The three-tier logic runs with Strata; see "Scope" for `llama-server`.

1. Start the engine with its session save directory pointing at the warm directory (for Strata,
   `slot_save_path` in its config; for `llama-server`, `--slot-save-path`).
2. Create `agents.json` (format in `examples/agents.json.example`). An `agent` is a name with a
   system prompt; if the request has no system message, the agent's system prompt is prepended
   (and therefore becomes part of the stable prefix the slot is keyed on).
3. Start the proxy:

```bash
KV_MODELS_DIR=~/models \
UPSTREAM_PORT=8081 \
UPSTREAM_KIND=strata \
python3 kvslot_proxy.py
```

4. Call it like any OpenAI endpoint. Two optional extra body fields: `agent` and `thinking`;
   a session id can be given as body field `session` / `conversation_id` or header
   `x-kvslot-session`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"your-model","agent":"default","messages":[{"role":"user","content":"hello"}]}'
```

5. Call `POST /v1/slots/archive` before stopping the engine or shutting down
   (`examples/stop-hook.sh` is a minimal example).

### Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/v1/models` | upstream model list + slot summary |
| POST | `/v1/chat/completions` | proxy to upstream; extra fields `agent`, `thinking`, `session`; header `x-kvslot-session` |
| GET | `/v1/slots` | registry: hot / warm / cold slots, sizes, hits, budgets (metadata only; does not block behind a long request) |
| POST | `/v1/slots/presave` | save the hot slot into WARM now |
| POST | `/v1/slots/archive` | save the hot slot, then move all WARM slots to COLD (for stop / shutdown) |
| POST | `/v1/slots/evict` | save the hot slot, then evict COLD by LRU |

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `UPSTREAM_HOST` / `UPSTREAM_PORT` | `127.0.0.1` / `8080` | engine address |
| `UPSTREAM_KIND` | `auto` | `strata` or `llama`; `auto` asks the engine |
| `LISTEN_HOST` / `LISTEN_PORT` | `0.0.0.0` / `8000` | proxy listen address |
| `AGENTS_FILE` | `~/models/kvslot/agents.json` | agent name → system prompt |
| `KV_MODELS_DIR` | `~/models` | base directory for presets and slot dirs |
| `KV_PRESET_FILE` | `<KV_MODELS_DIR>/.model` | file containing the current preset name |
| `KV_SHM_DIR` | `/dev/shm/kvslots` | WARM directory |
| `KV_COLD_DIR` | `<KV_MODELS_DIR>/slots-ssd` | COLD directory |
| `KV_REGISTRY` | `<KV_MODELS_DIR>/kvslot/strata-registry.json` | slot registry |
| `KV_SNAP_DIR` | `<KV_MODELS_DIR>/kvslot/snaps` | prompt snapshots used for similarity matching |
| `KV_IDLE_SAVE_SEC` | `120` | idle seconds before the hot slot is saved to WARM |
| `KV_WARM_IDLE_DEMOTE_SEC` | `0` | 0 = never demote a warm slot to SSD just for being idle |
| `KV_WARM_MAX_BYTES` | `40 GiB` | WARM RAM budget (also capped by `MemAvailable - reserve`) |
| `KV_WARM_RESERVE_BYTES` | `8 GiB` | RAM left free for the engine and the system |
| `KV_COLD_MAX_BYTES` | `60 GiB` | COLD size budget |
| `KV_COLD_MAX_SLOTS` | `16` | COLD slot count limit |
| `KV_COLD_TTL_SEC` | `7 days` | COLD slot expiry |
| `KV_COLD_DISK_RESERVE` | `40 GiB` | free disk space kept free |
| `KV_MATCH_RATIO` | `0.65` | minimum prefix similarity to reuse a slot |
| `KV_MIN_MATCH_CHARS` | `512` | shorter prompts are never matched |
| `KV_MAINT_TICK` | `10` | maintenance loop interval (seconds) |
| `SLOT_DIR` / `MIN_COLD_TOKENS` / `MAX_COLD_BYTES` / `MAX_COLD_SLOTS` / `MODEL_KEY_EXTRA` / `PROXY_LOG` | — | older llama.cpp-path settings |

Preset names and their config paths live in `PRESET_CFG` near the top of the "strata smart KV
tiers" section; edit them to match your setup.

## Measured numbers

Not a benchmark — what was measured on the machine described above (Strata, FP16 KV, no
quantised KV). Prompt ~10K tokens unless noted:

| Case | Result |
|---|---|
| Cold prefill (no cache) | about 6.4 s |
| Restore saved slot, two-card save → single-card restore (needs the patch) | restore 0.71 s, whole request 1.3 s |
| Restore saved slot, single-card save → two-card restore (needs the patch) | restore 0.67 s, whole request 1.6 s |
| ~1.4K-token prompts | restore 0.4–0.5 s |
| Session file size for 10K tokens | about 372 MB |
| 650K-token conversation, compaction pass, default 6 checkpoints | 10,137 tokens reused, 642,391 re-read (~10 min) |
| 390K-token conversation, compaction pass hitting a live checkpoint | 389,532 tokens reused, 149 re-read (10 s) |

## Scope and known limits

- **The three-tier logic (WARM / COLD / archive / similarity matching) currently runs only when
  the upstream is Strata.** With `llama-server` the proxy falls back to a simpler path: one hot
  slot plus manual save/restore through llama.cpp's `/slots/:id?action=save|restore|erase`, with
  a cold LRU. Bringing the tiers to llama.cpp is not done yet.
- **One hot slot, serial requests.** Built for one person (or one agent harness) talking to one
  model at a time.
- **Cross-layout restore** (a session saved on one GPU layout restored on another) needs the
  engine patch in `patches/`; stock Strata does not have it. Not submitted upstream; if an issue
  or PR is opened, the link will be added here.
- **Restore is checkpoint-based.** A saved slot carries one checkpoint; a matched slot can
  therefore reuse nothing if that checkpoint is past the divergence point, and a live session
  only benefits from the checkpoints it still keeps (`--prompt-cache`, `--prompt-cache-spread`).
  See "Matching, restore, and what reuse actually means".
- **Strata only, Linux, CUDA build.** The patch base is Strata 0.2.31 (engine 0.1.74). Tested on
  one machine; not production software.

## Patches

`patches/0001-cross-topology-session-reshape.patch` is a modification of Strata's own
conversation-cache code (MIT, see `LICENSE-Strata` and `patches/NOTICE.md`). It lets a session
file saved on a single GPU be restored on a two-GPU layer split and vice versa: the engine
merges the per-stage pieces on the host and re-slices them for the layout that is actually
running. Apply with `git apply -p1` (or `patch -p1`) inside a Strata 0.2.31 source tree.

## License

MIT (`LICENSE`). The Strata patch is a derivative of MIT-licensed Strata code and keeps its
original notice (`LICENSE-Strata`).

## Credits

- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors — the engine this
  was built and tested against.
- Ideas in the wider community (LMCache, SGLang HiCache, llama.cpp's `--cache-ram` and slot
  save/restore) were very helpful when thinking about the design.
