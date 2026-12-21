# kvslot-proxy

**A lightweight, local implementation of automatic KV hot / warm / cold slot switching.**
A single-file OpenAI-compatible proxy in front of a local `llama-server` /
[Strata](https://github.com/Niko1221/Strata) engine: when a conversation goes idle or another one
arrives, the live KV cache is saved as a slot and parked in RAM or on SSD; the next matching
request brings the right slot back in under a second instead of re-prefilling. One engine serves
one session at a time at full speed, and session switching gives it the feel of a concurrent
server on home-server hardware.

English | [中文](README.zh-CN.md)

**At a glance**

| | |
|---|---|
| **What it is** | A single-file Python proxy (standard library only) between your clients and the engine. Clients see a normal OpenAI `/v1/chat/completions` endpoint. |
| **Main job** | Automatic **hot (VRAM) / warm (RAM) / cold (SSD)** KV slot management: save the live session when it goes idle or is replaced, pick and restore the best-matching slot for the next request, enforce RAM/SSD budgets, TTL and LRU, archive on shutdown. |
| **Reuse granularity** | **Checkpoint-based** — the finest state the engine can save/restore through its API. Why not tokens/blocks/trees is explained in ["What gets reused: checkpoints, and why not finer"](#what-gets-reused-checkpoints-and-why-not-finer). |
| **Why it exists** | A home server cannot afford batching-engine concurrency in VRAM. Swapping slots at the session level gives the feel of concurrency while VRAM stays dedicated to one long context — and cheap DDR3 keeps dozens of long-context slots in RAM. |
| **Built and tested on** | Ubuntu, 2× V100 16GB, X99 board, 125 GB DDR3, Strata 0.2.31. One machine; not production software. |
| **Works with** | **Strata** (0.2.31, Linux/CUDA): full three-tier behaviour; single-GPU, layer-split and peer layouts all supported. **llama.cpp `llama-server`**: legacy path (one hot slot + save/restore to disk, no warm tier). **Secondary / experimental:** batch (parallel) slots — correctness works, but throughput was worse in our tests, not the default; see "Secondary and experimental work". |

**Headline numbers** (measured there; ~10K-token prompt unless noted):

- prefill from scratch ≈ **6.4 s** → restore a saved slot ≈ **0.7 s** (whole request 1.3 s)
- a 650K-token agent conversation compacting with the engine's default checkpoints reused only
  10,137 tokens and re-read 642,391 (**614 s**); the same kind of pass landing on a live
  checkpoint (390K case) reused 389,532 and re-read 149 (**10 s**)
- dozens of long-context slots fit in `/dev/shm` at DDR3 prices

## What you get

- **Session switches cost a swap, not a prefill.** Every saved conversation — main agent,
  sub-agent, another client — is a slot; the next request resumes the right one.
- **Three tiers with sane defaults.** HOT is the engine's live session in VRAM. WARM is
  `/dev/shm` (RAM; survives engine/proxy restart, lost on reboot). COLD is SSD (survives reboot;
  LRU + TTL + size budgets).
- **SSD-friendly.** Warm slots stay in RAM. The SSD is written once at service stop / shutdown
  via `POST /v1/slots/archive`, or when the RAM budget is genuinely exceeded.
- **Model-aware.** Slots are keyed by model fingerprint; switching models never restores another
  model's cache.
- **Observable.** `GET /v1/slots` returns hot/warm/cold metadata without blocking behind a long
  request; every event is logged.
- **Easy to run.** One Python file, standard library only.

| Situation | What happens |
|---|---|
| A request arrives | Exact match on model fingerprint + key (session id or stable prefix); otherwise the best warm/cold slot with ≥65% longest-common-prefix similarity is restored. |
| Hot session idle for 120 s | Saved into WARM automatically. |
| Another session takes the hot slot | The previous session is saved into WARM first (switch), then the best match is restored. |
| Service stops / machine shuts down | `POST /v1/slots/archive` saves the hot slot and moves all warm slots to COLD. |
| Warm RAM budget exceeded | Least-recently-used warm slots move to COLD. |

## How it works

What happens to one request:

```mermaid
flowchart TD
    C["Client (agent harness, script, other tool)<br/>OpenAI-compatible request, optional session id"] --> K["kvslot-proxy :8000<br/>key = model fingerprint + session id or stable prefix"]
    K --> H{"Same key as the<br/>current hot slot?"}
    H -->|"yes (hot hit)"| F["Forward to the engine :8081"]
    H -->|"no"| S["Save the hot slot to WARM (switch)"]
    S --> W{"Exact key or ≥65% prefix<br/>match in WARM?"}
    W -->|"yes"| R["Restore that slot into the engine"]
    W -->|"no"| D{"Matching slot in COLD (SSD)?"}
    D -->|"yes"| P["Copy it back to WARM, then restore"]
    D -->|"no"| CS["Cold start: the engine prefills the whole prompt"]
    P --> R
    R --> F
    CS --> F
    F --> O["Stream the answer back"]
```

How a slot moves between the three tiers:

```mermaid
stateDiagram-v2
    direction LR
    state "HOT · live session in VRAM" as HOT
    state "WARM · /dev/shm (RAM)" as WARM
    state "COLD · SSD" as COLD

    HOT --> WARM: idle 120 s / another session arrives / presave
    WARM --> HOT: restored by the next matching request
    WARM --> COLD: archive at stop / WARM budget exceeded (LRU)
    COLD --> WARM: copied back on restore (promote)
    COLD --> [*]: TTL expired or LRU eviction
```

The key for a request is the model fingerprint plus an explicit session id (`session` /
`conversation_id` field or `x-kvslot-session` header), or, if the client does not send one, the
request's **stable prefix**: everything up to and including the first user message. A restored
slot lets the engine resume instead of prefilling the prompt from scratch.

### What gets reused: checkpoints, and why not finer

The diagram shows *which* slot is restored; the next question is *how much* of it can be reused.
A slot is reused at the granularity of the engine's **checkpoint**, not per token, per KV block
or through a shared prefix tree. That is not a shortcut — it follows directly from the project
being a lightweight proxy: it runs outside the engine, talks to it only over HTTP, and
persists/restores sessions through the engine's own save/restore API. The finest state the engine
can hand over that way is a checkpoint, so that is what a slot carries. ("Checkpoint" is this
engine's term; other engines expose reuse at other granularities — vLLM, for example, caches
full KV blocks by hash, default block size 16 tokens, which is not a checkpoint.)

What the engine keeps, and what can be cut:

- **Positional part**: attention K/V, one entry per token position. In principle any prefix
  length could be sliced out of it.
- **Recurrent part**: recurrence/convolution history that summarises "everything so far" and
  **cannot be rewound**. A **checkpoint** is a copy of this part: ~118 MB of host RAM each,
  written only at boundaries while a prompt is read (end of the system/tool block, turn
  boundaries, and every `--prompt-cache-every` tokens).
- A restore can only resume from a checkpoint that is a prefix of the new prompt. Everything
  after that checkpoint is re-read even though its positional KV is still in the file.

Checkpoint **placement and selection** (when a checkpoint is taken, how many are kept, how they
are spread) is the engine's choice, controlled by engine flags such as `--prompt-cache` and
`--prompt-cache-spread`; the proxy only saves and restores whatever checkpoint the engine hands
over. It is therefore an operating detail of the main line, not a separate branch — the only
branch-like experiments in this repository are listed under "Secondary and experimental work".
Changing what the engine checkpoints (e.g. multiple checkpoints per saved slot or block-level
sharing) would be an engine change and is not implemented.

Why not a finer granularity:

| Alternative | What it would need | Why the proxy does not do it |
|---|---|---|
| Per-token / per-block offload | Engine-internal KV streaming between VRAM and host RAM, plus a way to snapshot/restore arbitrary positions | Strata already streams KV between VRAM and host during decode, but that serves the *live* context and is not exposed through the HTTP API; a proxy cannot read engine memory or cut a session at an arbitrary token. |
| Paged blocks / block-hash prefix caching (vLLM-style) | Paged KV allocator and block table inside the engine; vLLM's automatic prefix caching hashes **full blocks** (default block size 16 tokens, configurable) by parent hash + block tokens and shares them by reference count | It works there because a pure-attention KV is positional and can be cut at any block boundary. Doing the same here would need paged allocation, block tables and reference counting inside the engine — the opposite of a single-file, engine-agnostic proxy, and Strata's session API only hands over whole checkpoints. |
| Radix/prefix tree across many sessions | Shared KV blocks between sessions with reference counting | Same engine-internal requirement; the proxy can choose which saved session to restore, but cannot merge or share blocks between two saved sessions. |
| Whole-prompt exact match only | Hash of the whole prompt | Too brittle for agent histories (compaction rewrites tails); prefix similarity picks the closest slot, but how much is actually reused is still bounded by the checkpoint. |
| **Checkpoint (chosen)** | The engine's own session save/restore | Atomic, layout-aware state the engine already serialises and restores; works across restarts and processes, and across GPU layouts with patch `0001`, with no engine fork. |

What that means in practice:

- A saved session file carries **one** checkpoint (the deepest one). A cross-slot restore is either
  an exact continuation or falls back to that one checkpoint; if the checkpoint lies past the
  divergence point, nothing is reused. Measured: slots matched at 74% / 70% still restored with
  `0 reused`.
- Therefore **lowering `KV_MATCH_RATIO` (65%) does not help**: it decides which slot is picked,
  not how much of it can be reused.
- In short, reuse is "up to the last common checkpoint", not "up to the last common token". That
  is the price of leaving the engine untouched. Inside a live session, keeping more checkpoints
  buys back most of the loss for rewrites and compaction.

**Is this granularity a fit, or an oversight?** Both, honestly. For the common agent pattern —
a session continues, or another session switches in and back — the deepest checkpoint is at the
end of the prompt, so checkpoint granularity costs nothing. It costs when history before the
deepest checkpoint is rewritten (compaction, branching), and that is where more checkpoints
(`--prompt-cache 24 --prompt-cache-spread`) are needed. What we have **not** done is save
several checkpoints inside one session file: that needs a small engine change and ~118 MB per
extra checkpoint per slot, which would bloat every parked slot in RAM and SSD. It is a known
limitation, not a claim that finer reuse is impossible; block-level sharing would need engine
internals and is out of scope for a lightweight proxy.

#### Compaction and history rewrites need more checkpoints

- `--prompt-cache N` (default 6) caps the checkpoints kept in a live session; eviction is LRU.
  In a long conversation the middle checkpoints are evicted, so a request that rewrites the last
  N tokens back (a compaction pass, for example) finds no checkpoint at or before its end, falls
  back to the root checkpoint and re-reads almost everything. Measured on a 796K-token session: a
  652,528-token compaction request reused 10,137 tokens and re-read 642,391 (614 s).
- Run the engine with `--prompt-cache 24 --prompt-cache-spread` when sessions get compacted:
  checkpoints are kept spread back from the conversation's end (dense near it, thinner further
  back), so rewinding N tokens re-reads about N. ~118 MB of host RAM per checkpoint (6 → 24 ≈
  +2.1 GB); host memory and copies only — no effect on model throughput.
- A compaction pass that lands on a live checkpoint (390K case) reused 389,532 tokens and
  re-read 149 (10 s).

```mermaid
flowchart TB
    Q["A request that rewrites the last N tokens<br/>(a compaction pass): where can it resume?"]
    Q --> A["Default --prompt-cache 6, LRU eviction<br/>mid-session checkpoints are evicted and the request<br/>ends before the survivors → falls back to the root"]
    Q --> B["--prompt-cache 24 --prompt-cache-spread<br/>checkpoints are packed back from the session end<br/>rewinding N tokens re-reads about N"]
    A --> A1["Measured, 650K compaction:<br/>10,137 reused + 642,391 re-read = 614 s"]
    B --> B1["Measured, 390K compaction:<br/>389,532 reused + 149 re-read = 10 s"]
```

## Why this design

A home server has limited VRAM, and an agent workload pulls in three directions at once: a
**large context window** (cutting agent sessions short costs quality), **output speed** (the
stream has to stay usable for a person or an agent loop), and the **feel of concurrent
conversations** (a main agent, a sub-agent and a title request arrive interleaved).

A batching engine (vLLM and similar) buys concurrency by holding several sequences in VRAM at
once — multiplying KV memory, the first resource to run out here, and shrinking the context
window that still fits. This project takes the other trade: the engine serves **one sequence at
a time** at full speed with the whole context window in VRAM, and concurrency is handled at the
session level. A conversation that is not generating uses no GPU: its KV cache sits in RAM (or
SSD) as a slot and comes back in 0.4–0.8 s for the slot sizes measured below. Agent traffic is
bursty — a model call, then tool work or a user reply, then the next call — so swapping slots
replaces re-prefilling (seconds to minutes), and interleaved conversations feel close to a
batching server while VRAM stays dedicated to one long context.

That trade has a matching cost, accepted on purpose: reuse is checkpoint-granular (see above)
rather than token-granular, because finer reuse would mean changing the engine instead of
wrapping it. What the design buys in return is portability and simplicity — one Python file,
one HTTP API, works with any engine build that can save and restore sessions.

The RAM tier is where a platform like X99 shines: DDR3 is very cheap, so 125 GB of RAM can park
many long-context slots in `/dev/shm` — capacity that would be prohibitive as VRAM.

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

4. Call it like any OpenAI endpoint. Two optional extra body fields: `agent` and `thinking`; a
   session id can be given as body field `session` / `conversation_id` or header
   `x-kvslot-session`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"your-model","agent":"default","messages":[{"role":"user","content":"hello"}]}'
```

5. Call `POST /v1/slots/archive` before stopping the engine or shutting down
   (`examples/stop-hook.sh` is a minimal example).

## Compatibility and what it takes to reproduce it

**The proxy itself: very light.** One Python file, Python 3.8+, standard library only — no pip
installs, no subprocesses, no external commands. Its only OS assumptions are in the warm tier
and the budgets: warm slots default to `/dev/shm` (Linux tmpfs, cleared on reboot); available
memory is read from `/proc/meminfo` (if unreadable, only the static budget applies); free disk
space falls back to the cold-tier cap. So it is not tied to one machine — but on systems without
`/dev/shm` or `/proc/meminfo` (macOS / Windows) you have to point the warm directory at a normal
folder and lose the memory headroom guard; not tested there.

**The engine side is where the requirements are.**

| Item | Status |
|---|---|
| Engine version | Built and tested only on Strata 0.2.31 (engine 0.1.74), Linux, CUDA. Session save/restore is the engine's own feature; the proxy only calls its HTTP API. |
| Two-GPU modes | Both dual-card modes work and were tested: layer split (`--layer-split`) and peer (the second card caches expert weights only; the whole K/V stays on the main card). Dual-card session files are format v2 (per-stage images), an engine change of ours from 12-20; make sure your Strata build has it. |
| Single ↔ two-GPU restores | Needs `patches/0001-cross-topology-session-reshape.patch` (made against 0.2.31 sources; newer versions may need a rebase). |
| Cross-slot reuse | Checkpoint-based; a saved slot carries one checkpoint (see "Pitfalls"). |
| Batch (parallel) slots | **Experimental, secondary — not the main line.** Correctness works, but throughput was worse than single-slot in our tests; not the default. See "Secondary and experimental work". |
| Rejected presets | No `slot_save_path`, a model name starting with `hy4-flash`, or parallel/batch flags on an engine without the batch-slot patch. |
| `llama-server` | Legacy path works (one hot slot + save/restore via `--slot-save-path` + LRU over saved slot files); no WARM tier. Secondary path — the three-tier logic runs on Strata. See "Secondary and experimental work". |

**Local conventions to edit for your setup** (all in `kvslot_proxy.py`, small changes):

- `PRESET_CFG`: preset name → config file (relative to `KV_MODELS_DIR`); defaults are the Qwen
  presets (`strata-qwen4/strata.json`, etc.). Change this table for your model or names.
- `KV_PRESET_FILE` (default `~/models/.model`): holds the current preset name; falls back to
  `qwen4` if missing. If your switching script does not write it, set the env var or the default.
- Only a few fields are read from the preset JSON: `args` (parallel flags, model name),
  `slot_save_path`, `api_key`, `model_name`. If you don't use a Strata-style `strata.json`, a
  file with the same shape is enough.
- Engine log: the proxy scans `<config dir>/logs/serve-8081.log` for the trailing
  `slot save/restore on: <dir>` line, because the directory the engine actually uses may differ
  from the one in the config. The log filename is hard-coded; if your launcher names it
  differently, edit `_engine_logged_slot_dir()` or make sure `slot_save_path` in the config is
  the real path.
- To skip auto-detection entirely: set `UPSTREAM_KIND=strata` and `UPSTREAM_PORT=...` yourself.

**Bottom line:** the proxy is easy to move; what is harder to move is the engine build (Strata
0.2.31 plus our two-GPU engine changes) and the directory/naming conventions above. On a new
machine: bring the same Strata build (or any build that can save/restore sessions), write a
preset JSON with the same fields, edit `PRESET_CFG` / `KV_PRESET_FILE` / the log path, and it
runs. Single-GPU on an untouched upstream Strata should also work in principle (session
save/restore is built in), but we have not measured that combination.

## Pitfalls and technical notes

### Checkpoint-based reuse

Why reuse is checkpoint-based (and not per token/block) is explained in
["What gets reused: checkpoints, and why not finer"](#what-gets-reused-checkpoints-and-why-not-finer)
above, including the compaction / `--prompt-cache` notes.

### Single GPU vs two-GPU layer split

- The server has two GPUs. Larger presets split the model across both (`--layer-split`); smaller
  ones (or when one GPU is needed elsewhere) run on one card.
- There is also a peer mode: the second card caches expert weights only and the whole K/V stays
  on the main card, so its layout matches single-GPU and peer slots are interchangeable with
  single-GPU slots without the patch. Only single-GPU ↔ layer-split changes the layout.
- The engine writes the GPU layout into the session file and refuses a restore whose layout
  differs. Because the same machine switches presets (single GPU ↔ layer split), a slot saved
  under one layout was unusable under the other.
- `patches/0001-cross-topology-session-reshape.patch` merges the per-stage pieces on the host
  and re-slices them for the layout that is actually running, so single-GPU and two-GPU slots
  are interchangeable. The proxy is layout-agnostic; the patch is only needed for cross-layout
  restores.

### Smaller lessons

- **The SSD is not a write target during normal running.** Warm slots live in `/dev/shm`; idle
  demotion to SSD is off by default (`KV_WARM_IDLE_DEMOTE_SEC=0`); one archive call at stop
  time moves everything to COLD.
- **A matched slot can still reuse nothing.** Watch `prompt X = Y reused + Z read` in the engine
  log instead of assuming a restore reused the whole prompt.
- **Don't probe the engine while it is prefilling.** A long prefill blocks the engine's
  endpoints; `/v1/slots` reads proxy metadata only.
- **Slot files are big:** ~24 KB per token, ~372 MB for 10K tokens. Budget RAM and SSD with that
  in mind.

## Measured results

Not a benchmark — what was measured on the machine described above (Strata, FP16 KV, no
quantised KV, unless noted).

| What | Result |
|---|---|
| Cold prefill, ~10K tokens | ≈6.4 s |
| Restore a saved slot (10K tokens), two-card save → single-card restore (needs the patch) | 0.71 s; whole request 1.3 s |
| Restore a saved slot (10K tokens), single-card save → two-card restore (needs the patch) | 0.67 s; whole request 1.6 s |
| Restore ~1.4K-token slots | 0.4–0.5 s |
| Session file size, 10K tokens | ≈372 MB (≈24 KB/token) |
| 650K-token session, compaction pass, default 6 checkpoints | 10,137 tokens reused, 642,391 re-read (614 s) |
| 390K-token session, compaction pass hitting a live checkpoint | 389,532 tokens reused, 149 re-read (10 s) |
| Warm tier capacity | 40 GiB budget on a 125 GB box — dozens of long-context slots in `/dev/shm` |
| llama.cpp legacy path (CPU, 0.5B, isolated test) | cold start 2.68 s → restore 0.07 s, hot hit 0.05 s (1496 / 1497 tokens cached) |

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/v1/models` | upstream model list + slot summary |
| POST | `/v1/chat/completions` | proxy to upstream; extra fields `agent`, `thinking`, `session`, `id_slot` (optional batch-slot preference); header `x-kvslot-session` |
| GET | `/v1/slots` | registry: hot / warm / cold slots, sizes, hits, budgets (metadata only; does not block behind a long request) |
| POST | `/v1/slots/presave` | save every hot slot (with at least `MIN_COLD_TOKENS` tokens) into WARM now |
| POST | `/v1/slots/archive` | save every hot slot, then move all WARM slots to COLD (for stop / shutdown) |
| POST | `/v1/slots/evict` | save every hot slot, then evict COLD by LRU |

## Environment variables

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

## Secondary and experimental work

These are **not** the main line of this repository (lightweight automatic hot/warm/cold slot
switching for one engine session). They are kept because they work and the data is useful.

### Batch (parallel) slots — experimental, not recommended as default (2026-12-21)

We tried letting the engine serve `"parallel": 2` batch slots on two V100 16GB cards
(`--batch-mtp --batch-groups 1`) with one hot session per slot (`patches/0002`, `id_slot`).
Correctness worked: two 300-token generations ran at once in 6.9 s total, a third request queued
≈5.5 s, an evicted slot saved to warm (≈0.4 s) and restored with `cache_n 914` (162 ms prefill),
and slot files stayed interchangeable with the single-slot layout. **But speed did not meet
expectations:** single-request decode was ≈70–78 tok/s (versus ≈127–133 single-slot), two
concurrent requests summed to ≈97–114 tok/s, cold 15.6K prefill dropped to ≈745–796 tok/s (versus
≈1358–1587), and host RAM use grew by ~48 GB. We have not established whether this is our
patch/proxy handling or the engine's batch scheduler's own per-window cost; engine logs suggest
the latter is at least part of it. The proxy keeps the capability (idle auto-save, `presave`,
`archive`, `evict` act per slot; without the patch an engine refuses session files under
`--batch` and the preset is treated as incapable), but the default remains a single slot.
Full numbers and the three candidate causes: [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md).

### llama.cpp legacy path (2026-12-21)

With an off-the-shelf `llama-server` (CPU, 0.5B model, its own ports 18000 / 18081 and a scratch
directory — the live config was not touched), four requests: switching agent saved the slot
(≈18 MB / 1498 tokens); switching back restored it in 0.07 s with 1496 tokens cached (cold start
was 2.68 s); the same agent again was a hot hit in 0.05 s. So swapping instead of re-prefilling
holds on llama.cpp too — slots simply land in `--slot-save-path`, with no `/dev/shm` warm tier
and no archive step. This path has only one hot slot and a cold LRU; the three-tier logic is
Strata-only for now.

### Cross-layout patch

Single-GPU ↔ two-GPU layer-split restores need `patches/0001-cross-topology-session-reshape.patch`.
It supports the main line (slot portability across GPU layouts) and is covered in
"Pitfalls and technical notes" and "Patches".

## Scope and known limits

- **The three-tier logic (WARM / COLD / archive / similarity matching) currently runs only when
  the upstream is Strata.** With `llama-server` the proxy falls back to a simpler path: one hot
  slot plus manual save/restore through llama.cpp's `/slots/:id?action=save|restore|erase`, with
  a cold LRU. Bringing the tiers to llama.cpp is not done yet.
- **Cross-layout restore** (a session saved on one GPU layout restored on another) needs the
  engine patch in `patches/`; stock Strata does not have it. Not submitted upstream; if an issue
  or PR is opened, the link will be added here.
- **Restore is checkpoint-based.** A saved slot carries one checkpoint; a matched slot can
  therefore reuse nothing if that checkpoint is past the divergence point, and a live session
  only benefits from the checkpoints it still keeps (`--prompt-cache`, `--prompt-cache-spread`).
  See "What gets reused" above.
- **Strata only, Linux, CUDA build.** The patch base is Strata 0.2.31 (engine 0.1.74). Tested on
  one machine; not production software.
- **Hot slots: one by default.** A single-slot engine serves one request at a time; other
  conversations wait in WARM/COLD as slots. One hot slot per batch slot (`patches/0002`) exists
  only as an experiment and was slower in our tests (see "Secondary and experimental work").

## Patches

`patches/0001-cross-topology-session-reshape.patch` and `patches/0002-batch-slot-session.patch`
are modifications of Strata's own code (MIT, see `LICENSE-Strata` and `patches/NOTICE.md`). It lets a session
file saved on a single GPU be restored on a two-GPU layer split and vice versa: the engine
merges the per-stage pieces on the host and re-slices them for the layout that is actually
running. `0002` is an experimental change that makes session SAVE/RESTORE work per batch slot
(`SAVE <slot> <path>` / `RESTORE <slot> <path>`, `/slots/<n>?action=save|restore`, optional
`id_slot` in chat requests), which is what lets the proxy keep one hot session per batch slot; it
is kept for reproduction and tuning, not as a recommended setting (see
`docs/attempt-batch-slots-20261221.md`). Apply with
`git apply -p1` (or `patch -p1`) inside a Strata 0.2.31 source tree.

## License

MIT (`LICENSE`). The Strata patch is a derivative of MIT-licensed Strata code and keeps its
original notice (`LICENSE-Strata`).

## Credits

- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors — the engine this
  was built and tested against.
- Ideas in the wider community (LMCache, SGLang HiCache, llama.cpp's `--cache-ram` and slot
  save/restore) were very helpful when thinking about the design.
