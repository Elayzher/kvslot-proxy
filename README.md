# kvslot-proxy

A single-file, OpenAI-compatible proxy that manages KV-cache slots in three tiers — **hot (VRAM) / warm (RAM) / cold (SSD)** — for a local single-session LLM engine. When a conversation goes idle or another one arrives, the live KV cache is saved as a slot; the next matching request restores it instead of re-prefilling the prompt.

- **Scope:** an external extension of the engine's own session cache. When the live set fits in that cache (`--prompt-cache 24` on Strata), a direct connection already hits and is ≈0.3 s/request faster than going through the proxy; the gain appears only when a conversation is *not* in the engine cache — more live sessions than the cache holds, an engine/proxy restart, or a slot archived to SSD. See [Where the gain shows up](#where-the-gain-shows-up).
- **Main function:** automatic hot/warm/cold slot switching with RAM/SSD budgets, LRU, TTL and archive-on-shutdown.
- **Reuse unit:** the engine's checkpoint (see [Core design](#23-reuse-granularity-checkpoints)).
- **Runtime:** one Python 3.8+ file, standard library only.
- **Engine:** Strata 0.2.31 (full three-tier logic); `llama-server` legacy path and batch slots are secondary/experimental.
- **What it does not do:** no concurrency acceleration. Batch slots were tried on this hardware and were slower than one slot; the root cause and numbers are in section 6 and [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md).

## 1. Overview

A home server has limited VRAM. Running a batching engine to hold several sequences in VRAM multiplies KV memory and shrinks the context window that still fits. This proxy takes the opposite trade: the engine serves one sequence at a time at full speed with the whole context window in VRAM, and concurrency is handled at the session level — a conversation that is not generating occupies no GPU; its KV cache waits in RAM (or SSD) as a slot and is restored when needed.

**Scope.** The proxy extends the engine's own session cache; it does not replace it. With `--prompt-cache 24 --conversation-cache-mib 32000`, Strata already keeps checkpoints for up to 24 sessions in host RAM: while the live set fits there, a direct connection hits and is ≈0.3 s/request faster than the proxy (3 sessions × 3 rounds, ≈2.3K tokens each: direct rounds 2–3 0.24–0.37 s/request vs 0.56–0.86 s/request through the proxy). The proxy's gain appears when a conversation is **not** in the engine cache — more live sessions than it holds, an engine/proxy restart, or a slot archived to SSD — where a slot restore (0.4–0.7 s) replaces a cold prefill (4–6 s). Measured: 28 sessions × 2 rounds, ≈4.1K tokens each — direct 171.2 s, via proxy 103.9 s (1.65×), round 2 = 5.1× (see [Where the gain shows up](#where-the-gain-shows-up)).

### Core idea and design contributions

**Core idea.** Keep the engine single-session, full-speed, with the whole context in VRAM; treat each conversation's KV cache as a swappable slot; manage three storage tiers (VRAM / RAM / SSD) outside the engine so that switching conversations costs a slot restore (~0.7 s) instead of a prefill (~6.4 s).

**Design contributions.**

| Contribution | What it is | Why it is different |
|---|---|---|
| External three-tier slot manager | Single-file proxy over the engine's HTTP session save/restore API: automatic switch on request, idle save, memory-aware warm budget, archive-on-stop SSD policy, model-fingerprint + session/prefix keying, similarity fallback | Tiered KV caching and prefix reuse exist inside paged engines (vLLM APC, SGLang HiCache, LMCache) or as manual slot APIs (llama.cpp); this makes three-tier switching automatic and external for a non-paged single-session engine, with no engine internals on the main path |
| Checkpoint-granular reuse model | Explicit account of what a slot can reuse: the engine's checkpoint (recurrent-state snapshot + positional KV), one per saved slot; the match ratio only picks the slot, never the reused amount; compaction tuning with `--prompt-cache 24 --prompt-cache-spread` | Turns a hidden engine constraint into an operating model with measured consequences (614 s → 10 s-class on compaction) and explains why token/block-level reuse requires engine changes |
| Cross-layout slot portability | Patch `0001`: merge per-stage session images on the host and re-slice them for the running GPU layout, so single-GPU and layer-split presets share one slot pool | Lets a machine that switches presets keep parked conversations usable instead of invalidating them |
| Measured characterization and negative result | Home-server numbers (restore vs prefill, slot sizes, warm capacity, where the gain ends), and a documented batch-slot attempt with a root-cause breakdown (dual-card and single-card control: per-window fixed cost, second hot slot squeezing the expert cache, host RAM) | Gives reproducible data and records what did not work, so the same path need not be repeated blindly |

**Positioning.** The project claims neither a new KV algorithm, nor a new cache data structure, nor a concurrency advantage — concurrency measured as a negative result on this hardware (section 6). Its contribution is the design and implementation above: when the live working set exceeds what a single-session local engine caches itself, tiered checkpoint-granular session slots hold those conversations and skip the re-prefill, with the trade-offs, boundaries and dead ends measured and written down. Related approaches (vLLM automatic prefix caching, SGLang HiCache, LMCache, llama.cpp `--cache-ram` and slot save/restore) are credited in section 7.

### Request flow

```mermaid
flowchart TD
    C["Client (agent harness, script, tool)<br/>OpenAI-compatible request, optional session id"] --> K["kvslot-proxy :8000<br/>key = model fingerprint + session id or stable prefix"]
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

### Slot tiers

| Tier | Location | Survives engine/proxy restart | Survives reboot | Leaves the tier when |
|---|---|---|---|---|
| HOT | Live session in VRAM | — (it is the engine session) | no | idle 120 s, another session arrives, `presave`/`archive`/`evict` |
| WARM | `/dev/shm` (RAM) | yes | no | restored into HOT, moved to COLD by archive or when the RAM budget is exceeded (LRU) |
| COLD | SSD (`slots-ssd`) | yes | yes | TTL expires, LRU eviction, or copied back to WARM on restore |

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

The SSD is not a normal write target: warm slots stay in `/dev/shm`, idle demotion to SSD is off by default, and one `POST /v1/slots/archive` call at stop time moves everything to COLD. The SSD is written otherwise only when the WARM budget is genuinely exceeded.

## 2. Core design

### 2.1 Slot key and matching

A slot is keyed by:

- **model fingerprint** (model name/architecture/context), so a model switch never restores another model's cache;
- plus an explicit **session id** (`session` / `conversation_id` body field, or `x-kvslot-session` header), or, if the client sends none, the request's **stable prefix** — everything up to and including the first user message.

Matching order: exact key in the hot slot → exact or ≥65% longest-common-prefix similarity in WARM → the same in COLD → cold start (full prefill). Prompts shorter than `KV_MIN_MATCH_CHARS` (512 chars) are not matched by similarity. An `agent` (name + system prompt from `agents.json`) is prepended when the request has no system message, so it becomes part of the stable prefix.

`KV_MATCH_RATIO` selects *which* slot to restore; it does not change *how much* of it is reused (see below).

### 2.2 Slot lifecycle

- **Hot hit:** same key as the current hot slot → forwarded directly.
- **Switch:** another session arrives → the current hot slot is saved to WARM first, then the best match is restored.
- **Idle save:** after `KV_IDLE_SAVE_SEC` (default 120 s) without a request, the hot slot is saved to WARM.
- **Budget and cleanup:** WARM is capped by `KV_WARM_MAX_BYTES` and by `MemAvailable - reserve`; exceeding it demotes LRU warm slots to COLD. COLD has size, slot-count and TTL limits.
- **Stop / shutdown:** `POST /v1/slots/archive` saves the hot slot and moves all warm slots to COLD.

### 2.3 Reuse granularity: checkpoints

The proxy is a lightweight process outside the engine: it talks to the engine over HTTP and persists/restores sessions through the engine's own session save/restore API. The finest state that API can hand over is a **checkpoint**, so a slot carries one checkpoint (the deepest one) plus the positional KV.

What the engine keeps:

- **Positional part:** attention K/V, one entry per token position. Any prefix length could in principle be sliced out of it.
- **Recurrent part:** recurrence/convolution history that summarises "everything so far" and **cannot be rewound**. A checkpoint is a copy of this part (~118 MB host RAM each), written only at boundaries while a prompt is read: end of the system/tool block, turn boundaries, and every `--prompt-cache-every` tokens.
- A restore can only resume from a checkpoint that is a prefix of the new prompt. Everything after that checkpoint is re-read even if its positional KV is still in the file.

Why not a finer unit:

| Approach | What it requires | Here |
|---|---|---|
| **Checkpoint (adopted)** | Engine's own session save/restore | Atomic, layout-aware state; works across restarts, processes and (with patch `0001`) GPU layouts, with no engine fork. |
| Per-token / per-block offload | Engine-internal KV streaming plus snapshot/restore at arbitrary positions | Strata streams KV between VRAM and host during decode, but that serves the live context and is not exposed over HTTP; a proxy cannot read engine memory or cut a session at an arbitrary token. |
| Paged blocks / block-hash prefix cache (vLLM-style) | Paged KV allocator, block tables, reference counting; vLLM caches full blocks (default 16 tokens) keyed by parent hash + block tokens | Needs engine internals; Strata's session API only hands over whole checkpoints. |
| Radix/prefix tree across sessions | Shared KV blocks between sessions | Same engine-internal requirement; the proxy can only choose a saved session to restore, not merge or share blocks. |
| Whole-prompt exact match only | Hash of the full prompt | Too brittle for agent histories (compaction rewrites tails); similarity matching picks the closest slot, but reuse is still bounded by the checkpoint. |

Consequences:

- Cross-slot reuse is either an exact continuation or falls back to the single checkpoint in the file. If that checkpoint lies past the divergence point, nothing is reused (measured: slots matched at 74% / 70% still restored with `0 reused`).
- Lowering `KV_MATCH_RATIO` does not help: it only decides which slot is picked.
- Reuse is "up to the last common checkpoint", not "up to the last common token". This is the cost of not modifying the engine.
- Checkpoint **placement and count** are engine settings (`--prompt-cache`, `--prompt-cache-spread`), not proxy settings. The proxy saves and restores whatever checkpoint the engine hands over.
- Saving multiple checkpoints per slot, or block-level sharing, is not implemented (engine change).

## 3. Technical details

### 3.1 Slot files and registry

- Session file size: ~24 KB per token (≈372 MB for 10K tokens); 1M-token contexts are ~24 GB and are why the warm tier lives in RAM, not VRAM.
- Warm directory: `KV_SHM_DIR` (`/dev/shm/kvslots`); cold directory: `KV_COLD_DIR` (`<KV_MODELS_DIR>/slots-ssd`); slot files use the engine's `kvslot-<key>.bin` naming.
- Registry: `KV_REGISTRY` (`<KV_MODELS_DIR>/kvslot/strata-registry.json`) holds tier, token count, agent, file, size, last-used time for each slot.
- `GET /v1/slots` reads metadata only and does not block behind a long prefill.

### 3.2 Checkpoints, compaction and history rewrites

- `--prompt-cache N` (default 6) caps the checkpoints kept in a live session; eviction is LRU. In a long conversation the middle checkpoints are evicted, so a request that rewrites the last N tokens back (e.g. compaction) falls back to the root checkpoint and re-reads almost everything.
- Run the engine with `--prompt-cache 24 --prompt-cache-spread` when sessions are compacted: checkpoints are spread back from the end of the conversation (dense near the end, thinner further back), so rewinding N tokens re-reads about N. Each checkpoint is ~118 MB of host RAM (6 → 24 adds ~2.1 GB); host memory and copies only, no effect on model throughput.

| Case | Reused | Re-read | Time |
|---|---|---|---|
| 796K-token session, 652,528-token compaction request, default 6 checkpoints | 10,137 | 642,391 | 614 s |
| 390K-token session, compaction landing on a live checkpoint | 389,532 | 149 | 10 s |

### 3.3 Engine integration and presets

- Strata is called through its HTTP session save/restore API; the proxy reads only a few fields from the preset JSON: `args` (parallel flags, model name), `slot_save_path`, `api_key`, `model_name`.
- The engine's actual slot directory is read from the trailing `slot save/restore on: <dir>` line in `<config dir>/logs/serve-8081.log`, because it can differ from the configured `slot_save_path`. The log filename is hard-coded; edit `_engine_logged_slot_dir()` or keep the configured path accurate if your launcher names it differently.
- `PRESET_CFG` maps preset names to config files under `KV_MODELS_DIR`; `KV_PRESET_FILE` (default `~/models/.model`) holds the current preset name (falls back to `qwen4` if missing). If your switching script does not write it, set the env var or change the default.
- Set `UPSTREAM_KIND=strata` and `UPSTREAM_PORT=...` explicitly to skip auto-detection.
- Presets are rejected when they have no `slot_save_path`, a model name starting with `hy4-flash`, or parallel/batch flags on an engine without the batch-slot patch.

### 3.4 GPU layouts

- Three layouts are supported: single GPU, layer split (`--layer-split`), and peer (second card caches expert weights only; the whole K/V stays on the main card).
- Peer slots match the single-GPU layout and need no patch. Single-GPU ↔ layer-split changes the layout recorded in the session file, so it needs `patches/0001-cross-topology-session-reshape.patch`, which merges the per-stage pieces on the host and re-slices them for the running layout.
- Dual-card session files are format v2 (per-stage images), an engine change from 12-20; a Strata build used with dual cards must include it.
- The proxy itself is layout-agnostic.

### 3.5 Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/v1/models` | upstream model list + slot summary |
| POST | `/v1/chat/completions` | proxy to upstream; extra fields `agent`, `thinking`, `session`, `id_slot` (batch-slot preference); header `x-kvslot-session` |
| GET | `/v1/slots` | registry: hot/warm/cold slots, sizes, hits, budgets (metadata only) |
| POST | `/v1/slots/presave` | save every hot slot (≥ `MIN_COLD_TOKENS`) into WARM now |
| POST | `/v1/slots/archive` | save every hot slot, then move all WARM slots to COLD |
| POST | `/v1/slots/evict` | save every hot slot, then evict COLD by LRU |

### 3.6 Environment variables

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

## 4. Usage

### Quick start

Requirements: Python 3.8+ (standard library only) and an engine that supports session save/restore.

1. Start the engine with its session save directory pointing at the warm directory (`slot_save_path` for Strata, `--slot-save-path` for `llama-server`).
2. Create `agents.json` (format in `examples/agents.json.example`).
3. Start the proxy:

```bash
KV_MODELS_DIR=~/models \
UPSTREAM_PORT=8081 \
UPSTREAM_KIND=strata \
python3 kvslot_proxy.py
```

4. Call it like any OpenAI endpoint (optional extra fields `agent`, `thinking`, `session`):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"your-model","agent":"default","messages":[{"role":"user","content":"hello"}]}'
```

5. Call `POST /v1/slots/archive` before stopping the engine or shutting down (`examples/stop-hook.sh`).

### Measured results

Not a benchmark — measurements on the reference machine in [Appendix A](#appendix-a-reference-setup) (2× V100 16GB, single slot, FP16 KV, Strata 0.2.31).

| What | Result |
|---|---|
| Cold prefill, ~10K tokens | ≈6.4 s |
| Restore a saved slot (10K tokens), two-card save → single-card restore (patch `0001`) | 0.71 s; whole request 1.3 s |
| Restore a saved slot (10K tokens), single-card save → two-card restore (patch `0001`) | 0.67 s; whole request 1.6 s |
| Restore ~1.4K-token slots | 0.4–0.5 s |
| Session file size, 10K tokens | ≈372 MB (≈24 KB/token) |
| 650K-token session, compaction pass, default 6 checkpoints | 10,137 tokens reused, 642,391 re-read (614 s) |
| 390K-token session, compaction pass hitting a live checkpoint | 389,532 tokens reused, 149 re-read (10 s) |
| Warm tier capacity | 40 GiB budget on a 125 GB box — dozens of long-context slots in `/dev/shm` |
| llama.cpp legacy path (CPU, 0.5B, isolated test) | cold start 2.68 s → restore 0.07 s, hot hit 0.05 s (1496 / 1497 tokens cached) |

#### Where the gain shows up

The proxy does not replace the engine's own prompt cache: with `--prompt-cache 24 --prompt-cache-spread` the engine already reuses checkpoints for up to 24 live sessions in host RAM. The measurements below separate the two cases. All numbers are from the same machine (2× V100 16GB, single slot, FP16 KV) with append-only conversation history, so prompts really share prefixes.

| Scenario | Result |
|---|---|
| Parked session, ~7.5K tokens: cold prefill → returning via warm slot | 4.4 s → 0.43 s whole request; immediate repeat (hot hit) 0.15 s |
| 28 sessions × 2 rounds, ≈4.1K tokens each — direct engine 8081 | round 1 74.6 s; round 2 96.6 s, 28/28 full prefills (working set exceeds the 24 in-memory checkpoints) |
| Same workload through proxy 8000 | round 1 85.0 s (+≈0.37 s/request switching save); round 2 18.9 s, 0/28 full prefills (cached ≈4081 of 4104 tokens); total 171.2 s → 103.9 s (1.65×), round 2 = 5.1× |
| 3 sessions × 3 rounds, ≈2.3K tokens (fits in the engine cache) | direct engine rounds 2–3: 0.24–0.37 s/request; via proxy 0.56–0.86 s/request (+≈0.3 s/request for save/restore) |

So the gain is specific, not universal: resuming a conversation that is not among the engine's live checkpoints (working set larger than `--prompt-cache`, engine/proxy restart, or a slot archived to SSD) drops from a full prefill of ~4–6 s to a restore of 0.4–0.7 s, roughly an order of magnitude. When the active set fits in the engine's own cache, the engine already serves the hit and the proxy only adds ≈0.3 s per switch.

#### Concurrency (batch slots): a negative result

True concurrency was tried as batch slots and lost to a single slot on both V100 16GB cards here:

| Setup | Single-stream decode (tok/s) | Two streams combined (tok/s) | Cold prefill (tok/s) |
|---|---:|---:|---:|
| Dual-card single slot (current) | 127–133 | — (serial) | 1358–1587 (15.6K) |
| Dual-card batch slots N=2 (`"parallel": 2`, `--batch-mtp`, `patches/0002`) | 70–78 | 97–114 | 745–796 (15.6K) |
| Single-card plan 2 (single slot, `--gpu 1`) | 89.1 | — (serial) | — |
| Single-card plan 2 + `--batch 2` (control) | 46.2 | 58.7 | 360 (15.8K cold) |

The single-card row is plan 2's config unchanged plus `--batch 2 --batch-mtp --batch-groups 1`: expert cache fell from 1947 slots to 963, 93.8% of routed entries went to CPU (`CPU experts` 20.7 ms/window of 29.5 ms), and the prompt chunk dropped from 4096 to 512; under two concurrent streams the engine log shows no 2-row batch window at all — the two requests were time-sliced (11.2 and 47.5 tok/s). On two cards the extra costs are 9–12 ms of fixed per-window overhead (commit + emit + adapt wait) not overlapped with compute, and 3.95 GiB of VRAM for the second hot slot, which cut the expert cache from 3276 to 2599 slots (CUDA0) and KV VRAM hits from 99.6–99.8% to ~80%.

Conclusion: on these two 16GB cards the second 1M hot slot costs more (3.95 GiB VRAM, 20 GB host RAM per slot) than concurrency returns; the repository therefore keeps one full-speed hot slot and swaps KV slots between conversations instead of offering concurrency acceleration. Full data: section 6 and [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md).

### Compatibility

| Item | Status |
|---|---|
| Engine | Strata 0.2.31 (engine 0.1.74), Linux, CUDA build; session save/restore is the engine's own feature |
| GPU layouts | single, layer split, peer — all tested |
| Cross-layout restore | needs `patches/0001-cross-topology-session-reshape.patch` (against 0.2.31; may need rebasing) |
| Batch (parallel) slots | experimental, secondary — correctness works, throughput was worse than single-slot in our tests; see [Secondary and experimental work](#6-secondary-and-experimental-work) |
| `llama-server` | legacy path: one hot slot + save/restore via `--slot-save-path` + cold LRU; no WARM tier; secondary |
| Host OS | Linux; warm tier defaults to `/dev/shm`, memory guard reads `/proc/meminfo`; on macOS/Windows point the warm directory at a normal folder and lose the memory guard (untested) |

## 5. Limitations

- The three-tier logic (WARM/COLD tiers, archive, similarity matching) runs only with Strata; the `llama-server` path is a simpler single-hot-slot + cold LRU implementation.
- Reuse is checkpoint-based: a matched slot may reuse nothing if its single checkpoint is past the divergence point; live-session reuse depends on the checkpoints still held (`--prompt-cache`, `--prompt-cache-spread`). Saving multiple checkpoints per slot is not implemented.
- Cross-layout restore needs patch `0001`; stock Strata does not have it. Not submitted upstream.
- One hot slot by default: requests are serial; other conversations wait as slots. Batch slots (`patches/0002`) exist as an experiment only.
- Tested on one machine only; not production software.

## 6. Secondary and experimental work

### Batch (parallel) slots — experimental, not default (2026-12-21)

We tried `"parallel": 2` on two V100 16GB cards (`--batch-mtp --batch-groups 1`) with one hot session per slot (`patches/0002`, `id_slot`). Correctness worked: two 300-token generations ran at once in 6.9 s total, a third request queued ≈5.5 s, an evicted slot saved to warm (≈0.4 s) and restored with `cache_n 914` (162 ms prefill), and slot files stayed interchangeable with the single-slot layout. Throughput did not meet expectations: single-request decode ≈70–78 tok/s (vs ≈127–133 single-slot), two concurrent requests ≈97–114 tok/s total, cold 15.6K prefill ≈745–796 tok/s (vs ≈1358–1587), host RAM +~48 GB. A single-card control (plan 2's config unchanged plus `--batch 2 --batch-mtp --batch-groups 1`) separated the causes: single-stream decode 46.2 (vs 89.1), 15.8K cold prefill 360 (vs 2751 dual-card single slot), two concurrent streams 58.7 combined, expert cache 1947 → 963 slots, 93.8% of routed entries to CPU, prompt chunk 4096 → 512. Together with the dual-card logs, the dominant terms are the second hot slot's VRAM/host-RAM cost squeezing the expert cache and prefill buffers, plus 9–12 ms/window of fixed overhead in the batch path's single-stream baseline; the patch and proxy are not in the decode path. The proxy keeps per-slot save/restore support, but the default remains a single slot. Full numbers: [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md).

### llama.cpp legacy path (2026-12-21)

Tested with an off-the-shelf `llama-server` (CPU, 0.5B model, isolated ports 18000/18081 and a scratch directory): switching agent saved the slot (≈18 MB / 1498 tokens); switching back restored it in 0.07 s with 1496 tokens cached (cold start 2.68 s); the same agent again was a hot hit in 0.05 s. Slots land directly in `--slot-save-path`; there is no `/dev/shm` warm tier and no archive step.

## 7. Patches, license, credits

- `patches/0001-cross-topology-session-reshape.patch`: single-GPU ↔ two-GPU layer-split session reshape. Modifies Strata's own code (MIT; see `LICENSE-Strata` and `patches/NOTICE.md`).
- `patches/0002-batch-slot-session.patch`: experimental per-batch-slot session save/restore (`SAVE <slot> <path>`, `RESTORE <slot> <path>`, `/slots/<n>?action=save|restore`, optional `id_slot`). Kept for reproduction and tuning; not a recommended setting.
- Apply patches with `git apply -p1` (or `patch -p1`) inside a Strata 0.2.31 source tree.
- This repository: MIT (`LICENSE`).
- Engine: [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Ideas from LMCache, SGLang HiCache, and llama.cpp's `--cache-ram` and slot save/restore informed the design.

## Appendix A. Reference setup

### A.1 Machine, engine and current architecture

| Item | Value |
|---|---|
| CPU / RAM | Intel Xeon E5-2686 v4 (18 cores / 36 threads); 125 GB; `/dev/shm` 63 GB |
| GPUs | 2× Tesla V100-SXM2-16GB, driver 580.196.07; NVLink reported inactive (layer split runs over PCIe) |
| OS / CUDA | Ubuntu 24.04.5 LTS, kernel 6.8.0-155; nvcc 12.0 |
| Engine | Strata 0.2.31 (engine 0.1.74), arch `qwen4exp_q4_lite` |
| Current architecture | one hot session in VRAM; `kvslot-proxy` three-tier slots (HOT VRAM / WARM `/dev/shm/kvslots` / COLD `~/models/slots-ssd`); engine `--prompt-cache 24 --prompt-cache-spread` |
| Model (current) | Qwen4-35B-A3B UD-Q8, model id `qwen4-35b-a3b-ud-q8` (trunk40 q8 + PLE q8 + expert-profile + MTP runtime) |
| Engine flags (current) | `--max-context 1048576 --kv fp16 --kv-resident 20480 --prefill 2048 --prefill-pipe 1024 --pipeline-windows 2 --spec 4 --prompt-cache 24 --prompt-cache-spread --conversation-cache-mib 32000 --expert-cache auto --vram-reserve-mib 300 --ple-io ram --layer-split auto --vision` |
| Proxy flags | `UPSTREAM_PORT=8081`, `MIN_COLD_TOKENS=512`, WARM budget 40 GiB (reserve 8 GiB), idle save 120 s |

### A.2 Presets and measured speed

Local figures: 7.2K-token prompt (random nonce), thinking on, 200 output tokens, temperature 0, 2 warm + 5 runs, median. Client figures (client chapter): 11,000-character real chapter over the network, 5 runs, median.

| Preset | Model / KV | Layout and key flags | Decode tok/s | Prefill tok/s | Notes |
|---|---|---|---:|---:|---|
| Plan 1 `qwen4` (current) | Qwen4-35B-A3B UD-Q8, 1M FP16 KV | 2 cards, layer split auto [0,1]; `--prefill 2048 --pipeline-windows 2 --prefill-pipe 1024 --kv-resident 20480 --spec 4` | **163.0** | **1528.5** | client chapter 123.8 / 1651.4; draft accept 64.1%; hard-16 quality 15/16 |
| Plan 2 `qwen4-single` | same | 1 card `--gpu 1` (x16) | **89.1** | **1106.1** | client 74.6 / 1205.6; 64.8% |
| Plan 3 `qwen38` | Qwen3.8-Flash-Next IQ4_XS, 256K FP16 KV | 2 cards, peer [1,0]; `--prefill 8192` | **63.5** | **1600.7** | client 61.1 / 1663.3; 68.9%; 16/16 |
| Plan 4 `qwen38-single` | same | 1 card `--gpu 1` (x16), no peer | **46.5** | **1311.3** | client 44.9 / 1418.3; 64.4% |
| Q4 single (earlier, 12-15/18) | Qwen4-35B-A3B AD-Q4_K_M (q4_lite), 512K int8 KV | 1 card `--gpu 1`; `--prefill 4096 --kv-resident 20480 --spec 4` | **145.9** | **2477.9** | official bench (32K ctx): chat 135.7 / agent 152.0; 4K 2435, 16K 2771; draft 57.0% |
| Q4 dual (earlier, 12-18) | same | 2 cards, layer split; `--kv int8 --spec 4` | **155.8–164.3** | **2835–3202** | 1 warm + 3 runs; peer mode 128.2 / 2470.3 |

The two Q4 rows were measured earlier with a shorter harness (1 warm + 3 runs, 7.9K prompt) and different context settings (512K / 1M), so read them as the same ballpark rather than exact peers of the four presets: Q4 matches Q8 on decode and is faster on prefill (int8 KV, smaller pack, `--prefill 4096`).

### A.3 How the latency rows were measured

| Item | Value |
|---|---|
| Workload | append-only history (assistant reply + new user turn each round), so prompts really share a prefix |
| Request | `chat_template_kwargs.enable_thinking=false`, temperature 0, `max_tokens` 16, non-streaming; wall clock measured at the client |
| Isolation | baseline and proxy use different prompt prefix tags, so engine-side in-memory checkpoints do not leak between the two runs |
| Slot file sizes | 4.1K tokens → 230,818,728 B; 18.2K tokens → 367,682,112 B |

### A.4 Batch-slot controls (same machine, model and measurement)

| Setup | Single-stream decode (tok/s) | Two streams combined (tok/s) | Cold prefill (tok/s) | Expert cache | Notes |
|---|---:|---:|---:|---|---|
| Dual-card single slot (current `qwen4`) | 163.0 (7.2K bench) | — (serial) | 1528.5 (7.2K) / 2751 (15.6K) | 3276 / 10.20 GiB | production config |
| Dual-card batch slots `"parallel": 2` | 70–78 | 97–114 | 745–796 (15.6K) | 2599 (CUDA0) / 8.09 GiB | `patches/0002`; host RAM +48 GB |
| Single-card plan 2 `qwen4-single` | 89.1 | — (serial) | 1106.1 (7.2K) | 1947 / 6.06 GiB | `--gpu 1` |
| Single-card batch slots (plan 2 + `--batch 2`) | 46.2 (runs 46.2/46.2/45.7) | 58.7 (11.2 + 47.5) | 304.2 (7.2K) / 360 (15.8K cold) | 963 / 3.00 GiB | control; chunk 4096 → 512, 93.8% routed to CPU |
