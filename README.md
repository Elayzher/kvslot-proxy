# kvslot-proxy

An OpenAI-compatible proxy in front of a local `llama-server` / [Strata](https://github.com/Niko1221/Strata)
engine that keeps KV cache slots alive across requests, agents, model switches and restarts:
**hot** in GPU memory, **warm** in RAM (`/dev/shm`), **cold** on SSD.

> **Honest status first.** This is a hobby project. I am not a programmer; I described what I
> wanted and an AI assistant wrote the code with me, through a lot of trial and error. The
> README and code will be rough in places. It was tested on exactly one machine: a home server
> (Ubuntu, two V100 32GB GPUs, an old X99 board, 125 GB RAM) running Strata 0.2.31. Nothing
> here is production-ready.

## The problem it tries to solve

When a local model serves several conversations / agents one at a time, every switch throws
away the KV cache and the next request has to prefill the same prompt again. On my machine a
10K-token prompt takes about 6 seconds to prefill; restoring a saved slot takes about 0.7 seconds.
The engine (llama.cpp / Strata) can save and restore slots, but nothing decided *when* to save,
*which* slot a new prompt matched, or *where* slots should live.

This proxy adds that missing layer:

- **HOT** — the engine's live session in GPU memory (one slot, requests are handled serially).
- **WARM** — session files in `/dev/shm` (RAM). Slots stay here. They survive engine or proxy
  restarts, and are lost on reboot.
- **COLD** — session files on SSD. Survives reboot. Protected by a size budget, a slot count
  and a TTL.

What it does on its own:

| Situation | What happens |
|---|---|
| A request arrives | Exact match on `model fingerprint + stable prefix`; otherwise the best warm/cold slot with ≥65% longest-common-prefix similarity is restored, and the engine only prefills the tail. |
| The hot session is idle for 120 s | It is saved into WARM automatically. |
| The service stops / the machine shuts down | One call to `POST /v1/slots/archive` saves the hot slot and moves all warm slots to COLD. **Nothing is written to the SSD during normal running** — warm slots stay in RAM, so the SSD is not worn down. |
| The warm RAM budget is exceeded | Least-recently-used warm slots move to COLD. |
| You switch model / preset | Slots are kept per model fingerprint, so the other model's cache never gets mixed in. |

## Quick start

Requirements: Python 3.8+ (standard library only), an engine that supports session save/restore.
For the tier logic: Strata (see "Scope" below for llama.cpp).

1. Start your engine with its session save directory pointing at the warm directory
   (for Strata, `slot_save_path` in its config; for llama.cpp, `--slot-save-path`).
2. Create `agents.json` (see `examples/agents.json.example`). An `agent` is just a name with a
   system prompt; it is what the proxy keys slots on when no explicit session id is given.
3. Start the proxy:

```bash
KV_MODELS_DIR=~/models \
UPSTREAM_PORT=8081 \
UPSTREAM_KIND=strata \
python3 kvslot_proxy.py
```

4. Call it like any OpenAI endpoint, with two optional extra fields:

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
| POST | `/v1/chat/completions` | proxy to upstream; accepts extra fields `agent`, `thinking`; or header `x-kvslot-session` / body `session` |
| GET | `/v1/slots` | registry: hot / warm / cold slots, sizes, hits, budgets |
| POST | `/v1/slots/presave` | save the hot slot into WARM now |
| POST | `/v1/slots/archive` | save hot slot, then move all WARM slots to COLD (for stop / shutdown) |
| POST | `/v1/slots/evict` | save hot slot, then evict COLD by LRU |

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

Preset names and their config paths live in `PRESET_CFG` near the top of the "strata smart KV
tiers" section; edit them to match your setup.

## Numbers from my machine

Not a benchmark — just what I measured on the machine described above (Strata, FP16 KV, no
quantised KV). Prompt ~10K tokens:

| Case | Result |
|---|---|
| Cold prefill (no cache) | about 6.4 s |
| Restore saved slot, two-card → single-card | restore 0.71 s, whole request 1.3 s |
| Restore saved slot, single-card → two-card | restore 0.67 s, whole request 1.6 s |
| ~1.4K-token prompts | restore 0.4–0.5 s |
| Session file size for 10K tokens | about 372 MB |

## Scope — what works and what does not

- **The three-tier logic (WARM / COLD / archive / similarity matching) currently runs only when
  the upstream is Strata.** With `llama-server` the proxy falls back to a simpler path: one hot
  slot plus manual save/restore through llama.cpp's `/slots/:id?action=save|restore|erase`,
  with a cold LRU. I would like to bring the tiers to llama.cpp too; it is not done yet.
- **One hot slot, serial requests.** It is built for one person (or one agent harness) talking
  to one model at a time.
- **Cross-layout reuse** (a session saved on one card layout restored on another) needs the
  engine patch in `patches/`; stock Strata does not have it yet. I have not submitted it
  upstream; if an issue or PR is opened, the link will be added here.
- **Strata only, Linux, CUDA build.** The patch base is Strata 0.2.31 (engine 0.1.74).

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
