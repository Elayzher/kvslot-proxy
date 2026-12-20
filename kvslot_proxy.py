#!/usr/bin/env python3
"""kvslot proxy — OpenAI-compatible front for llama-server / strata with named agent KV slots.

Core idea: one hot slot in VRAM, warm/cold tiers on disk, slot key = model fingerprint x stable
prefix, restore skips prefill, single hot slot shared by sequential agents.

Strata smart KV tiers (2026-12-20):
  HOT  = the engine's live session in VRAM (one slot, serial).
  WARM = session files in /dev/shm/kvslots (RAM backed, survives engine/proxy restarts,
         lost on reboot).  Preferred tier and where slots normally stay; hot is saved here first.
  COLD = session files in ~/models/slots-ssd (SSD, survives reboot, LRU + TTL + disk budget).
  - SSD policy: a warm slot is NOT demoted for being idle (KV_WARM_IDLE_DEMOTE_SEC=0).  The SSD
    is written once on a service stop / host shutdown (POST /v1/slots/archive, called by
    the stop hook) or when the warm RAM budget is genuinely exceeded.
  - idle auto-save: a hot session idle for KV_IDLE_SAVE_SEC is saved on its own (into warm).
  - preset switch: the service wrapper archives (save hot + move warm to cold) before stopping the engine.
  - model/preset identity: slots are kept per model fingerprint; switching model keeps them
    (warm stays in RAM until the stop-time archive) until they are reused or cleaned up.
  - matching: exact key first, then longest-common-prefix similarity (>= KV_MATCH_RATIO) over
    warm+cold snapshots of the same model; only the divergent tail is prefilled by the engine.
  - replacement: when a newly saved slot shares >= KV_MATCH_RATIO of an older, no-longer slot
    and is at least as long, the old slot is dropped (superseded).
  - engine limit: Strata refuses session SAVE/RESTORE under --batch (and the hy4-flash model).
    Single-card, layer-split dual-card (plan 1) and peer dual-card (plan 3, its second GPU only
    caches expert weights so the K/V is all on the main card) all persist KV.  A session file
    saved on one card layout is re-carved in the engine on RESTORE for the other layout
    (single <-> layer split), so the same slot is reused across plan 1/2 and plan 3/4.

Endpoints
  GET  /health
  GET  /v1/models                    upstream list + slot summary
  POST /v1/chat/completions          accepts extra fields: "agent", "thinking"
  GET  /v1/slots                     slot registry (hot/warm/cold, sizes, hits, limits)
  POST /v1/slots/presave             save the hot slot now (into warm)
  POST /v1/slots/archive             save the hot slot, then move all warm slots to cold (on stop)
  POST /v1/slots/evict               force save of the hot slot, then evict cold LRU
"""

import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST = os.environ.get("UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("UPSTREAM_PORT", "8080"))
UPSTREAM_KIND = os.environ.get("UPSTREAM_KIND", "auto").lower()   # auto|llama|strata
LISTEN_HOST = os.environ.get("LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8000"))
SLOT_DIR = os.environ.get("SLOT_DIR", os.path.expanduser("~/models/slots"))
AGENTS_FILE = os.environ.get("AGENTS_FILE", os.path.expanduser("~/models/kvslot/agents.json"))
MODEL_KEY_EXTRA = os.environ.get("MODEL_KEY_EXTRA", "ctx=16384;kv=q8_0")
MIN_COLD_TOKENS = int(os.environ.get("MIN_COLD_TOKENS", "512"))
MAX_COLD_BYTES = int(os.environ.get("MAX_COLD_BYTES", str(24 * 1024**3)))
MAX_COLD_SLOTS = int(os.environ.get("MAX_COLD_SLOTS", "16"))
THINKING_MAP = {"off": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}
LOG = os.path.expanduser(os.environ.get("PROXY_LOG", "~/models/kvslot/proxy.log"))

_lock = threading.Lock()       # serializes engine slot ops + chat requests (heavy engine IO)
_mlock = threading.RLock()     # protects metadata for fast reads (/v1/slots never blocks on IO)

_state = {
    "current_agent": None,     # agent whose prefix currently sits in the hot slot
    "current_key": None,
    "current_tokens": 0,
    "model_id": None,
    "cold": {},                # key -> {file, bytes, tokens, agent, last_used, hits}
    "stats": {"requests": 0, "restores": 0, "saves": 0, "cold_starts": 0,
              "restore_fail": 0, "evictions": 0, "restore_poor": 0,
              # strata tier manager extras
              "warm_saves": 0, "cold_saves": 0, "demotions": 0, "promotions": 0,
              "superseded": 0, "match_hits": 0, "idle_saves": 0,
              "skipped_superset": 0, "unsupported": 0},
    "kind": None,          # llama | strata
    "agent_cache": {},     # strata: agent -> {prompt_n, cache_n, hits, last}
}


def log(msg, **kw):
    rec = {"ts": time.strftime("%F %T"), "msg": msg}
    rec.update(kw)
    line = json.dumps(rec, ensure_ascii=False)
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def load_agents():
    with open(AGENTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def agent_prefix(agents, name):
    a = agents.get(name)
    if not a:
        return None
    return a.get("system", "")


def slot_key(model_id, agent, prefix):
    raw = "|".join([model_id or "", agent, MODEL_KEY_EXTRA, prefix])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def upstream(method, path, body=None, timeout=600, stream=False, auth=None):
    conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=timeout)
    headers = {"content-type": "application/json"}
    if auth:
        headers["authorization"] = auth
    data = json.dumps(body).encode("utf-8") if body is not None else None
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    if stream:
        return conn, resp
    payload = resp.read()
    conn.close()
    return resp.status, payload


def detect_kind():
    """判定上游是 llama.cpp（有 /slots 槽原语）还是 Strata（只有会话/前缀缓存）。"""
    if UPSTREAM_KIND in ("llama", "strata"):
        return UPSTREAM_KIND
    try:
        status, payload = upstream("GET", "/health", timeout=5)
        body = json.loads(payload or b"{}")
        if isinstance(body, dict) and body.get("service") == "strata":
            return "strata"
    except Exception:
        pass
    return "llama"


def slot_action(slot_id, action, filename, timeout=180, auth=None):
    try:
        status, payload = upstream("POST", f"/slots/{slot_id}?action={action}",
                                   {"filename": filename}, timeout=timeout, auth=auth)
        body = json.loads(payload or b"{}")
    except Exception as e:  # network / timeout / bad json
        return {"ok": False, "error": repr(e)}
    ok = status == 200 and isinstance(body, dict) and (
        body.get("success") is True or "n_saved" in body or "n_restored" in body)
    return {"ok": ok, "status": status, "body": body}


def slots_list(auth=None):
    try:
        status, payload = upstream("GET", "/slots", timeout=10, auth=auth)
        if status != 200:
            return []
        data = json.loads(payload)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def hot_tokens(auth=None):
    for s in slots_list(auth):
        if s.get("id", -1) != 0:
            continue
        return int(s.get("n_prompt_tokens") or s.get("n_past") or 0)
    return 0


def evict_cold_locked():
    cold = _state["cold"]
    total = sum(v["bytes"] for v in cold.values())
    if len(cold) <= MAX_COLD_SLOTS and total <= MAX_COLD_BYTES:
        return
    for key, meta in sorted(list(cold.items()), key=lambda kv: kv[1]["last_used"]):
        if len(cold) <= MAX_COLD_SLOTS and total <= MAX_COLD_BYTES:
            break
        if key == _state["current_key"]:
            continue
        try:
            os.remove(meta["file"])
        except OSError:
            pass
        total -= meta["bytes"]
        cold.pop(key, None)
        _state["stats"]["evictions"] += 1
        log("evict_cold", key=key, agent=meta["agent"], bytes=meta["bytes"])


def save_hot_locked(agents):
    """Persist the hot slot before switching away. Returns (ok, detail)."""
    key = _state["current_key"]
    agent = _state["current_agent"]
    if not key:
        return True, "no hot slot"
    tokens = hot_tokens()
    _state["current_tokens"] = tokens
    if tokens < MIN_COLD_TOKENS:
        log("skip_save", agent=agent, tokens=tokens, why="below MIN_COLD_TOKENS")
        return True, f"skip (tokens {tokens} < {MIN_COLD_TOKENS})"
    fname = f"slot-{key}.bin"
    os.makedirs(SLOT_DIR, exist_ok=True)
    res = slot_action(0, "save", fname)
    if not res["ok"]:
        log("save_fail", agent=agent, key=key, res=str(res)[:300])
        return False, str(res)[:200]
    body = res["body"]
    path = os.path.join(SLOT_DIR, fname)
    size = os.path.getsize(path) if os.path.exists(path) else 0
    _state["cold"][key] = {"file": path, "bytes": size,
                           "tokens": int(body.get("n_saved") or tokens),
                           "agent": agent, "last_used": time.time(), "hits": 0}
    _state["stats"]["saves"] += 1
    log("save_ok", agent=agent, key=key, bytes=size,
        tokens=body.get("n_saved"), timings=body.get("timings"))
    evict_cold_locked()
    return True, f"saved {size} bytes"


def restore_locked(key):
    meta = _state["cold"].get(key)
    if not meta:
        return False, "not in cold registry"
    if not os.path.exists(meta["file"]):
        _state["cold"].pop(key, None)
        return False, "cold file missing"
    res = slot_action(0, "restore", os.path.basename(meta["file"]))
    if not res["ok"]:
        _state["stats"]["restore_fail"] += 1
        log("restore_fail", key=key, agent=meta["agent"], res=str(res)[:300])
        return False, str(res)[:200]
    body = res["body"]
    _state["stats"]["restores"] += 1
    meta["last_used"] = time.time()
    meta["hits"] += 1
    _state["current_key"] = key
    _state["current_agent"] = meta["agent"]
    log("restore_ok", agent=meta["agent"], key=key, tokens=body.get("n_restored"),
        bytes=body.get("n_read"), timings=body.get("timings"))
    return True, f"restored {body.get('n_restored')} tokens"


def prepare_agent(agent, thinking, model_id):
    """Make the hot slot hold `agent`'s prefix. Returns (ok, note)."""
    agents = load_agents()
    prefix = agent_prefix(agents, agent)
    if prefix is None:
        return False, f"unknown agent: {agent}"
    key = slot_key(model_id, agent, prefix)
    if _state.get("kind") == "strata":
        # Strata 没有 /slots 原语：不 save/restore，只做 agent 记账；
        # 前缀复用交给 Strata 自己的 conversation cache（响应里带 cache_n）。
        with _lock:
            _state["model_id"] = model_id
            _state["current_agent"] = agent
            _state["current_key"] = key
            _state["agent_cache"].setdefault(agent, {"prompt_n": 0, "cache_n": 0, "hits": 0})
        return True, "strata prefix-cache (KV slot save/restore unsupported)"
    with _lock:
        _state["model_id"] = model_id
        if _state["current_key"] == key:
            meta = _state["cold"].get(key)
            if meta:
                meta["last_used"] = time.time()
                meta["hits"] += 1
            return True, "hot hit"
        if _state["current_key"]:
            save_hot_locked(agents)
        if key in _state["cold"]:
            ok, note = restore_locked(key)
            if ok:
                return True, note
        # cold start: forget the hot slot, the server will prefill the new prefix
        _state["current_key"] = key
        _state["current_agent"] = agent
        _state["stats"]["cold_starts"] += 1
        note = "cold start (no usable slot)"
        if _state["cold"].get(key) is None:
            log("cold_start", agent=agent, key=key)
        return True, note


# ---------------- strata smart KV tiers (hot VRAM / warm RAM / cold SSD) ----------------
# key  = sha16(modelFp | stable prefix); stable prefix = system + first user message,
#        or an explicit request body "session"/"conversation_id" or header x-kvslot-session.
# Each stored slot keeps: file (session file), snapshot text (the prompt it represents),
# tokens, bytes, fp, tier, last_used, hits.  All engine session IO happens under _lock;
# /v1/slots only touches metadata under _mlock so status never blocks behind a request.
MODELS_DIR = os.path.expanduser(os.environ.get("KV_MODELS_DIR", "~/models"))
PRESET_FILE = os.environ.get("KV_PRESET_FILE", os.path.join(MODELS_DIR, ".model"))
PRESET_CFG = {
    "qwen4": "strata-qwen4/strata.json",
    "qwen4-dual": "strata-qwen4/strata.json",
    "qwen4-single": "strata-qwen4/strata-single-x16.json",
    "qwen38": "strata-qwen38-dual-fp16.json",
    "qwen38-dual": "strata-qwen38-dual-fp16.json",
    "qwen38-single": "strata-qwen38-single-x16.json",
}
SHM_DIR = os.environ.get("KV_SHM_DIR", "/dev/shm/kvslots")
COLD_DIR = os.environ.get("KV_COLD_DIR", os.path.join(MODELS_DIR, "slots-ssd"))
REG_FILE = os.environ.get("KV_REGISTRY", os.path.join(MODELS_DIR, "kvslot", "strata-registry.json"))
SNAP_DIR = os.environ.get("KV_SNAP_DIR", os.path.join(MODELS_DIR, "kvslot", "snaps"))
IDLE_SAVE_SEC = float(os.environ.get("KV_IDLE_SAVE_SEC", "120"))
# 0 (default) = never demote a warm slot to the SSD tier just because it sits idle: warm slots live in RAM
# (/dev/shm tmpfs) for the whole run.  The SSD is written once before a service stop / host shutdown
# (POST /v1/slots/archive) and only otherwise when the RAM budget is genuinely exceeded.
WARM_IDLE_DEMOTE_SEC = float(os.environ.get("KV_WARM_IDLE_DEMOTE_SEC", "0"))
# RAM budget for warm slots: min(this, MemAvailable - reserve).  125 GB box, 63 GB tmpfs: 40 GiB leaves room for
# the engine and the rest of the system and keeps typical multi-slot working sets in RAM.
WARM_MAX_BYTES = int(os.environ.get("KV_WARM_MAX_BYTES", str(40 * 1024**3)))
WARM_RESERVE_BYTES = int(os.environ.get("KV_WARM_RESERVE_BYTES", str(8 * 1024**3)))
COLD_MAX_BYTES = int(os.environ.get("KV_COLD_MAX_BYTES", str(60 * 1024**3)))
COLD_MAX_SLOTS = int(os.environ.get("KV_COLD_MAX_SLOTS", "16"))
COLD_TTL_SEC = float(os.environ.get("KV_COLD_TTL_SEC", str(7 * 86400)))
COLD_DISK_RESERVE = int(os.environ.get("KV_COLD_DISK_RESERVE", str(40 * 1024**3)))
MATCH_RATIO = float(os.environ.get("KV_MATCH_RATIO", "0.65"))
MIN_MATCH_CHARS = int(os.environ.get("KV_MIN_MATCH_CHARS", "512"))
MAINT_TICK = float(os.environ.get("KV_MAINT_TICK", "10"))


def _empty_hot():
    return {"key": None, "agent": None, "tokens": 0, "saved_tokens": 0,
            "last_used": 0.0, "snap": "", "prompt_tokens": 0,
            "matched": None, "ratio": 0.0, "tier": None}


STRATA = {
    "fp": None,
    "preset": None,
    "capable": False,
    "why": "",
    "engine_slot_dir": None,
    "hot": _empty_hot(),
    "warm": {},
    "cold": {},
}
_SNAP_CACHE = OrderedDict()
_SNAP_CACHE_MAX = 6
_eng_cache = {"at": 0.0, "sig": None, "state": None}
_fp_cache = {"at": 0.0, "fp": None}
_KV_NAME_RE = re.compile(r"^kvslot-([0-9a-f]{16})\.bin$")


def _sha16(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def model_fp():
    """Upstream model fingerprint (model|family|max_context), cached 5s."""
    now = time.time()
    if _fp_cache.get("fp") and now - _fp_cache.get("at", 0.0) < 5.0:
        return _fp_cache["fp"]
    try:
        status, payload = upstream("GET", "/health", timeout=5)
        b = json.loads(payload or b"{}")
        fp = "|".join([str(b.get("model") or ""), str(b.get("family") or ""),
                       str(b.get("max_context") or "")])
    except Exception:
        return _fp_cache.get("fp")
    _fp_cache.update(at=now, fp=fp)
    return fp


def _read_preset_name():
    try:
        with open(PRESET_FILE, encoding="utf-8") as f:
            name = f.read().strip()
    except OSError:
        name = ""
    return name or "qwen4"


_SLOT_LOG_RE = re.compile(r"slot save/restore on:\s*(\S+)")


def _engine_logged_slot_dir(cfg_path):
    """The running engine prints its real slot_save_path at startup into <cfg dir>/logs/serve-8081.log.
    That path can differ from the preset file while the file was edited without restarting."""
    if not cfg_path:
        return None
    log_path = os.path.join(os.path.dirname(cfg_path), "logs", "serve-8081.log")
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 512 * 1024))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    last = None
    for m in _SLOT_LOG_RE.finditer(tail):
        last = m.group(1)
    if last and os.path.isdir(last):
        return os.path.normpath(last)
    return None


def engine_state():
    """Current preset: name, cfg path, slot_save_path, session-file capability, api_key."""
    name = _read_preset_name()
    rel = PRESET_CFG.get(name)
    cfg_path = os.path.join(MODELS_DIR, rel) if rel else None
    try:
        mtime = os.path.getmtime(cfg_path) if cfg_path and os.path.exists(cfg_path) else 0
    except OSError:
        mtime = 0
    sig = (name, cfg_path, mtime)
    now = time.time()
    if _eng_cache.get("sig") == sig and now - _eng_cache.get("at", 0.0) < 3.0:
        return _eng_cache["state"]
    st = {"preset": name, "cfg": cfg_path, "slot_dir": None, "slot_dir_cfg": None,
          "capable": False, "why": "preset config not found", "api_key": None,
          "model_name": None}
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        args = [str(a) for a in (cfg.get("args") or [])]
        gpu = cfg.get("gpu")
        slot = cfg.get("slot_save_path")
        reasons = []
        # layer-split dual-card presets (gpu: [0,1] + layer_split auto) are supported by session files since the
        # 2026-12-20 engine patch (format v2 stage images); --peer-device (its GPU only caches expert weights,
        # the whole KV stays on the main card) is supported since the 12-20 peer rebuild.  parallel/batch still not.
        if any(a in ("--batch", "--parallel", "--slots") for a in args):
            reasons.append("parallel/batch")
        if not slot:
            reasons.append("no slot_save_path")
        if str(cfg.get("model_name") or "").startswith("hy4-flash"):
            reasons.append("hy4-flash")
        cfg_slot = os.path.expanduser(slot) if slot else None
        actual = _engine_logged_slot_dir(cfg_path)
        st = {"preset": name, "cfg": cfg_path,
              "slot_dir": actual or cfg_slot,
              "slot_dir_cfg": cfg_slot,
              "capable": not reasons,
              "why": ("; ".join(reasons) if reasons else "session files ok"),
              "api_key": cfg.get("api_key"), "model_name": cfg.get("model_name")}
    except Exception as e:
        st["why"] = "cfg error: %r" % (e,)
    _eng_cache.update(at=now, sig=sig, state=st)
    return st


def engine_auth(explicit=None):
    if explicit:
        return explicit
    k = str(engine_state().get("api_key") or "").strip()
    return ("Bearer " + k) if k else None


def _meminfo():
    out = {}
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                k = line.split(":", 1)[0]
                if k in ("MemAvailable", "MemTotal", "MemFree"):
                    try:
                        out[k] = int(line.split()[1]) * 1024
                    except (IndexError, ValueError):
                        pass
    except OSError:
        pass
    return out


def mem_available():
    return _meminfo().get("MemAvailable")


def _statvfs_free(path):
    if not path:
        return None
    p = path
    while p and not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    try:
        return shutil.disk_usage(p).free
    except OSError:
        pass
    try:
        st = os.statvfs(p)
        return st.f_bavail * st.f_frsize
    except (OSError, AttributeError):
        return None


def warm_budget():
    avail = mem_available()
    if avail is None:
        return WARM_MAX_BYTES
    return max(0, min(WARM_MAX_BYTES, avail - WARM_RESERVE_BYTES))


def cold_budget():
    free = _statvfs_free(COLD_DIR)
    if free is None:
        return COLD_MAX_BYTES
    return max(0, min(COLD_MAX_BYTES, free - COLD_DISK_RESERVE))


def _content_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(str(p.get("text") or "") for p in c
                         if isinstance(p, dict) and p.get("type") == "text")
    return ""


def stable_prefix(messages):
    parts = []
    for m in messages or []:
        parts.append(str(m.get("role") or ""))
        parts.append(_content_text(m.get("content")))
        if m.get("role") == "user":
            break
    return "\n".join(parts)


def strata_key(fp, messages, session_hint=None):
    if session_hint:
        return _sha16("S|%s|%s" % (fp, session_hint))
    return _sha16("P|%s|%s" % (fp, stable_prefix(messages)))


def prompt_text(messages):
    parts = []
    for m in messages or []:
        parts.append(str(m.get("role") or ""))
        parts.append(_content_text(m.get("content")))
    return "\n".join(parts)


def lcp_chars(a, b):
    """Longest common prefix length in characters (binary search over slices)."""
    if not a or not b or a[0] != b[0]:
        return 0
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _snap_path(key):
    return os.path.join(SNAP_DIR, key + ".txt.gz")


def _snap_cache_put_locked(key, txt):
    _SNAP_CACHE[key] = txt
    _SNAP_CACHE.move_to_end(key)
    while len(_SNAP_CACHE) > _SNAP_CACHE_MAX:
        _SNAP_CACHE.popitem(last=False)


def _write_snap(key, text):
    try:
        os.makedirs(SNAP_DIR, exist_ok=True)
        tmp = _snap_path(key) + ".part"
        with gzip.open(tmp, "wb", compresslevel=1) as f:
            f.write(text.encode("utf-8", "replace"))
        os.replace(tmp, _snap_path(key))
        with _mlock:
            _snap_cache_put_locked(key, text)
    except OSError as e:
        log("strata_snap_write_fail", key=key, err=repr(e))


def _snap_read(key):
    with _mlock:
        if key in _SNAP_CACHE:
            _SNAP_CACHE.move_to_end(key)
            return _SNAP_CACHE[key]
    txt = ""
    try:
        with gzip.open(_snap_path(key), "rb") as f:
            txt = f.read().decode("utf-8", "replace")
    except OSError:
        txt = ""
    with _mlock:
        if txt:
            _snap_cache_put_locked(key, txt)
    return txt


def _move_file(src, dst):
    """Move a (large) session file across filesystems, replacing dst atomically-ish."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    tmp = dst + ".part"
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        os.remove(src)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def _persist_registry():
    """Write the slot registry. Caller holds _lock, must NOT hold _mlock."""
    with _mlock:
        entries = {}
        for tier in ("warm", "cold"):
            for k, v in STRATA[tier].items():
                m = dict(v)
                m["tier"] = tier
                entries[k] = m
        payload = {"version": 1, "saved_at": time.time(), "entries": entries}
    try:
        os.makedirs(os.path.dirname(REG_FILE), exist_ok=True)
        tmp = REG_FILE + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        os.replace(tmp, REG_FILE)
    except OSError as e:
        log("strata_registry_write_fail", err=repr(e))


def _load_registry():
    try:
        with open(REG_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return 0
    n = 0
    with _mlock:
        for k, m in (data.get("entries") or {}).items():
            if not isinstance(m, dict):
                continue
            tier = m.get("tier") or "warm"
            fname = m.get("file") or ("kvslot-%s.bin" % k)
            d = SHM_DIR if tier == "warm" else COLD_DIR
            path = os.path.join(d, fname)
            if not os.path.exists(path):
                other = COLD_DIR if tier == "warm" else SHM_DIR
                alt = os.path.join(other, fname)
                if os.path.exists(alt):
                    tier = "cold" if d == SHM_DIR else "warm"
                    path = alt
                else:
                    continue
            m = dict(m)
            m.update(key=k, file=fname, tier=tier)
            m.setdefault("hits", 0)
            m.setdefault("created", time.time())
            m.setdefault("last_used", 0.0)
            m.setdefault("tokens", 0)
            try:
                m["bytes"] = os.path.getsize(path)
            except OSError:
                m.setdefault("bytes", 0)
            STRATA[tier][k] = m
            n += 1
    return n


def _adopt_orphans():
    """Register kvslot-<key>.bin files present in slot dirs but missing from the registry.
    Caller holds _lock."""
    st = engine_state()
    dirs = []
    for d in (st.get("slot_dir"), SHM_DIR, COLD_DIR):
        if d and d not in dirs:
            dirs.append(d)
    fp = model_fp() or "unknown"
    with _mlock:
        known = set(STRATA["warm"]) | set(STRATA["cold"])
    adopted = []
    for d in dirs:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for nm in names:
            mo = _KV_NAME_RE.match(nm)
            if not mo:
                continue
            key = mo.group(1)
            if key in known:
                continue
            path = os.path.join(d, nm)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if size < 1024 * 1024:
                continue
            tier = "warm"
            try:
                if d == SHM_DIR:
                    tier = "warm"
                elif d == COLD_DIR:
                    tier = "cold"
                else:
                    try:
                        os.makedirs(SHM_DIR, exist_ok=True)
                        _move_file(path, os.path.join(SHM_DIR, nm))
                    except OSError:
                        tier = "cold"
                        os.makedirs(COLD_DIR, exist_ok=True)
                        _move_file(path, os.path.join(COLD_DIR, nm))
            except OSError:
                continue
            meta = {"key": key, "fp": fp, "model": st.get("model_name"), "agent": "adopted",
                    "tokens": 0, "bytes": size, "file": nm, "tier": tier,
                    "created": time.time(), "last_used": time.time(), "hits": 0,
                    "chars": 0, "prompt_tokens": 0, "head": "", "adopted": True}
            with _mlock:
                STRATA[tier][key] = meta
                known.add(key)
            adopted.append(key)
            log("strata_adopt_orphan", key=key, tier=tier, bytes=size, from_dir=d)
    return adopted


def _drop_entry_locked(key, why=""):
    with _mlock:
        m = STRATA["warm"].pop(key, None) or STRATA["cold"].pop(key, None)
    if not m:
        return False
    fname = m.get("file") or ("kvslot-%s.bin" % key)
    ed = engine_state().get("slot_dir") or ""
    for d in (SHM_DIR, COLD_DIR, ed):
        if not d:
            continue
        try:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
    try:
        sp = _snap_path(key)
        if os.path.exists(sp):
            os.remove(sp)
    except OSError:
        pass
    with _mlock:
        _SNAP_CACHE.pop(key, None)
    log("strata_drop", key=key, tier=m.get("tier"), tokens=m.get("tokens"), why=why)
    return True


def _demote_to_cold_locked(key, why=""):
    with _mlock:
        m = STRATA["warm"].get(key)
        if not m:
            return False
        fname = m["file"]
    src = os.path.join(SHM_DIR, fname)
    dst = os.path.join(COLD_DIR, fname)
    try:
        if os.path.exists(src):
            os.makedirs(COLD_DIR, exist_ok=True)
            _move_file(src, dst)
        elif not os.path.exists(dst):
            _drop_entry_locked(key, "missing_before_demote")
            return True
    except OSError as e:
        log("strata_demote_fail", key=key, err=repr(e))
        return False
    with _mlock:
        m = STRATA["warm"].pop(key, None)
        if m:
            m["tier"] = "cold"
            try:
                m["bytes"] = os.path.getsize(dst)
            except OSError:
                pass
            STRATA["cold"][key] = m
    _state["stats"]["demotions"] += 1
    log("strata_demote_cold", key=key, why=why, bytes=m.get("bytes") if m else 0)
    return True


def archive_warm_locked(why="archive"):
    """One-shot stop-time archive: move every warm (RAM) slot to the cold (SSD) tier.  Called before a service
    stop / host shutdown (POST /v1/slots/archive); the hot slot is saved first by the endpoint.  Returns moved count.
    Caller holds _lock (must NOT hold _mlock)."""
    with _mlock:
        keys = list(STRATA["warm"].keys())
    moved = 0
    for k in keys:
        if _demote_to_cold_locked(k, why):
            moved += 1
    if moved:
        cold_cleanup_locked()
        _persist_registry()
    return moved


def _promote_to_warm_locked(key, meta):
    fname = meta.get("file") or ("kvslot-%s.bin" % key)
    src = os.path.join(COLD_DIR, fname)
    dst = os.path.join(SHM_DIR, fname)
    if not os.path.exists(src):
        return False
    if os.path.exists(dst):
        try:
            os.remove(dst)
        except OSError:
            pass
    _move_file(src, dst)
    with _mlock:
        STRATA["cold"].pop(key, None)
        meta["tier"] = "warm"
        meta["last_used"] = time.time()
        STRATA["warm"][key] = meta
    _state["stats"]["promotions"] += 1
    log("strata_promote_warm", key=key, bytes=meta.get("bytes"))
    return True


def warm_rebalance_locked():
    """Keep warm (RAM) under budget by demoting LRU warm slots to cold (SSD).
    Idle slots are NOT demoted while WARM_IDLE_DEMOTE_SEC <= 0 (the default): warm slots stay in RAM until the
    stop-time archive (archive_warm_locked) or until the RAM budget is actually exceeded."""
    now = time.time()
    moved = False
    while True:
        with _mlock:
            warm = {k: dict(v) for k, v in STRATA["warm"].items()}
        if not warm:
            break
        budget = warm_budget()
        total = sum(int(v.get("bytes") or 0) for v in warm.values())
        over = total > budget
        idle = [] if WARM_IDLE_DEMOTE_SEC <= 0 else [
            k for k, v in warm.items()
            if now - float(v.get("last_used") or 0) > WARM_IDLE_DEMOTE_SEC]
        if not over and not idle:
            break
        if over:
            hot_key = STRATA["hot"].get("key")
            pool = [k for k in warm if k != hot_key] or list(warm)
            victim = min(pool, key=lambda k: float(warm[k].get("last_used") or 0))
            why = "over_budget(total=%d,budget=%d)" % (total, budget)
        else:
            victim = min(idle, key=lambda k: float(warm[k].get("last_used") or 0))
            why = "idle_demote"
        if not _demote_to_cold_locked(victim, why):
            break
        moved = True
    if moved:
        cold_cleanup_locked()
        _persist_registry()


def cold_cleanup_locked():
    """SSD tier cleanup: TTL for long-unused slots + disk budget + slot count (LRU)."""
    now = time.time()
    changed = False
    with _mlock:
        cold = {k: dict(v) for k, v in STRATA["cold"].items()}
    for k, m in sorted(cold.items(), key=lambda kv: float(kv[1].get("last_used") or 0)):
        if now - float(m.get("last_used") or 0) > COLD_TTL_SEC:
            if _drop_entry_locked(k, "cold_ttl"):
                _state["stats"]["evictions"] += 1
                changed = True
    while True:
        with _mlock:
            cold = {k: dict(v) for k, v in STRATA["cold"].items()}
        budget = cold_budget()
        total = sum(int(v.get("bytes") or 0) for v in cold.values())
        if len(cold) <= COLD_MAX_SLOTS and total <= budget:
            break
        if not cold:
            break
        victim = min(cold, key=lambda k: float(cold[k].get("last_used") or 0))
        if _drop_entry_locked(victim, "cold_budget(total=%d,budget=%d,n=%d)" % (total, budget, len(cold))):
            _state["stats"]["evictions"] += 1
            changed = True
        else:
            break
    if changed:
        _persist_registry()


def _find_superset_locked(key, fp, snap, tokens):
    """If a stored slot already holds a superset of this snapshot, return its key."""
    if not snap or tokens <= 0:
        return None
    with _mlock:
        items = [(k, dict(v)) for tier in ("warm", "cold")
                 for k, v in STRATA[tier].items() if k != key and v.get("fp") == fp]
    slen = len(snap)
    for k, m in items:
        if int(m.get("tokens") or 0) < int(tokens * 0.98):
            continue
        other = _snap_read(k)
        if not other:
            continue
        # strict prefix containment: the stored prompt must start with this exact snapshot
        if lcp_chars(snap, other) >= slen:
            return k
    return None


def _supersede_locked(key, fp, snap, tokens):
    """Drop older stored slots that this new snapshot fully absorbs: the old prompt is an
    exact prefix of the new one and the new session is at least as long.  Diverged branches
    keep both copies (LRU/TTL cleans them up) so alternating conversations do not thrash.
    Caller holds _lock."""
    if not snap:
        return
    with _mlock:
        items = [(k, dict(v)) for tier in ("warm", "cold")
                 for k, v in STRATA[tier].items() if k != key and v.get("fp") == fp]
    for k, m in items:
        other = _snap_read(k)
        if not other or len(other) < MIN_MATCH_CHARS:
            continue
        l = lcp_chars(snap, other)
        if l >= len(other) and l >= MIN_MATCH_CHARS \
                and tokens >= int(m.get("tokens") or 0) * 0.98:
            if _drop_entry_locked(k, "absorbed_by=%s old_chars=%d new_chars=%d" % (key, len(other), len(snap))):
                _state["stats"]["superseded"] += 1


def strata_save_hot_locked(reason="switch", auth=None):
    """Save the engine's live session into the warm tier (or cold when warm is full).
    Caller holds _lock. Returns (ok, detail)."""
    auth = engine_auth(auth)
    st = engine_state()
    with _mlock:
        h = dict(STRATA["hot"])
    key = h.get("key")
    if not key:
        return False, "no hot"
    tokens = int(h.get("tokens") or 0)
    if tokens < MIN_COLD_TOKENS:
        return False, "below min tokens (%d)" % tokens
    if int(h.get("saved_tokens") or 0) >= tokens:
        return True, "already saved"
    if not st.get("capable"):
        _state["stats"]["unsupported"] = _state["stats"].get("unsupported", 0) + 1
        log("strata_save_unsupported", preset=st.get("preset"), why=st.get("why"),
            key=key, tokens=tokens, reason=reason)
        return False, "engine cannot save sessions (%s)" % st.get("why")
    snap = h.get("snap") or ""
    fp = STRATA.get("fp") or model_fp() or "unknown"
    covered = _find_superset_locked(key, fp, snap, tokens)
    if covered:
        with _mlock:
            if STRATA["hot"].get("key") == key:
                STRATA["hot"]["saved_tokens"] = tokens
        _state["stats"]["skipped_superset"] = _state["stats"].get("skipped_superset", 0) + 1
        log("strata_skip_superset", key=key, covered_by=covered, tokens=tokens)
        return True, "covered by %s" % covered
    fname = "kvslot-%s.bin" % key
    res = slot_action(0, "save", fname, auth=auth)
    if not res["ok"]:
        log("strata_save_fail", key=key, reason=reason, res=str(res)[:300])
        return False, "save failed"
    body = res["body"] or {}
    n = int(body.get("n_saved") or tokens)
    ed = st.get("slot_dir")
    saved_path = os.path.join(ed, fname) if ed else None
    nbytes = int(body.get("n_written") or 0)
    if saved_path and os.path.exists(saved_path):
        try:
            nbytes = os.path.getsize(saved_path) or nbytes
        except OSError:
            pass
    wb = warm_budget()
    shm_free = _statvfs_free(SHM_DIR)
    put_warm = (nbytes <= wb) and (shm_free is None or shm_free > nbytes + 512 * 1024**2)
    tier = "warm" if put_warm else "cold"
    target_dir = SHM_DIR if tier == "warm" else COLD_DIR
    try:
        os.makedirs(target_dir, exist_ok=True)
        dst = os.path.join(target_dir, fname)
        if saved_path and os.path.exists(saved_path):
            src_dir = os.path.abspath(os.path.dirname(saved_path))
            if src_dir != os.path.abspath(target_dir) or os.path.abspath(saved_path) != os.path.abspath(dst):
                _move_file(saved_path, dst)
    except OSError as e:
        log("strata_save_move_fail", key=key, err=repr(e))
        return False, "move failed"
    other_dir = COLD_DIR if tier == "warm" else SHM_DIR
    try:
        op = os.path.join(other_dir, fname)
        if os.path.exists(op):
            os.remove(op)
    except OSError:
        pass
    now = time.time()
    meta = {"key": key, "fp": fp, "model": st.get("model_name"), "agent": h.get("agent"),
            "tokens": n, "bytes": nbytes, "file": fname, "tier": tier,
            "created": now, "last_used": now, "hits": 0,
            "chars": len(snap), "prompt_tokens": int(h.get("prompt_tokens") or 0),
            "head": snap[:64]}
    with _mlock:
        old = STRATA["warm"].pop(key, None) or STRATA["cold"].pop(key, None)
        if old:
            meta["hits"] = int(old.get("hits") or 0)
        STRATA[tier][key] = meta
        if STRATA["hot"].get("key") == key:
            STRATA["hot"]["saved_tokens"] = n
            STRATA["hot"]["tier"] = tier
    if snap:
        _write_snap(key, snap)
    _state["stats"]["saves"] += 1
    _state["stats"]["warm_saves" if tier == "warm" else "cold_saves"] += 1
    if reason == "idle":
        _state["stats"]["idle_saves"] += 1
    log("strata_save_ok", key=key, reason=reason, tier=tier, tokens=n, bytes=nbytes,
        timings=body.get("timings"))
    _supersede_locked(key, fp, snap, n)
    warm_rebalance_locked()
    cold_cleanup_locked()
    _persist_registry()
    return True, "saved %s (%d bytes)" % (tier, nbytes)


def _ensure_engine_copy(key, meta):
    """Make the session file visible in the engine's slot_save_path.
    Returns (ok, staged_path_or_None, cleanup_path_or_None)."""
    st = engine_state()
    ed = st.get("slot_dir")
    fname = meta.get("file") or ("kvslot-%s.bin" % key)
    src_dir = SHM_DIR if meta.get("tier") == "warm" else COLD_DIR
    src = os.path.join(src_dir, fname)
    if not os.path.exists(src):
        if ed and os.path.exists(os.path.join(ed, fname)):
            return True, None, None
        return False, None, None
    if not ed:
        return True, None, None
    if os.path.abspath(src_dir) == os.path.abspath(ed):
        return True, None, None
    dst = os.path.join(ed, fname)
    try:
        os.makedirs(ed, exist_ok=True)
        tmp = dst + ".part"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except OSError as e:
        log("strata_stage_copy_fail", key=key, err=repr(e))
        return False, None, None
    return True, dst, dst


def strata_restore_locked(key, meta, ratio, auth=None):
    """Restore a stored slot into the engine. Returns (ok, tokens_or_detail)."""
    auth = engine_auth(auth)
    st = engine_state()
    ed = st.get("slot_dir")
    if meta.get("tier") == "cold" and ed and os.path.abspath(ed) == os.path.abspath(SHM_DIR):
        try:
            _promote_to_warm_locked(key, meta)
        except OSError as e:
            log("strata_promote_fail", key=key, err=repr(e))
            return False, "promote failed"
    ok, _staged, cleanup = _ensure_engine_copy(key, meta)
    if not ok:
        return False, "file missing"
    fname = meta.get("file") or ("kvslot-%s.bin" % key)
    res = slot_action(0, "restore", fname, auth=auth)
    if cleanup:
        try:
            if os.path.exists(cleanup):
                os.remove(cleanup)
        except OSError:
            pass
    if not res["ok"]:
        _state["stats"]["restore_fail"] += 1
        log("strata_restore_fail", key=key, res=str(res)[:300])
        err = ((res.get("body") or {}).get("error") or {}).get("message") or ""
        return False, "restore failed: %s%s" % (res.get("status"), (" " + str(err)) if err else "")
    body = res["body"] or {}
    n = int(body.get("n_restored") or meta.get("tokens") or 0)
    with _mlock:
        # NOTE: meta is a copy from _match_candidate_locked; update the live registry entry too
        live = STRATA["warm"].get(key) or STRATA["cold"].get(key)
        tgt = live if isinstance(live, dict) else meta
        tgt["hits"] = int(tgt.get("hits") or 0) + 1
        tgt["last_used"] = time.time()
        if n and not int(tgt.get("tokens") or 0):
            tgt["tokens"] = n
        if tgt is not meta:
            meta["hits"] = tgt["hits"]
            meta["last_used"] = tgt["last_used"]
            meta["tokens"] = tgt.get("tokens") or 0
    _state["stats"]["restores"] += 1
    log("strata_restore_ok", key=key, tier=meta.get("tier"), tokens=n,
        bytes=body.get("n_read"), timings=body.get("timings"), ratio=round(ratio, 3))
    return True, n


def _strata_sync_locked():
    """Refresh fp / preset / capability; adopt orphan files on change. Caller holds _lock."""
    st = engine_state()
    fp = model_fp() or "unknown"
    changed = False
    with _mlock:
        if STRATA["fp"] is None:
            STRATA["fp"] = fp
            STRATA["preset"] = st.get("preset")
            STRATA["capable"] = bool(st.get("capable"))
            STRATA["why"] = st.get("why")
            STRATA["engine_slot_dir"] = st.get("slot_dir")
            changed = True
        elif STRATA["fp"] != fp or STRATA["preset"] != st.get("preset"):
            log("strata_engine_change", old_fp=STRATA["fp"], new_fp=fp,
                old_preset=STRATA["preset"], preset=st.get("preset"),
                old_capable=STRATA["capable"], capable=st.get("capable"), why=st.get("why"))
            had_hot = STRATA["hot"].get("key")
            STRATA["hot"] = _empty_hot()
            STRATA["fp"] = fp
            STRATA["preset"] = st.get("preset")
            STRATA["capable"] = bool(st.get("capable"))
            STRATA["why"] = st.get("why")
            STRATA["engine_slot_dir"] = st.get("slot_dir")
            changed = True
            if had_hot:
                log("strata_hot_dropped", key=had_hot, because="engine/preset changed")
        else:
            STRATA["capable"] = bool(st.get("capable"))
            STRATA["why"] = st.get("why")
            STRATA["engine_slot_dir"] = st.get("slot_dir")
    if changed:
        _adopt_orphans()
        _persist_registry()


def _match_candidate_locked(key, fp, snap):
    """Pick the best stored slot for this request. Returns (matched_key, meta, ratio)."""
    with _mlock:
        for tier in ("warm", "cold"):
            m = STRATA[tier].get(key)
            if m and m.get("fp") == fp:
                return key, dict(m), 1.0
    if len(snap) < MIN_MATCH_CHARS:
        return None, None, 0.0
    with _mlock:
        cands = []
        for tier in ("warm", "cold"):
            for k, v in STRATA[tier].items():
                if v.get("fp") == fp:
                    cands.append((k, dict(v)))
    best = None
    for k, m in cands:
        chead = m.get("head") or ""
        if chead and not snap.startswith(chead):
            continue
        other = _snap_read(k)
        if not other:
            continue
        l = lcp_chars(snap, other)
        if l < MIN_MATCH_CHARS:
            continue
        ratio = l / float(len(snap))
        if ratio < MATCH_RATIO:
            continue
        if best is None or (ratio, l) > best[0]:
            best = ((ratio, l), k, m, ratio)
    if best:
        return best[1], best[2], best[3]
    return None, None, 0.0


def strata_prepare_locked(key, agent, snap, auth=None):
    """Caller holds _lock; make the engine's live session serve this request.
    Returns (ok, note, ratio)."""
    _strata_sync_locked()
    auth = engine_auth(auth)
    fp = STRATA.get("fp") or model_fp() or "unknown"
    now = time.time()
    with _mlock:
        hot = dict(STRATA["hot"])
    if hot.get("key") == key:
        with _mlock:
            h = STRATA["hot"]
            h["last_used"] = now
            h["snap"] = snap
            h["agent"] = agent
        return True, "hot hit", 1.0
    if hot.get("key"):
        if STRATA.get("capable"):
            if int(hot.get("tokens") or 0) >= MIN_COLD_TOKENS and \
                    int(hot.get("saved_tokens") or 0) < int(hot.get("tokens") or 0):
                strata_save_hot_locked("switch", auth)
        else:
            log("strata_hot_unsaved", key=hot.get("key"), preset=STRATA.get("preset"),
                why=STRATA.get("why"), tokens=hot.get("tokens"))
            _state["stats"]["unsupported"] = _state["stats"].get("unsupported", 0) + 1
        with _mlock:
            STRATA["hot"] = _empty_hot()
    matched_key, meta, ratio = None, None, 0.0
    if STRATA.get("capable"):
        matched_key, meta, ratio = _match_candidate_locked(key, fp, snap)
    elif STRATA.get("warm") or STRATA.get("cold"):
        log("strata_restore_skipped", key=key, preset=STRATA.get("preset"),
            why=STRATA.get("why"), warm=len(STRATA.get("warm") or {}),
            cold=len(STRATA.get("cold") or {}))
    if matched_key and meta:
        ok, detail = strata_restore_locked(matched_key, meta, ratio, auth)
        if ok:
            n = detail if isinstance(detail, int) else int(meta.get("tokens") or 0)
            with _mlock:
                STRATA["hot"] = {"key": key, "agent": agent, "tokens": n,
                                 "saved_tokens": (n if matched_key == key else 0),
                                 "last_used": now, "snap": snap, "prompt_tokens": 0,
                                 "matched": matched_key, "ratio": ratio, "tier": meta.get("tier")}
            if ratio < 0.999:
                _state["stats"]["match_hits"] = _state["stats"].get("match_hits", 0) + 1
                note = "%s match %.0f%%" % (meta.get("tier"), ratio * 100.0)
            else:
                note = "%s restore" % meta.get("tier")
            log("strata_prepare", key=key, agent=agent, note=note, matched=matched_key,
                ratio=round(ratio, 3), tokens=n)
            _persist_registry()
            return True, note, ratio
        log("strata_restore_fallback", key=key, matched=matched_key, detail=detail)
        low = str(detail).lower()
        # soft = the engine refused the file for a capability/topology reason (peer/parallel, or a single-vs-dual
        # session layout mismatch), not because the file is damaged: keep the slot for the runtime that can read it.
        soft = any(t in low for t in ("do not support", "unsupported", "single session", "later stage", "layer split"))
        if (matched_key == key or ratio >= 0.95) and not soft:
            _drop_entry_locked(matched_key, "restore_failed")
            _persist_registry()
    with _mlock:
        STRATA["hot"] = {"key": key, "agent": agent, "tokens": 0, "saved_tokens": 0,
                         "last_used": now, "snap": snap, "prompt_tokens": 0,
                         "matched": None, "ratio": 0.0, "tier": None}
    _state["stats"]["cold_starts"] += 1
    log("strata_cold_start", key=key, agent=agent, preset=STRATA.get("preset"),
        capable=STRATA.get("capable"))
    return True, "cold start", 0.0


def strata_after_request_locked(key, note, timings=None, status=200, auth=None):
    """Record the session size after a finished request and verify a restore really took."""
    now = time.time()
    with _mlock:
        h = STRATA["hot"]
        if h.get("key") != key:
            return
        matched = h.get("matched")
        ratio = float(h.get("ratio") or 1.0)
    if status != 200:
        with _mlock:
            if STRATA["hot"].get("key") == key:
                STRATA["hot"]["last_used"] = now
        return
    total = 0
    if timings:
        total = int(timings.get("cache_n") or 0) + int(timings.get("prompt_n") or 0)
    if not total:
        total = hot_tokens(engine_auth(auth))
    with _mlock:
        h = STRATA["hot"]
        if h.get("key") != key:
            return
        if total:
            h["tokens"] = total
        h["last_used"] = now
        h["prompt_tokens"] = int((timings or {}).get("prompt_n") or 0)
    if timings and matched:
        cache_n = int(timings.get("cache_n") or 0)
        if ratio >= 0.999:
            with _mlock:
                meta = dict(STRATA["warm"].get(matched) or STRATA["cold"].get(matched) or {})
            want = min(int(meta.get("tokens") or 0), total)
            if want >= 256 and cache_n < want * 0.5:
                _drop_entry_locked(matched, "restore_poor")
                with _mlock:
                    if STRATA["hot"].get("key") == key:
                        STRATA["hot"]["saved_tokens"] = 0
                _state["stats"]["restore_poor"] += 1
                log("strata_restore_poor", key=key, want=want, cache_n=cache_n,
                    prompt_n=timings.get("prompt_n"))
        else:
            expected = int(total * ratio)
            if expected >= 512 and cache_n < expected * 0.4:
                _state["stats"]["restore_poor"] += 1
                log("strata_match_poor", key=key, matched=matched, expected=expected,
                    cache_n=cache_n, prompt_n=timings.get("prompt_n"), ratio=round(ratio, 3))
                if cache_n < expected * 0.2:
                    _drop_entry_locked(matched, "match_poor")
    _persist_registry()


def build_messages(agents, agent, messages):
    prefix = agent_prefix(agents, agent) or ""
    if messages and messages[0].get("role") == "system":
        return messages
    return [{"role": "system", "content": prefix}] + list(messages or [])


def engine_is_idle(auth):
    try:
        status, payload = upstream("GET", "/slots", timeout=4, auth=auth)
        if status != 200:
            return False
        data = json.loads(payload)
        if not isinstance(data, list):
            return False
        return not any(bool(s.get("is_processing")) for s in data if isinstance(s, dict))
    except Exception:
        return False


def strata_maintenance_once():
    """Idle auto-save + warm/cold tier maintenance. Non-blocking when a request is running."""
    if not _lock.acquire(blocking=False):
        return
    try:
        if _state.get("kind") != "strata":
            return
        _strata_sync_locked()
        now = time.time()
        with _mlock:
            h = dict(STRATA["hot"])
        if STRATA.get("capable") and h.get("key"):
            tokens = int(h.get("tokens") or 0)
            saved = int(h.get("saved_tokens") or 0)
            idle = now - float(h.get("last_used") or 0)
            if tokens >= MIN_COLD_TOKENS and saved < tokens and idle >= IDLE_SAVE_SEC:
                auth = engine_auth()
                if engine_is_idle(auth):
                    log("strata_idle_save", key=h.get("key"), idle_s=round(idle, 1),
                        tokens=tokens)
                    strata_save_hot_locked("idle", auth)
        warm_rebalance_locked()
        cold_cleanup_locked()
    except Exception as e:
        log("strata_maint_error", err=repr(e))
    finally:
        _lock.release()


def maintenance_loop():
    while True:
        time.sleep(MAINT_TICK)
        try:
            strata_maintenance_once()
        except Exception:
            pass


def strata_slots_view():
    """Fast metadata-only snapshot for GET /v1/slots (never touches the engine)."""
    with _mlock:
        hot = {k: v for k, v in STRATA["hot"].items() if k != "snap"}
        warm = [dict(v) for v in STRATA["warm"].values()]
        cold = [dict(v) for v in STRATA["cold"].values()]
        stats = dict(_state["stats"])
        fp = STRATA["fp"]
        preset = STRATA.get("preset")
        capable = bool(STRATA.get("capable"))
        why = STRATA.get("why")
        esd = STRATA.get("engine_slot_dir")
    return {
        "mode": "strata-auto-kv",
        "upstream": "strata",
        "preset": preset,
        "capable": capable,
        "capable_why": why,
        "engine_slot_dir": esd,
        "model_fp": fp,
        "hot": hot,
        "warm": warm,
        "cold": cold,
        "stats": stats,
        "limits": {"minColdTokens": MIN_COLD_TOKENS,
                   "maxColdBytes": COLD_MAX_BYTES,
                   "maxColdSlots": COLD_MAX_SLOTS,
                   "maxWarmBytes": WARM_MAX_BYTES,
                   "warmBudgetNow": warm_budget(),
                   "coldBudgetNow": cold_budget(),
                   "matchRatio": MATCH_RATIO,
                   "idleSaveSec": IDLE_SAVE_SEC,
                   "warmIdleDemoteSec": WARM_IDLE_DEMOTE_SEC,
                   "coldTtlSec": COLD_TTL_SEC,
                   "slotDir": esd,
                   "warmDir": SHM_DIR,
                   "coldDir": COLD_DIR},
        "capabilities": {
            "save_slot": capable,
            "restore_slot": capable,
            "warm_memory_tier": True,
            "cold_tier": True,
            "cold_eviction": True,
            "archive_on_stop": True,
            "warm_idle_demote": WARM_IDLE_DEMOTE_SEC > 0,
            "similarity_match": True,
            "idle_autosave": True,
            "agent_isolation": "single hot slot; stored slots keyed by modelFp + stable prefix",
            "prefix_reuse": "restore brings the session back; engine prefills only the divergent tail",
            "engine_note": ("session files work for single-card, layer-split dual-card and peer dual-card presets; "
                            "a slot saved on one card layout is re-carved on restore for the other; "
                            "parallel/batch presets still refuse them"),
        },
    }


def init_strata_dirs():
    for d in (SHM_DIR, COLD_DIR, SNAP_DIR, os.path.dirname(REG_FILE)):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as e:
            log("strata_mkdir_fail", dir=d, err=repr(e))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "kvslot/0.2"

    def log_message(self, fmt, *args):
        pass

    def _auth(self):
        a = self.headers.get("authorization")
        if a:
            return a
        k = self.headers.get("x-api-key")
        return f"Bearer {k}" if k else None

    def _send(self, code, obj, extra=None):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/healthz"):
            return self._send(200, {"ok": True, "upstream": f"{UPSTREAM_HOST}:{UPSTREAM_PORT}",
                                    "stats": _state["stats"]})
        if self.path == "/v1/slots":
            if _state.get("kind") == "strata":
                return self._send(200, strata_slots_view())
            with _mlock:
                return self._send(200, {
                    "hot": {"agent": _state["current_agent"], "key": _state["current_key"],
                            "tokens": _state["current_tokens"]},
                    "cold": [{"key": k, **{kk: vv for kk, vv in v.items()}}
                             for k, v in _state["cold"].items()],
                    "stats": _state["stats"],
                    "limits": {"minColdTokens": MIN_COLD_TOKENS,
                               "maxColdBytes": MAX_COLD_BYTES,
                               "maxColdSlots": MAX_COLD_SLOTS}})
        if self.path == "/props":
            try:
                status, payload = upstream("GET", "/props", timeout=10, auth=self._auth())
                return self._send(status, json.loads(payload))
            except Exception as e:
                return self._send(502, {"error": repr(e)})
        if self.path == "/v1/models":
            try:
                status, payload = upstream("GET", "/v1/models", timeout=30, auth=self._auth())
                if status != 200:
                    try:
                        err = json.loads(payload or b"{}")
                    except Exception:
                        err = {"error": f"upstream {status}"}
                    return self._send(status, err)
                data = json.loads(payload)
            except Exception as e:
                data = {"data": [], "error": repr(e)}
            agents = load_agents()
            data["x_kvslot"] = {"mode": _state.get("kind"),
                                "hot_agent": _state["current_agent"],
                                "agents": {name: {"thinking": a.get("thinking", "medium")}
                                           for name, a in agents.items()},
                                "thinking_levels": list(THINKING_MAP)}
            return self._send(200, data)
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        if self.path == "/tokenize":
            try:
                body = json.loads(raw or b"{}")
                status, payload = upstream("POST", "/tokenize", body, timeout=30, auth=self._auth())
                return self._send(status, json.loads(payload))
            except Exception as e:
                return self._send(502, {"error": repr(e)})
        if self.path in ("/v1/slots/presave", "/v1/slots/save"):
            if _state.get("kind") != "strata":
                return self._send(200, {"saved": False, "why": "not strata"})
            with _lock:
                ok, why = strata_save_hot_locked("presave", self._auth())
                with _mlock:
                    hot = {k: v for k, v in STRATA["hot"].items() if k != "snap"}
                    nw = len(STRATA["warm"])
                    nc = len(STRATA["cold"])
            return self._send(200, {"saved": bool(ok), "why": why, "hot": hot,
                                    "warm": nw, "cold": nc})
        if self.path == "/v1/slots/archive":
            # stop-time one-shot: save the hot slot, then move every warm (RAM) slot to the cold (SSD) tier.
            # the service stop hook calls this before stopping the engine (and on host shutdown).
            if _state.get("kind") != "strata":
                return self._send(200, {"saved": False, "archived": 0, "why": "not strata"})
            with _lock:
                ok, why = strata_save_hot_locked("archive", self._auth())
                moved = archive_warm_locked("archive_stop")
                with _mlock:
                    nw = len(STRATA["warm"])
                    nc = len(STRATA["cold"])
                    stats = {k: _state["stats"].get(k) for k in ("demotions", "promotions")}
            return self._send(200, {"saved": bool(ok), "why": why, "archived": moved,
                                    "warm": nw, "cold": nc, "stats": stats})
        if self.path == "/v1/slots/evict":
            agents = load_agents()
            if _state.get("kind") == "strata":
                with _lock:
                    ok, why = strata_save_hot_locked("evict", self._auth())
                    with _mlock:
                        STRATA["hot"] = _empty_hot()
                    warm_rebalance_locked()
                    cold_cleanup_locked()
                    # force one cold eviction round if anything is still there
                    with _mlock:
                        before = len(STRATA["cold"])
                    cold_cleanup_locked()
                    with _mlock:
                        after = len(STRATA["cold"])
                return self._send(200, {"evicted": before - after, "cold": after,
                                        "saved": bool(ok), "why": why})
            with _lock:
                save_hot_locked(agents)
                _state["current_key"] = None
                _state["current_agent"] = None
                before = len(_state["cold"])
                evict_cold_locked()
                after = len(_state["cold"])
            return self._send(200, {"evicted": before - after, "cold": after})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(raw or b"{}")
        except Exception:
            return self._send(400, {"error": "bad json"})
        agents = load_agents()
        agent = req.pop("agent", None) or req.pop("x_agent", None) or "default"
        thinking = req.pop("thinking", None)
        model_id = req.get("model")
        session_hint = (req.pop("session", None) or req.pop("conversation_id", None)
                        or self.headers.get("x-kvslot-session"))
        with _mlock:
            _state["stats"]["requests"] += 1

        if _state.get("kind") == "strata":
            return self._strata_chat(req, agents, agent, thinking, model_id, session_hint)

        ok, note = prepare_agent(agent, thinking, model_id)
        if not ok:
            return self._send(400, {"error": note, "agent": agent})

        req["messages"] = build_messages(agents, agent, req.get("messages"))
        level = THINKING_MAP.get((thinking or agents.get(agent, {}).get("thinking") or "").lower())
        if level:
            ctk = dict(req.get("chat_template_kwargs") or {})
            if level == "off":
                ctk.setdefault("enable_thinking", False)
                ctk.pop("reasoning_effort", None)
            else:
                ctk.setdefault("enable_thinking", True)
                ctk.setdefault("reasoning_effort", level)
            req["chat_template_kwargs"] = ctk
        req["id_slot"] = 0
        req["cache_prompt"] = True
        _state["current_tokens"] = 0

        stream = bool(req.get("stream"))
        try:
            conn, resp = upstream("POST", "/v1/chat/completions", req, timeout=1800, stream=True, auth=self._auth())
        except Exception as e:
            return self._send(502, {"error": f"upstream failed: {e!r}", "slot_note": note})
        if stream and resp.status == 200:
            self.send_response(200)
            self.send_header("content-type", resp.getheader("content-type", "text/event-stream"))
            self.send_header("cache-control", "no-cache")
            self.send_header("connection", "close")
            self.end_headers()
            try:
                while True:
                    chunk = resp.read1(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                conn.close()
                self.close_connection = True
            return
        payload = resp.read()
        status = resp.status
        conn.close()
        # graceful fallback: template-level thinking errors must not fail the request
        if status >= 400 and (b"Jinja" in payload or b"reasoning effort" in payload
                              or b"thinking settings" in payload):
            req.pop("chat_template_kwargs", None)
            note = note + " | thinking fallback: template rejected level, retried plain"
            log("thinking_fallback", agent=agent, level=level)
            conn, resp = upstream("POST", "/v1/chat/completions", req, timeout=1800, stream=True, auth=self._auth())
            payload = resp.read()
            status = resp.status
        self.send_response(status)
        self.send_header("content-type", resp.getheader("content-type", "application/json"))
        self.send_header("x-kvslot-agent", agent)
        self.send_header("x-kvslot-note", urllib.parse.quote(note))
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _strata_chat(self, req, agents, agent, thinking, model_id, session_hint):
        req["messages"] = build_messages(agents, agent, req.get("messages"))
        level = THINKING_MAP.get((thinking or agents.get(agent, {}).get("thinking") or "").lower())
        if level:
            ctk = dict(req.get("chat_template_kwargs") or {})
            if level == "off":
                ctk.setdefault("enable_thinking", False)
                ctk.pop("reasoning_effort", None)
            else:
                ctk.setdefault("enable_thinking", True)
                ctk.setdefault("reasoning_effort", level)
            req["chat_template_kwargs"] = ctk
        stream = bool(req.get("stream"))
        auth = engine_auth(self._auth())
        snap = prompt_text(req["messages"])
        _lock.acquire()
        try:
            with _mlock:
                _state["model_id"] = model_id
            _strata_sync_locked()
            key = strata_key(STRATA.get("fp") or model_fp() or "unknown",
                             req["messages"], session_hint)
            ok, note, ratio = strata_prepare_locked(key, agent, snap, auth)
            if not ok:
                return self._send(400, {"error": note, "agent": agent})
            try:
                conn, resp = upstream("POST", "/v1/chat/completions", req, timeout=1800,
                                      stream=True, auth=auth)
            except Exception as e:
                return self._send(502, {"error": f"upstream failed: {e!r}", "slot_note": note})
            if stream and resp.status == 200:
                self.send_response(200)
                self.send_header("content-type", resp.getheader("content-type", "text/event-stream"))
                self.send_header("cache-control", "no-cache")
                self.send_header("connection", "close")
                self.send_header("x-kvslot-agent", agent)
                self.send_header("x-kvslot-note", urllib.parse.quote(note))
                self.end_headers()
                try:
                    while True:
                        chunk = resp.read1(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except Exception:
                    pass
                finally:
                    conn.close()
                    self.close_connection = True
                strata_after_request_locked(key, note, auth=auth)
                return
            payload = resp.read()
            status = resp.status
            conn.close()
            timings = None
            if status == 200:
                try:
                    timings = (json.loads(payload or b"{}").get("timings") or None)
                except Exception:
                    timings = None
            if status >= 400 and (b"Jinja" in payload or b"reasoning effort" in payload
                                  or b"thinking settings" in payload):
                req.pop("chat_template_kwargs", None)
                note = note + " | thinking fallback: template rejected level, retried plain"
                log("thinking_fallback", agent=agent, level=level)
                try:
                    conn, resp = upstream("POST", "/v1/chat/completions", req, timeout=1800,
                                          stream=True, auth=auth)
                    payload = resp.read()
                    status = resp.status
                    conn.close()
                    if status == 200:
                        timings = (json.loads(payload or b"{}").get("timings") or None)
                except Exception as e:
                    return self._send(502, {"error": f"upstream failed: {e!r}", "slot_note": note})
            strata_after_request_locked(key, note, timings, status, auth=auth)
            self.send_response(status)
            self.send_header("content-type", resp.getheader("content-type", "application/json"))
            self.send_header("x-kvslot-agent", agent)
            self.send_header("x-kvslot-note", urllib.parse.quote(note))
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        finally:
            _lock.release()


class ProxyServer(ThreadingHTTPServer):
    # 提高连接队列，避免长请求+SSE 重试拥堵时 SYN 被丢导致 Connect Timeout
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True


def main():
    global SLOT_DIR
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    _state["kind"] = detect_kind()
    if _state["kind"] == "strata" and not os.environ.get("SLOT_DIR"):
        SLOT_DIR = os.path.expanduser("~/models/slots-strata")
    if _state["kind"] == "strata":
        init_strata_dirs()
        n = _load_registry()
        srv = ProxyServer((LISTEN_HOST, LISTEN_PORT), Handler)
        log("listen", host=LISTEN_HOST, port=LISTEN_PORT,
            upstream=f"{UPSTREAM_HOST}:{UPSTREAM_PORT}", kind=_state["kind"],
            slot_dir=SLOT_DIR, warm_dir=SHM_DIR, cold_dir=COLD_DIR,
            registry_entries=n, warm=len(STRATA["warm"]), cold=len(STRATA["cold"]))

        def _boot():
            time.sleep(1.0)
            try:
                strata_maintenance_once()
            except Exception:
                pass

        threading.Thread(target=_boot, daemon=True).start()
        threading.Thread(target=maintenance_loop, daemon=True).start()
    else:
        srv = ProxyServer((LISTEN_HOST, LISTEN_PORT), Handler)
        log("listen", host=LISTEN_HOST, port=LISTEN_PORT,
            upstream=f"{UPSTREAM_HOST}:{UPSTREAM_PORT}", kind=_state["kind"], slot_dir=SLOT_DIR)
    srv.serve_forever()


if __name__ == "__main__":
    main()
