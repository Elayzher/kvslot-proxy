# Batch slots: what we tried and what we measured (2026-12-21)

Status: **correctness verified, performance not convincing — not the default.**
The patch and proxy changes stay in the repository so the experiment can be repeated
and tuned, but a single-slot engine with the three-tier KV slots remains the
configuration we run.

## What was tried

- Engine: Strata 0.2.31 (0.1.74) with `patches/0002-batch-slot-session.patch` added on top
  of our cross-topology patch. Session `SAVE`/`RESTORE` become per batch slot
  (`SAVE <slot> <path>`, `/slots/<n>?action=save|restore`, optional `id_slot` on chat requests).
- Config: two V100 16GB, layer split, `"parallel": 2`, `--batch-mtp --batch-groups 1`,
  `--prompt-cache 24 --prompt-cache-spread`, one 1M-token FP16 KV per slot.
- Proxy: keeps one hot session per batch slot; same key reuses its slot, otherwise a free
  slot, otherwise LRU eviction; requests beyond N wait for a slot; idle auto-save,
  `presave`, `archive`, `evict` act per slot.

## What worked

- Two conversations really ran at once in VRAM: two 300-token generations finished in
  6.9 s total (~46–49 tok/s each).
- A third request queued ~5.5 s for a free slot.
- With both slots busy, the older session was saved to the warm tier (~0.4 s) and later
  restored with `cache_n 914`, 162 ms prefill.
- Same session continuing was a hot hit (15 prompt tokens).
- Slot files kept the same `slot_save_path` / `kvslot-<key>.bin` naming and restored across
  single-slot and batch-slot layouts.

## What did not meet expectations

Measured on the same machine, same prompts (200 generated tokens; 15.6K-token prefill):

| Metric | Single slot (default) | Batch slots, N=2 |
|---|---|---|
| Single-request decode | ~127–133 tok/s | ~70–78 tok/s |
| Two concurrent requests, total | n/a (serial) | ~97–114 tok/s |
| 15.6K cold prefill | ~1358–1587 tok/s | ~745–796 tok/s |
| Expert cache | 3276 experts / 10.20 GiB | 2599 experts / 8.09 GiB |
| KV streaming VRAM hit | 99.6–99.8 % | ~80 % |
| Host memory in use | ~63 GB (shmem 23 GB) | ~111 GB (shmem 68 GB) |

So with two slots, single-request speed dropped by roughly 40 %, total throughput of two
concurrent requests was about the same as one single-slot stream, and cold prefill was
about half.

## Possible reasons (not proven which dominates)

1. **Per-window fixed cost in batch scheduling.** Engine log for a single stream under
   `--batch`: `109 windows, avg 1.73 rows, 22.29 ms/window = run 18.25 (CUDA0 GPU-reach
   wait 5.32 + CPU experts 1.61) + commit 0.27 + emit 1.06 + adapt wait 2.71`. That is
   ~9 ms of commit/emit/adapt/wait per window that a single stream cannot amortise; the
   single-slot path overlaps work with `--pipeline-windows 2` instead.
2. **The second hot slot takes VRAM.** Resident KV is split between two 1M slots
   (`--kv-resident 20480` cells/layer), so more KV misses go to host memory.
3. **Host memory footprint.** Keeping two full 1M FP16 KVs in host RAM cost ~48 GB extra
   on a 125 GB machine, leaving little headroom.

We do **not** know whether the gap is due to how this patch was implemented, to the
proxy's per-slot handling, or to the batch scheduler's own overhead in this engine version.
It may well be tunable. We are recording the numbers as they are rather than claiming a
conclusion.

## Also noted

- A restarted / cold process is slower for the first request (warm-up, 48–90 tok/s) before
  settling; numbers above are after warm-up.
- MTP drafts were accepted 80 of 109 in the batch-slot run.
- Reverting to the single-slot setup restored all of the numbers above (checked after
  rollback).

## Reproduce

1. Apply `patches/0001-cross-topology-session-reshape.patch` and
   `patches/0002-batch-slot-session.patch` to Strata 0.2.31; build.
2. Use the `kvslot_proxy.py` in this repository with a preset containing `"parallel": 2`
   (and `--batch-mtp --batch-groups 1` for this engine).
3. Measure single, two concurrent, and 15.6K-prefill cases; compare with `"parallel": 1`
   / no `--batch` on the same binary.

---

# 中文说明

状态：**正确性已验证，性能不达预期，不作为默认配置。** 补丁和代理改动保留在仓库里，方便复现和继续调优；现役仍是单槽引擎 + 三层 KV 槽。

## 试了什么

Strata 0.2.31 打上 `patches/0002-batch-slot-session.patch`（会话存取按批槽进行）；双 V100 16GB、layer split、`"parallel": 2`、`--batch-mtp --batch-groups 1`、`--prompt-cache 24 --prompt-cache-spread`，每槽 1M FP16 KV；代理每个批槽各维护一个热会话，多余请求排队等空槽。

## 有效的部分

- 两路 300 token 同时生成，总共 6.9 秒（各约 46–49 token/s）。
- 第三路排队约 5.5 秒拿到空槽。
- 两槽都满时旧槽约 0.4 秒存进温层，之后恢复 `cache_n 914`、prefill 162 毫秒。
- 同会话续写走热命中（prompt 15 token）；槽文件命名和跨布局恢复不变。

## 没达到预期的部分

同机同提示实测（生成 200 token；15.6K 长提示 prefill）：

| 指标 | 单槽（现役） | 批槽 N=2 |
|---|---|---|
| 单发 decode | 约 127–133 token/s | 约 70–78 token/s |
| 双发合计 | 串行 | 约 97–114 token/s |
| 15.6K 冷 prefill | 约 1358–1587 token/s | 约 745–796 token/s |
| 专家缓存 | 3276 个 / 10.20 GiB | 2599 个 / 8.09 GiB |
| KV streaming 显存命中 | 99.6–99.8 % | 约 80 % |
| 宿主内存占用 | 约 63 GB（shmem 23 GB） | 约 111 GB（shmem 68 GB） |

单发掉约 40%，双发合计只相当于单槽一路，冷 prefill 约减半。

## 可能的原因（未证实哪项为主）

1. **批调度每窗口固定开销**：单流下引擎日志 `109 windows, avg 1.73 rows, 22.29 ms/window = run 18.25 (GPU-reach wait 5.32 + CPU experts 1.61) + commit 0.27 + emit 1.06 + adapt wait 2.71`，约 9 ms 的提交/发射/适应等待单流摊不掉；单槽路径还有 `--pipeline-windows 2` 重叠。
2. **第二个热槽吃显存**：驻留 KV 被两个 1M 槽分，更多 KV 落宿主内存。
3. **宿主内存占用**：多一整份 1M FP16 KV 在宿主，多占约 48 GB，125 GB 机器余量变小。

**不确定这是补丁实现、代理按槽处理，还是该引擎批调度本身的固定开销造成的**，可能还能调优。这里只如实记录数据，不下结论。

## 其他

- 冷启动/刚重启后首个请求偏慢（热身 48–90 token/s），表中数据为热身后。
- 批槽运行时 MTP drafts 接受 80/109。
- 回退到单槽后各项数字恢复（回退后已复测）。
