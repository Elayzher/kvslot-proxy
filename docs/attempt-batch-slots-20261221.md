# Batch slots: what we tried and what we measured (2026-12-21)

Status: **correctness verified, performance worse than one slot — not the default.**
The patch and proxy changes stay in the repository so the experiment can be repeated
and tuned, but a single-slot engine with the three-tier KV slots remains the
configuration we run.

## What was tried

- Engine: Strata 0.2.31 (0.1.74) with `patches/0002-batch-slot-session.patch` added on top
  of our cross-topology patch. Session `SAVE`/`RESTORE` become per batch slot
  (`SAVE <slot> <path>`, `/slots/<n>?action=save|restore`, optional `id_slot` on chat requests).
- Dual-card config: two V100 16GB, layer split, `"parallel": 2`, `--batch-mtp --batch-groups 1`,
  `--prompt-cache 24 --prompt-cache-spread`, one 1M-token FP16 KV per slot.
- Single-card control: the single-card preset's config unchanged (`--gpu 1`, the same flags, one 1M FP16 KV)
  plus `--batch 2 --batch-mtp --batch-groups 1` on the same binary — one variable changed.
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

## Single-card control (same binary, single-card config + `--batch 2`)

To separate "dual-card / our patch / proxy" from "the batch path itself", the same binary
was run on one card (single-card preset, GPU 1 only, 1M FP16 KV) with only
`--batch 2 --batch-mtp --batch-groups 1` added. Input: 7.2K-token prompt, thinking on,
200 output tokens, temperature 0; single = 1 warm + 3 runs; concurrent = 3 rounds of two
threads sending fresh 7.2K prompts at once; cold prefill = 15.8K-token prompt, 8 output
tokens, no thinking, 2 runs.

| Metric | Single-card, single slot | Single-card + `--batch 2` |
|---|---|---|
| Single-stream decode | 89.1 tok/s | **46.2** tok/s (46.2 / 46.2 / 45.7) |
| Single-stream prefill (7.2K) | 1106.1 tok/s | **304.2** tok/s (300.3 / 304.2 / 305.8) |
| Cold prefill (15.8K) | — | **360** tok/s (359.4 / 360.1) |
| Two concurrent streams, per-stream `stream_tps` | — | **[11.2, 47.5]** (3 rounds; 58.7 combined) |
| Expert cache | 1947 slots / 6.06 GiB | **963 slots / 3.00 GiB** |
| Decode expert cache hit rate | 63–77 % | **21.9–55.0 %** |
| Prompt chunk (`--prefill 4096`) | 4096 | **512** (the engine stepped down 4096 → 3072 → … → 512) |
| PCIe share (`pcie_frac`) | 0.30 | 0.10 |
| Host RAM warning | — | 20.00 GiB pinned per slot, only 1 slot keeps 8 GiB free |

Engine log during the batch run:

- Single-stream windows: `197 windows, avg 1.00 rows, 29.46 ms/window = run 29.44
  (CUDA0 GPU-reach wait 7.70 + CPU experts 20.69) + commit 0.00 + emit 0.01 + adapt wait 0.00;
  routed entries per window: VRAM 19.8 (6.2%), PCIe 0.0 (0.0%), CPU 300.2 (93.8%)`.
- Two concurrent streams: **no 2-row window appears anywhere in the engine log**; the
  requests were time-sliced (one stream's 512-token prompt chunks at ~205–230 tok/s
  interleaved with the other's decode, which was held to 11 tok/s until the prompt finished).
- Startup: `--batch: 2 slot sessions on CUDA0 (1.97 GiB each)` → `3.95 GiB of VRAM on CUDA0
  that the expert cache would otherwise hold`; the first boot failed to fit prefill buffers
  at every chunk size down to 512 and the engine auto-restarted.

## What the data says

1. **The second hot slot costs more than concurrency returns.** Its VRAM (3.95 GiB) goes to
   slot sessions instead of the expert cache: 1947 → 963 slots on one card (hit rate
   63–77 % → 21.9–55.0 %), 3276 → 2599 slots (CUDA0) on two cards (KV VRAM hit 99.6–99.8 % → ~80 %,
   `pcie_frac` 0.30 → 0.17). On one card 93.8 % of routed entries then fall to CPU:
   `CPU experts` 20.7 ms/window, 70 % of a 29.5 ms window. It also forces the prefill chunk
   down to 512. Host RAM is a further cost (20.00 GiB pinned per 1M slot; 125 GB box holds
   one engine plus two slots, not more).
2. **The batch path's single-stream baseline is ~40 % slower even with one row.** On two
   cards, `109 windows, avg 1.73 rows, 22.29 ms/window = run 18.25 (CUDA0 GPU-reach wait
   5.32 + CPU experts 1.61) + commit 0.27 + emit 1.06 + adapt wait 2.71` — ~9–12 ms of
   commit/emit/adapt/wait per window that a single stream cannot amortise; the single-slot
   path overlaps it with `--pipeline-windows 2`. On one card with 1-row windows
   (`commit 0.00 + emit 0.01 + adapt wait 0.00`) the slowdown is the CPU expert term and
   prefill chunk above, not emit overhead.
3. **It is not our patch or the proxy.** Single-card control had no batch-slot patch and no
   proxy in front of the engine; the proxy is not on the decode path. The patch only changes
   session save/restore addressing.

Within the batch path itself, scaling is not the problem: on two cards, batch mode two
streams 113.7 tok/s vs batch mode one stream 77.6 tok/s ≈ 1.47× — a normal B=2 decode
scaling factor. The loss is in the baseline, not in the scaling.

## Also noted

- A restarted / cold process is slower for the first request (warm-up, 48–90 tok/s) before
  settling; numbers above are after warm-up.
- MTP drafts were accepted 80 of 109 in the dual-card batch-slot run (73.4%) and 3 of 6
  in the single-card spot-check requests where the engine printed the count.
- Reverting to the single-slot setup restored all of the numbers above (checked after
  rollback: 160.2 / 1525.8 vs 163.0 / 1528.5 baseline, within noise).

## Reproduce

1. Apply `patches/0001-cross-topology-session-reshape.patch` and
   `patches/0002-batch-slot-session.patch` to Strata 0.2.31; build (the single-card control
   needs only the stock binary with `--batch 2 --batch-mtp --batch-groups 1`).
2. Use the `kvslot_proxy.py` in this repository with a preset containing `"parallel": 2`
   (and `--batch-mtp --batch-groups 1` for this engine).
3. Measure single, two concurrent, and 15.6K-prefill cases; compare with `"parallel": 1`
   / no `--batch` on the same binary. For the control, run the single-card preset with and
   without `--batch 2`.

---

# 中文说明

状态：**正确性已验证，性能不如单槽，不作为默认配置。** 补丁和代理改动保留在仓库里，方便复现和继续调优；默认仍是单槽引擎 + 三层 KV 槽。

## 试了什么

Strata 0.2.31 打上 `patches/0002-batch-slot-session.patch`（会话存取按批槽进行）；双 V100 16GB、layer split、`"parallel": 2`、`--batch-mtp --batch-groups 1`、`--prompt-cache 24 --prompt-cache-spread`，每槽 1M FP16 KV；代理每个批槽各维护一个热会话，多余请求排队等空槽。另外做了单卡控制变量：方案二配置原样（`--gpu 1`，同样参数、一份 1M FP16 KV），同一二进制只加 `--batch 2 --batch-mtp --batch-groups 1`，只改一个变量。

## 有效的部分

- 两路 300 token 同时生成，总共 6.9 秒（各约 46–49 token/s）。
- 第三路排队约 5.5 秒拿到空槽。
- 两槽都满时旧槽约 0.4 秒存进温层，之后恢复 `cache_n 914`、prefill 162 毫秒。
- 同会话续写走热命中（prompt 15 token）；槽文件命名和跨布局恢复不变。

## 没达到预期的部分

同机同提示实测（生成 200 token；15.6K 长提示 prefill）：

| 指标 | 单槽（默认） | 批槽 N=2 |
|---|---|---|
| 单发 decode | 约 127–133 token/s | 约 70–78 token/s |
| 双发合计 | 串行 | 约 97–114 token/s |
| 15.6K 冷 prefill | 约 1358–1587 token/s | 约 745–796 token/s |
| 专家缓存 | 3276 个 / 10.20 GiB | 2599 个 / 8.09 GiB |
| KV streaming 显存命中 | 99.6–99.8 % | 约 80 % |
| 宿主内存占用 | 约 63 GB（shmem 23 GB） | 约 111 GB（shmem 68 GB） |

单发掉约 40%，双发合计只相当于单槽一路，冷 prefill 约减半。

## 单卡控制变量（同一二进制，方案二配置 + `--batch 2`）

为了把“双卡/补丁/代理”与“批路径本身”分开，同一二进制只跑一张卡（方案二配置，仅 GPU1，1M FP16 KV），只加 `--batch 2 --batch-mtp --batch-groups 1`。输入：7.2K token 提示、开思考、输出 200 token、temperature 0；单流 = 1 暖 + 3 跑；双并发 = 3 轮、两线程同时发新的 7.2K 提示；冷 prefill = 15.8K token 提示、输出 8 token、不思考、2 跑。

| 指标 | 方案二单槽 | 方案二 + `--batch 2` |
|---|---|---|
| 单流 decode | 89.1 token/s | **46.2** token/s（46.2 / 46.2 / 45.7） |
| 单流 prefill（7.2K） | 1106.1 token/s | **304.2** token/s（300.3 / 304.2 / 305.8） |
| 15.8K 冷 prefill | — | **360** token/s（359.4 / 360.1） |
| 双并发每路 `stream_tps` | — | **[11.2, 47.5]**（3 轮，合计 58.7） |
| 专家缓存 | 1947 slots / 6.06 GiB | **963 slots / 3.00 GiB** |
| decode 专家缓存命中率 | 63–77 % | **21.9–55.0 %** |
| prompt chunk（`--prefill 4096`） | 4096 | **512**（引擎逐级 4096 → 3072 → … → 512 降下来） |
| PCIe 份额 `pcie_frac` | 0.30 | 0.10 |
| 宿主内存告警 | — | 每槽 20.00 GiB pinned，只有 1 槽能留 8 GiB 余量 |

测速期间的引擎日志：

- 单流窗口：`197 windows, avg 1.00 rows, 29.46 ms/window = run 29.44（CUDA0 GPU-reach wait 7.70 + CPU experts 20.69）+ commit 0.00 + emit 0.01 + adapt wait 0.00；routed entries per window: VRAM 19.8 (6.2%), PCIe 0.0 (0.0%), CPU 300.2 (93.8%)`。
- 双并发：**整份引擎日志没有出现过 2 行批窗口**；两路实际是时间片交错（后到请求的 512-token 提示块约 205–230 token/s，与先到请求的 decode 交错，先到请求被压到 11 token/s，等提示块读完后恢复 47.5 token/s）。
- 启动：`--batch: 2 slot sessions on CUDA0 (1.97 GiB each)` → `3.95 GiB of VRAM on CUDA0 that the expert cache would otherwise hold`；首次启动连 512 的 prefill 缓冲都放不下，引擎自动重启后才起来。

## 数据说明了什么

1. **第二热槽的代价大于并发收益。** 它的显存（3.95 GiB）给了槽会话而不是专家缓存：单卡 1947 → 963 slots（命中率 63–77 % → 21.9–55.0 %），双卡 3276 → 2599 slots（CUDA0）（KV 显存命中 99.6–99.8 % → 约 80 %，`pcie_frac` 0.30 → 0.17）。单卡上随后 93.8 % 的路由条目落到 CPU：`CPU experts` 20.7 ms/窗口，占 29.5 ms 窗口的 70%；同时把 prefill chunk 挤到 512。宿主内存也是代价（每 1M 槽 20.00 GiB pinned；125 GB 机器装 1 个引擎 + 2 槽已满）。
2. **批路径的单流基线本身就慢约 40%（只有 1 行也一样）。** 双卡上 `109 windows, avg 1.73 rows, 22.29 ms/window = run 18.25（GPU-reach wait 5.32 + CPU experts 1.61）+ commit 0.27 + emit 1.06 + adapt wait 2.71`——每窗口约 9–12 ms 的 commit/emit/adapt/wait 单流摊不掉；单槽路径靠 `--pipeline-windows 2` 把它重叠掉。单卡 1 行窗口时 `commit 0.00 + emit 0.01 + adapt wait 0.00`，慢的是上面的 CPU experts 项和 prefill chunk，不是 emit 开销。
3. **不是补丁或代理的问题。** 单卡控制变量既没有打批槽补丁，引擎前面也没有代理；代理不在 decode 路径上。补丁只改会话存取的寻址方式。

批路径自身的标度并不差：双卡上批模式两流 113.7 token/s ÷ 批模式单流 77.6 token/s ≈ 1.47×，是正常的 B=2 decode 标度。损失在基线，不在标度。

## 其他

- 冷启动/刚重启后首个请求偏慢（热身 48–90 token/s），表中数据为热身后。
- MTP drafts：双卡批槽 80/109（73.4%）；单卡批槽在引擎打印了计数的请求里是 3/6。
- 回退到单槽后各项数字恢复（回退后已复测：160.2 / 1525.8，对比基线 163.0 / 1528.5，在噪声内）。
