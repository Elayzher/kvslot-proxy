# kvslot-proxy

给本地单会话 LLM 引擎做 KV 缓存三层槽管理的轻量代理：一个 Python 文件，提供 OpenAI 兼容接口。会话空闲或有新会话进来时，把当前 KV 缓存存成槽；下一个匹配的请求直接换回来，不用重新 prefill。

- **适用范围**：引擎自带会话缓存的外置扩展。活跃会话装得进引擎缓存（Strata `--prompt-cache 24`）时，直连引擎就会命中，而且比经代理快约 0.3 秒/请求；收益只在会话不在引擎缓存里时出现——会话数超过引擎缓存、引擎或代理重启、槽归档到 SSD。见[收益出现在哪里](#收益出现在哪里)。
- **主要功能**：热（显存）/ 温（内存）/ 冷（SSD）三层槽自动切换，带内存与磁盘预算、LRU、TTL、停服归档。
- **复用单位**：引擎的检查点（见 [2.3 复用粒度](#23-复用粒度检查点)）。
- **运行方式**：单个 Python 3.8+ 文件，只用标准库。
- **支持引擎**：Strata 0.2.31（完整三层逻辑）；`llama-server` 老路径与批槽为次要/实验内容。
- **不做什么**：不提供并发加速。本机试过批槽，吞吐不如单槽，根因与数据见第 6 节与 [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md)。

## 1. 概述

家用服务器显存有限。批处理引擎靠同时把多条序列留在显存里换并发，KV 显存成倍上涨，能装下的上下文窗口随之变小。本代理反过来：引擎一次只跑一条序列，全速运行，整个上下文窗口都放显存；并发放到会话层——没在生成的会话不占 GPU，KV 缓存以槽的形式停在内存或 SSD，用到时再换回来。

**适用范围。** 代理是引擎自带会话缓存的外置扩展，不替代它。Strata 在 `--prompt-cache 24 --conversation-cache-mib 32000` 下自己就会在主机内存里保留最多 24 个会话的检查点：活跃会话在这个范围内时，直连引擎就会命中，而且比经代理快约 0.3 秒/请求（3 个会话 × 3 轮、每个约 2.3K token：直连第 2–3 轮 0.24–0.37 秒/请求，经代理 0.56–0.86 秒/请求）。代理的收益出现在会话**不在**引擎缓存里的时候——活跃会话超过引擎缓存容量、引擎或代理重启、槽归档到 SSD——这时恢复槽（0.4–0.7 秒）把冷 prefill（4–6 秒）省掉。实测 28 个会话 × 2 轮、每会话约 4.1K token：直连 171.2 秒，经代理 103.9 秒（1.65 倍），第 2 轮 5.1 倍（见[收益出现在哪里](#收益出现在哪里)）。

### 核心思路与设计贡献

**核心思路。** 引擎保持单会话、全速、整段上下文驻留显存；每段会话的 KV 缓存作为一个可换入换出的槽；在引擎外管理显存 / 内存 / SSD 三层存储，把切换会话的代价从一次 prefill（约 6.4 秒）降成一次槽恢复（约 0.7 秒）。

**设计贡献。**

| 贡献 | 内容 | 与现有做法的区别 |
|---|---|---|
| 引擎外置的三层槽管理 | 单文件代理，只通过引擎的 HTTP 会话存取接口工作：请求到达自动换槽、空闲保存、按可用内存约束温层预算、停服归档的少写 SSD 策略、模型指纹 + 会话 id/稳定前缀的 key、相似度兜底 | 分层 KV 缓存和前缀复用已有实现多在分页引擎内部（vLLM APC、SGLang HiCache、LMCache），或只是手动槽接口（llama.cpp）；这里把三层自动切换做成非分页单会话引擎的外部层，主路径不改引擎内部 |
| 检查点粒度的复用模型 | 明确一个槽能复用多少：引擎检查点（递归状态快照 + 位置 KV），每个保存的槽只带一个；匹配比例只决定挑槽、不决定复用多少；压缩场景用 `--prompt-cache 24 --prompt-cache-spread` 调优 | 把引擎的隐性约束变成可操作模型，并给出实测后果（压缩 614 秒 → 10 秒级），也说明为什么 token/块级复用必须改引擎 |
| 跨布局槽可移植 | 补丁 `0001`：恢复时在主机内存拼接各阶段镜像，再按当前 GPU 布局重切，单卡与 layer-split 预设共用一套槽池 | 让需要切换预设的机器不必作废已存会话 |
| 实测刻画与负结果 | 家用硬件上的实测数据（恢复 vs prefill、槽大小、温层容量、收益边界），以及批槽尝试的完整数据和根因拆解（双卡与单卡控制变量：每窗口固定开销、第二热槽挤占专家缓存、宿主内存） | 给出可复现数据，也记录走不通的路，避免重复踩坑 |

**定位。** 本项目不主张新的 KV 算法或新的缓存数据结构，也不主张并发优势——并发路径在本机硬件上是负结果（第 6 节）。贡献是上面的系统设计与实现：在活跃会话超出单会话本地引擎自带会话缓存时，让按检查点复用的三层会话槽以轻量外部层的方式接住会话、省掉重新 prefill，并把取舍、边界和走不通的路测清楚、写下来。相关方案（vLLM 自动前缀缓存、SGLang HiCache、LMCache、llama.cpp 的 `--cache-ram` 与槽存取）在第 7 节致谢。

### 请求流程

```mermaid
flowchart TD
    C["客户端（agent 框架、脚本、其它工具）<br/>OpenAI 兼容请求，可带 session id"] --> K["kvslot-proxy :8000<br/>key = 模型指纹 + 会话 id 或稳定前缀"]
    K --> H{"和当前热槽是同一个 key？"}
    H -->|"是（热命中）"| F["转发给引擎 :8081"]
    H -->|"否"| S["先把热槽存进温层（换槽）"]
    S --> W{"温层里有精确 key<br/>或前缀相似度 ≥65% 的槽？"}
    W -->|"有"| R["把该槽恢复到引擎"]
    W -->|"没有"| D{"冷层（SSD）里有匹配的槽？"}
    D -->|"有"| P["先提回温层，再恢复到引擎"]
    D -->|"没有"| CS["冷启动：引擎从头 prefill 整段提示词"]
    P --> R
    R --> F
    CS --> F
    F --> O["流式返回答案"]
```

### 三层槽

| 层 | 位置 | 引擎/代理重启后 | 机器重启后 | 何时离开该层 |
|---|---|---|---|---|
| 热槽 HOT | 显存里的活跃会话 | —（本身就是引擎会话） | 否 | 空闲 120 秒、别的会话进来、`presave`/`archive`/`evict` |
| 温槽 WARM | `/dev/shm`（内存） | 保留 | 否 | 恢复进热槽；归档或内存超预算时按 LRU 降到冷层 |
| 冷槽 COLD | SSD（`slots-ssd`） | 保留 | 保留 | TTL 过期、LRU 淘汰，或恢复时拷回温层 |

```mermaid
stateDiagram-v2
    direction LR
    state "热 HOT · 显存里的当前会话" as HOT
    state "温 WARM · /dev/shm（内存）" as WARM
    state "冷 COLD · SSD" as COLD

    HOT --> WARM: 空闲 120 秒 / 别的会话进来 / presave
    WARM --> HOT: 下一个匹配的请求恢复它
    WARM --> COLD: 停服归档 / 温层超预算（LRU）
    COLD --> WARM: 恢复时拷回温层（promote）
    COLD --> [*]: 过期（TTL）或按 LRU 清掉
```

SSD 平时不写：温槽留在 `/dev/shm`，空闲自动降冷默认关闭；停服时调一次 `POST /v1/slots/archive` 统一落盘，其余时候只有温层内存真的超预算才写 SSD。

## 2. 核心设计

### 2.1 槽的 key 与匹配

槽的 key 由两部分组成：

- **模型指纹**（模型名/架构/上下文长度），切模型不会误用别的模型的缓存；
- 加上**会话 id**（请求体 `session` / `conversation_id`，或请求头 `x-kvslot-session`）；客户端不传，就用请求的**稳定前缀**——到第一条 user 消息为止。

匹配顺序：热槽同 key → 温层精确 key 或前缀相似度 ≥65% → 冷层同样 → 冷启动整段 prefill。短于 `KV_MIN_MATCH_CHARS`（512 字符）的提示词不做相似匹配。请求没带 system 消息时，会自动补上 `agents.json` 里该 agent 的系统提示，它也算进稳定前缀。

`KV_MATCH_RATIO` 只决定挑哪个槽，不改变实际能复用多少（见 2.3）。

### 2.2 槽的生命周期

- **热命中**：和当前热槽同 key，直接转发。
- **换槽**：别的会话进来，先把当前热槽存进温层，再恢复最匹配的槽。
- **空闲保存**：`KV_IDLE_SAVE_SEC`（默认 120 秒）内没有请求，自动把热槽存进温层。
- **预算与清理**：温层受 `KV_WARM_MAX_BYTES` 和 `MemAvailable - reserve` 双重限制，超限时按 LRU 降到冷层；冷层有容量、槽数、TTL 三重限制。
- **停服 / 关机**：`POST /v1/slots/archive` 保存热槽，并把温层全部搬到冷层。

### 2.3 复用粒度：检查点

代理是引擎外的轻量进程，只通过 HTTP 调引擎自带的会话存取接口来落盘和恢复。这个接口能给的最细状态就是**检查点**，所以一个槽带一个检查点（最深的那个）和位置 KV。

引擎里有两类状态：

- **位置部分**：注意力 K/V，每个 token 位置一份。理论上可以按任意前缀长度切。
- **递归部分**：记录「到目前为止」的递归与卷积历史，**不能倒带**。检查点是它的拷贝，每个约 118 MB 主机内存，只在读提示词的边界写入：系统提示/工具段末尾、回合边界、每 `--prompt-cache-every` 个 token。
- 恢复只能从「是新提示词前缀」的检查点续上；检查点之后的 token 即使位置 KV 还在文件里，也要重读。

为什么不用更细的单位：

| 方案 | 需要什么 | 在本项目中 |
|---|---|---|
| **检查点（采用）** | 引擎自带的会话存/取 | 引擎本来就能序列化和恢复的原子状态，带布局信息；跨重启、跨进程可用，配合补丁 `0001` 还能跨 GPU 布局，不需要分叉引擎。 |
| 逐 token / 逐块卸载 | 引擎内部在显存与主机内存之间流式搬运 KV，并能对任意位置做快照/恢复 | Strata 在 decode 时本来就在显存和主机之间搬 KV，但那是服务活跃上下文的，没有通过 HTTP 接口暴露；代理读不到引擎内存，也没法把会话切在任意 token 上。 |
| 分页块 / 块哈希前缀缓存（vLLM 那类） | 引擎内部有分页 KV 分配器、块表、引用计数；vLLM 按「父块哈希 + 块内 token」哈希完整块（默认块大小 16 token） | 需要改引擎内部；Strata 的会话接口只按整个检查点交接。 |
| 跨会话前缀树 | 多个会话之间共享 KV 块 | 同样需要引擎内部支持；代理只能选一个已存会话来恢复，不能合并或共享两个会话的 KV。 |
| 只做整段提示词精确匹配 | 整段提示词的哈希 | 对 agent 历史太脆（压缩会改写尾部）；相似匹配能挑出最接近的槽，但能复用多少仍受检查点限制。 |

带来的影响：

- 跨槽恢复要么精确续写，要么退回文件里唯一的检查点；检查点落在分叉点之后，就一个 token 都不复用（实测相似度 74% / 70% 的槽仍是 `0 reused`）。
- 调低 `KV_MATCH_RATIO` 没用，它只管挑槽，不管复用多少。
- 复用上限是「最后一个共同检查点」，不是「最后一个共同 token」。这是不动引擎的代价。
- 检查点写在哪、留几个，由引擎参数决定（`--prompt-cache`、`--prompt-cache-spread`），代理不参与，只负责存取引擎给出的那个检查点。
- 一个槽存多个检查点、块级共享都没有做，这两项需要改引擎。

## 3. 技术细节

### 3.1 槽文件与登记表

- 会话文件约 24 KB/token，10K token 约 372 MB；1M 上下文约 24 GB，所以温层放内存而不是显存。
- 温层目录 `KV_SHM_DIR`（`/dev/shm/kvslots`），冷层目录 `KV_COLD_DIR`（`<KV_MODELS_DIR>/slots-ssd`）；槽文件名沿用引擎的 `kvslot-<key>.bin`。
- 登记表 `KV_REGISTRY`（`<KV_MODELS_DIR>/kvslot/strata-registry.json`）记录每个槽的层、token 数、agent、文件、大小、最后使用时间。
- `GET /v1/slots` 只读元数据，长 prefill 期间不阻塞。

### 3.2 检查点、压缩与回改历史

- `--prompt-cache N`（默认 6）限制活跃会话里保留的检查点数，按 LRU 淘汰。长会话的中段检查点会被淘汰，所以「把历史往回改 N 个 token」的请求（如压缩）找不到合适的检查点，只能退回根检查点，几乎整段重读。
- 会话会被压缩时，给引擎加 `--prompt-cache 24 --prompt-cache-spread`：检查点从会话末尾往回铺开，近密远疏，往回改 N 个 token 大约只重读 N。每个检查点约 118 MB 主机内存（6 → 24 约多 2.1 GB），只影响主机内存和拷贝，不影响模型吞吐。

| 场景 | 复用 | 重读 | 耗时 |
|---|---|---|---|
| 79 万 token 会话，65 万 token 压缩请求，默认 6 个检查点 | 10,137 | 642,391 | 614 秒 |
| 39 万 token 会话，压缩请求踩中存活检查点 | 389,532 | 149 | 10 秒 |

### 3.3 引擎接入与预设

- 通过 Strata 的 HTTP 会话存取接口调用；预设 JSON 只读几个字段：`args`（并行参数、模型名）、`slot_save_path`、`api_key`、`model_name`。
- 引擎实际使用的槽目录，从 `<配置目录>/logs/serve-8081.log` 末尾的 `slot save/restore on: <目录>` 行读取，因为它可能和配置里的 `slot_save_path` 不一致。日志文件名写死；启动脚本命名不同时，改 `_engine_logged_slot_dir()`，或保证配置里的路径就是真实路径。
- `PRESET_CFG` 维护预设名到配置文件的映射（相对 `KV_MODELS_DIR`）；`KV_PRESET_FILE`（默认 `~/models/.model`）存当前预设名，读不到就用 `qwen4`。切换脚本不写这个文件时，设环境变量或改默认值。
- 想跳过自动探测，显式设置 `UPSTREAM_KIND=strata` 和 `UPSTREAM_PORT`。
- 以下预设会被拒绝：没配 `slot_save_path`；模型名以 `hy4-flash` 开头；没打批槽补丁却带并行/批处理参数。

### 3.4 GPU 布局

- 支持三种布局：单卡、按层拆分（`--layer-split`）、peer（从卡只缓存专家权重，整个 K/V 在主卡）。
- peer 布局和单卡一致，槽与单卡互通，不需要补丁；单卡 ↔ layer-split 会改变会话文件里记录的布局，需要 `patches/0001-cross-topology-session-reshape.patch`，恢复时在主机内存里拼回整模型、再按当前布局重新切分。
- 双卡会话文件是 v2 分阶段镜像（12-20 的引擎改动），双卡使用的 Strata 构建必须包含它。
- 代理本身不关心布局。

### 3.5 接口

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/health` | 存活检查 |
| GET | `/v1/models` | 上游模型列表 + 槽摘要 |
| POST | `/v1/chat/completions` | 转发到上游；额外字段 `agent`、`thinking`、`session`、`id_slot`（批槽偏好）；或请求头 `x-kvslot-session` |
| GET | `/v1/slots` | 槽登记表：热/温/冷槽、大小、命中数、预算（只读元数据） |
| POST | `/v1/slots/presave` | 立刻把所有热槽（不少于 `MIN_COLD_TOKENS` token）存进温层 |
| POST | `/v1/slots/archive` | 保存所有热槽，再把温层全部搬到冷层 |
| POST | `/v1/slots/evict` | 保存所有热槽，再按 LRU 清冷层 |

### 3.6 环境变量

| 变量 | 默认 | 含义 |
|---|---|---|
| `UPSTREAM_HOST` / `UPSTREAM_PORT` | `127.0.0.1` / `8080` | 引擎地址 |
| `UPSTREAM_KIND` | `auto` | `strata` 或 `llama`；`auto` 自动探测 |
| `LISTEN_HOST` / `LISTEN_PORT` | `0.0.0.0` / `8000` | 代理监听地址 |
| `AGENTS_FILE` | `~/models/kvslot/agents.json` | agent 名到系统提示的映射 |
| `KV_MODELS_DIR` | `~/models` | 预设和槽目录的根 |
| `KV_PRESET_FILE` | `<KV_MODELS_DIR>/.model` | 当前预设名所在文件 |
| `KV_SHM_DIR` | `/dev/shm/kvslots` | 温层目录 |
| `KV_COLD_DIR` | `<KV_MODELS_DIR>/slots-ssd` | 冷层目录 |
| `KV_REGISTRY` | `<KV_MODELS_DIR>/kvslot/strata-registry.json` | 槽登记表 |
| `KV_SNAP_DIR` | `<KV_MODELS_DIR>/kvslot/snaps` | 相似匹配用的提示词快照 |
| `KV_IDLE_SAVE_SEC` | `120` | 热槽空闲多少秒后存进温层 |
| `KV_WARM_IDLE_DEMOTE_SEC` | `0` | 0 = 空闲不降冷 |
| `KV_WARM_MAX_BYTES` | `40 GiB` | 温层内存预算（还受 `MemAvailable - reserve` 限制） |
| `KV_WARM_RESERVE_BYTES` | `8 GiB` | 留给引擎和系统的内存 |
| `KV_COLD_MAX_BYTES` | `60 GiB` | 冷层容量预算 |
| `KV_COLD_MAX_SLOTS` | `16` | 冷层槽数上限 |
| `KV_COLD_TTL_SEC` | `7 days` | 冷槽过期时间 |
| `KV_COLD_DISK_RESERVE` | `40 GiB` | 磁盘保留空间 |
| `KV_MATCH_RATIO` | `0.65` | 复用槽所需的最小前缀相似度 |
| `KV_MIN_MATCH_CHARS` | `512` | 短于该长度的提示词不做匹配 |
| `KV_MAINT_TICK` | `10` | 维护循环间隔（秒） |
| `SLOT_DIR` / `MIN_COLD_TOKENS` / `MAX_COLD_BYTES` / `MAX_COLD_SLOTS` / `MODEL_KEY_EXTRA` / `PROXY_LOG` | — | llama.cpp 老路径的旧设置 |

## 4. 使用

### 快速开始

需要 Python 3.8+（只用标准库）和支持会话存取的引擎。

1. 启动引擎，把会话保存目录指向温层目录（Strata 用配置里的 `slot_save_path`，`llama-server` 用 `--slot-save-path`）。
2. 创建 `agents.json`（格式见 `examples/agents.json.example`）。
3. 启动代理：

```bash
KV_MODELS_DIR=~/models \
UPSTREAM_PORT=8081 \
UPSTREAM_KIND=strata \
python3 kvslot_proxy.py
```

4. 按普通 OpenAI 接口调用（可选字段 `agent`、`thinking`、`session`）：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"your-model","agent":"default","messages":[{"role":"user","content":"你好"}]}'
```

5. 停引擎或关机前调 `POST /v1/slots/archive`（示例见 `examples/stop-hook.sh`）。

### 实测结果

不是跑分，只是参考配置（见文末附录 A：双 V100 16GB、单槽、FP16 KV、Strata 0.2.31）上的记录：

| 项目 | 结果 |
|---|---|
| 约 10K token 冷 prefill | 约 6.4 秒 |
| 恢复 10K token 的槽，双卡存 → 单卡恢复（需补丁 `0001`） | 0.71 秒；整个请求 1.3 秒 |
| 恢复 10K token 的槽，单卡存 → 双卡恢复（需补丁 `0001`） | 0.67 秒；整个请求 1.6 秒 |
| 恢复约 1.4K token 的槽 | 0.4–0.5 秒 |
| 10K token 的会话文件 | 约 372 MB（约 24 KB/token） |
| 65 万 token 会话压缩，默认 6 个检查点 | 复用 10,137 token，重读 642,391（614 秒） |
| 39 万 token 会话压缩，踩中存活检查点 | 复用 389,532 token，重读 149（10 秒） |
| 温层容量 | 125 GB 机器上 40 GiB 预算，`/dev/shm` 可放几十个长上下文槽 |
| llama.cpp 老路径（CPU、0.5B、独立测试） | 冷启动 2.68 秒 → 恢复 0.07 秒、热命中 0.05 秒（1496 / 1497 token 命中） |

#### 收益出现在哪里

代理不替代引擎自带的提示词缓存：带 `--prompt-cache 24 --prompt-cache-spread` 时，引擎自己就会在主机内存里为最多 24 个活跃会话保留检查点。下面的测量把两种情形分开。数据都来自同一台机器（双 V100 16GB、单槽、FP16 KV），且对话历史逐轮追加，保证提示词真有共同前缀。

| 场景 | 结果 |
|---|---|
| 约 7.5K token 的停放会话：冷 prefill → 从温层切回 | 4.4 秒 → 整请求 0.43 秒；紧接着再请求（热命中）0.15 秒 |
| 28 个会话 × 2 轮、每个约 4.1K token，直连引擎 8081 | 第 1 轮 74.6 秒；第 2 轮 96.6 秒，28/28 全量 prefill（工作集超过内存中保留的 24 个检查点） |
| 同样负载经代理 8000 | 第 1 轮 85.0 秒（每次切槽保存多约 0.37 秒）；第 2 轮 18.9 秒，0/28 全量 prefill（命中约 4081 / 4104 token）；总计 171.2 秒 → 103.9 秒（1.65 倍），第 2 轮 5.1 倍 |
| 3 个会话 × 3 轮、每个约 2.3K token（装得进引擎缓存） | 直连引擎第 2–3 轮 0.24–0.37 秒/请求；经代理 0.56–0.86 秒/请求（每次存取约多 0.3 秒） |

也就是说收益是有条件的：当会话不在引擎当前保留的检查点里（工作集超过 `--prompt-cache`、引擎或代理重启、槽已归档到 SSD），切回它的代价从冷 prefill 的约 4–6 秒降到恢复槽的 0.4–0.7 秒，约一个数量级。活跃会话装得进引擎缓存时，引擎本身就能命中，代理只会多出约 0.3 秒的换槽开销。

#### 并发（批槽）的负结果

真并发试过批槽，在本机的两张 V100 16GB 上都不如单槽：

| 配置 | 单流 decode token/s | 并发合计 token/s | 冷 prefill token/s |
|---|---:|---:|---:|
| 双卡单槽（现役） | 127–133 | —（串行） | 1358–1587（15.6K） |
| 双卡批槽 N=2（`"parallel": 2`、`--batch-mtp`、`patches/0002`） | 70–78 | 97–114 | 745–796（15.6K） |
| 单卡方案二（单槽，`--gpu 1`） | 89.1 | —（串行） | — |
| 单卡方案二 + `--batch 2`（控制变量） | 46.2 | 58.7 | 360（15.8K 冷） |

单卡那行是方案二配置原样、只加 `--batch 2 --batch-mtp --batch-groups 1` 的对照：专家缓存从 1947 slots 降到 963，93.8% 的路由条目落到 CPU（`CPU experts` 20.7 ms/窗口，占窗口 29.5 ms 的 70%），prefill chunk 从 4096 降到 512；双并发时引擎日志里没有出现过 2 行批窗口，两路实际是时间片交错（11.2 与 47.5 token/s）。双卡上则是每窗口 9–12 ms 固定开销（commit + emit + adapt wait）没与计算重叠，第二热槽占 3.95 GiB 显存让专家缓存从 3276 降到 2599 slots（CUDA0）、KV 显存命中从 99.6–99.8% 降到约 80%。

结论：在这两张 16GB 卡上，第二条 1M 热槽的代价（3.95 GiB 显存、每槽 20 GB 宿主内存）大于它带来的并发收益；所以仓库保留一个全速热槽、用换 KV 槽接住会话，不提供并发加速。完整数据见第 6 节与 [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md)。

### 兼容性

| 项目 | 现状 |
|---|---|
| 引擎 | 只在 Strata 0.2.31（engine 0.1.74）、Linux、CUDA 构建上测过；会话存取是引擎自带能力 |
| GPU 布局 | 单卡、layer-split、peer 均已实测 |
| 跨布局恢复 | 需要 `patches/0001-cross-topology-session-reshape.patch`（基于 0.2.31，其它版本可能要重做） |
| 批槽（并行槽） | 实验、次要：正确性可用，但实测吞吐不如单槽；见 [第 6 节](#6-次要内容与实验) |
| `llama-server` | 老路径：单热槽 + `--slot-save-path` 存取 + 冷层 LRU，无温层；次要路径 |
| 宿主机 | Linux；温层默认 `/dev/shm`，内存水位读 `/proc/meminfo`；macOS/Windows 需把温层改到普通目录并失去内存保护（未测） |

## 5. 限制

- 三层槽逻辑（温/冷分层、归档、相似匹配）只对 Strata 生效；`llama-server` 走的是单热槽 + 冷层 LRU 的简化路径。
- 复用按检查点：槽里唯一的检查点在分叉点之后时，匹配上也可能零复用；会话内复用取决于还留着的检查点（`--prompt-cache`、`--prompt-cache-spread`）。一个槽存多个检查点未实现。
- 跨布局恢复依赖补丁 `0001`，原版 Strata 没有；尚未提交上游。
- 默认只有一个热槽，请求串行，其它会话作为槽等待。批槽（`patches/0002`）仅为实验。
- 只在一种机器上验证过，不是生产级软件。

## 6. 次要内容与实验

以下内容不属于本仓库主线（面向单个引擎会话的轻量三层槽自动切换），保留是因为可用、数据有参考价值。

### 批槽（并行槽）——实验，非默认（2026-12-21）

在双 V100 16GB 上试了 `"parallel": 2`（`--batch-mtp --batch-groups 1`），每个批槽配一个热会话（`patches/0002`、`id_slot`）。正确性没问题：两路各 300 token 同时生成共 6.9 秒；第三路排队约 5.5 秒；被挤掉的槽约 0.4 秒存进温层，之后恢复 `cache_n 914`、prefill 162 毫秒；槽文件与单槽布局互通。但速度不如预期：单发 decode 约 70–78 token/s（单槽约 127–133），双发合计约 97–114 token/s，15.6K 冷 prefill 约 745–796 token/s（单槽约 1358–1587），宿主内存多占约 48 GB。为分清原因又做了单卡控制变量（方案二配置原样，只加 `--batch 2 --batch-mtp --batch-groups 1`）：单流 decode 46.2（原 89.1）、15.8K 冷 prefill 360（双卡单槽 2751）、双并发合计 58.7，专家缓存 1947 → 963 slots、93.8% 路由条目落 CPU、prefill chunk 4096 → 512。结合双卡日志，主导项是第二热槽的显存/宿主内存代价挤掉专家缓存与 prefill 缓冲，加上批路径单流窗口 9–12 ms 的固定开销；补丁和代理不在 decode 路径上。代理保留了按槽存取的能力，默认仍用单槽。完整数据见 [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md)。

### llama.cpp 老路径（2026-12-21）

用现成的 `llama-server`（CPU、0.5B 模型、独立端口 18000/18081、临时目录）实测：切换 agent 时保存槽（约 18 MB / 1498 token）；切回来 0.07 秒恢复，命中 1496 token（冷启动 2.68 秒）；同一 agent 再请求热命中 0.05 秒。槽直接落在 `--slot-save-path`，没有 `/dev/shm` 温层和归档步骤。

## 7. 补丁、许可与致谢

- `patches/0001-cross-topology-session-reshape.patch`：单卡 ↔ 双卡 layer-split 的会话重排。修改的是 Strata 自身代码（MIT，见 `LICENSE-Strata` 与 `patches/NOTICE.md`）。
- `patches/0002-batch-slot-session.patch`：实验性的按批槽会话存取（`SAVE <slot> <path>`、`RESTORE <slot> <path>`、`/slots/<n>?action=save|restore`、聊天请求可选 `id_slot`），保留用于复现和调优，不是推荐配置。
- 在 Strata 0.2.31 源码树内用 `git apply -p1`（或 `patch -p1`）打补丁。
- 本仓库代码：MIT（见 `LICENSE`）。
- 引擎：[Strata](https://github.com/Niko1221/Strata)，作者 Niko1221 与贡献者。设计参考了 LMCache、SGLang HiCache 以及 llama.cpp 的 `--cache-ram` 与槽存取。

## 附录 A · 参考配置（测试机与参数）

### A.1 机器、引擎与现有架构

| 项目 | 值 |
|---|---|
| CPU / 内存 | Intel Xeon E5-2686 v4（18 核 36 线程）；125 GB；`/dev/shm` 63 GB |
| GPU | 2× Tesla V100-SXM2-16GB，驱动 580.196.07；NVLink 报未启用（layer split 走 PCIe） |
| 系统 / CUDA | Ubuntu 24.04.5 LTS，内核 6.8.0-155；nvcc 12.0 |
| 引擎 | Strata 0.2.31（engine 0.1.74），arch `qwen4exp_q4_lite` |
| 现有架构 | 显存里一个热会话；`kvslot-proxy` 三层 KV 槽（热 显存 / 温 `/dev/shm/kvslots` / 冷 `~/models/slots-ssd`）；引擎 `--prompt-cache 24 --prompt-cache-spread` |
| 模型（现役） | Qwen4-35B-A3B UD-Q8，model id `qwen4-35b-a3b-ud-q8`（trunk40 q8 + PLE q8 + expert-profile + MTP runtime） |
| 引擎参数（现役） | `--max-context 1048576 --kv fp16 --kv-resident 20480 --prefill 2048 --prefill-pipe 1024 --pipeline-windows 2 --spec 4 --prompt-cache 24 --prompt-cache-spread --conversation-cache-mib 32000 --expert-cache auto --vram-reserve-mib 300 --ple-io ram --layer-split auto --vision` |
| 代理参数 | `UPSTREAM_PORT=8081`、`MIN_COLD_TOKENS=512`、温层预算 40 GiB（保留 8 GiB）、空闲 120 秒自动存槽 |

### A.2 方案预设与实测速度

本机口径：7.2K token 提示词（带随机 nonce）、开思考、生成 200 token、temperature 0，2 暖 + 5 跑取中位。客户端口径（客户端章节）：另一台客户端发起、11000 字真实章节、5 跑取中位。

| 预设 | 模型 / KV | 布局与关键参数 | decode token/s | prefill token/s | 备注 |
|---|---|---|---:|---:|---|
| 方案一 `qwen4`（现役） | Qwen4-35B-A3B UD-Q8，1M FP16 KV | 双卡 layer split auto [0,1]；`--prefill 2048 --pipeline-windows 2 --prefill-pipe 1024 --kv-resident 20480 --spec 4` | **163.0** | **1528.5** | 客户端章节 123.8 / 1651.4；草稿接受 64.1%；hard 16 题 15/16 |
| 方案二 `qwen4-single` | 同上 | 单卡 `--gpu 1`（x16） | **89.1** | **1106.1** | 客户端 74.6 / 1205.6；64.8% |
| 方案三 `qwen38` | Qwen3.8-Flash-Next IQ4_XS，256K FP16 KV | 双卡 peer [1,0]；`--prefill 8192` | **63.5** | **1600.7** | 客户端 61.1 / 1663.3；68.9%；16/16 |
| 方案四 `qwen38-single` | 同上 | 单卡 `--gpu 1`（x16），无 peer | **46.5** | **1311.3** | 客户端 44.9 / 1418.3；64.4% |
| Q4 单卡（历史，12-15/18） | Qwen4-35B-A3B AD-Q4_K_M（q4_lite），512K int8 KV | 单卡 `--gpu 1`；`--prefill 4096 --kv-resident 20480 --spec 4` | **145.9** | **2477.9** | 官方 bench（32K ctx）：chat 135.7 / agent 152.0；4K 2435、16K 2771；草稿 57.0% |
| Q4 双卡（历史，12-18） | 同上 | 双卡 layer split；`--kv int8 --spec 4` | **155.8–164.3** | **2835–3202** | 1 暖 + 3 跑；peer 模式 128.2 / 2470.3 |

两行 Q4 是更早用较短流程测的（1 暖 + 3 跑、7.9K 提示），上下文设置也不同（512K / 1M），只能当作同一量级参考，不是四档预设的严格对照：Q4 的 decode 与 Q8 相当，prefill 更高（int8 KV、包更小、`--prefill 4096`）。

### A.3 时延数据的测法

| 项目 | 值 |
|---|---|
| 负载 | 对话历史逐轮追加（assistant 回复 + 新 user 消息），保证提示词真有共同前缀 |
| 请求 | `chat_template_kwargs.enable_thinking=false`、temperature 0、`max_tokens` 16、非流式；时延为客户端 wall clock |
| 隔离 | baseline 与代理使用不同的提示词前缀 tag，避免引擎内存中的检查点在两次测试间串扰 |
| 槽文件实测大小 | 4.1K token → 230,818,728 B；18.2K token → 367,682,112 B |

### A.4 批槽对照（同机、同模型、同口径）

| 配置 | 单流 decode token/s | 双并发合计 token/s | 冷 prefill token/s | 专家缓存 | 备注 |
|---|---:|---:|---:|---|---|
| 双卡单槽（现役 `qwen4`） | 163.0（7.2K 口径） | —（串行） | 1528.5（7.2K）/ 2751（15.6K） | 3276 / 10.20 GiB | 生产配置 |
| 双卡批槽 `"parallel": 2` | 70–78 | 97–114 | 745–796（15.6K） | 2599（CUDA0）/ 8.09 GiB | `patches/0002`，宿主 +48 GB |
| 单卡方案二 `qwen4-single` | 89.1 | —（串行） | 1106.1（7.2K） | 1947 / 6.06 GiB | `--gpu 1` |
| 单卡批槽（方案二 + `--batch 2`） | 46.2（3 跑 46.2/46.2/45.7） | 58.7（11.2 + 47.5） | 304.2（7.2K）/ 360（15.8K 冷） | 963 / 3.00 GiB | 控制变量；chunk 4096 → 512，93.8% 路由落 CPU |
