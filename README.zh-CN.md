# kvslot-proxy（中文说明）

**在会话之间换 KV 缓存，而不是重新 prefill。** 一个放在本地 `llama-server` /
[Strata](https://github.com/Niko1221/Strata) 引擎前面的 OpenAI 兼容代理：不在生成中的会话
把 KV 缓存停在内存或 SSD 里，下一轮到来时半秒左右换回来——让单会话引擎在家用硬件上也有
多会话并发的体感。

[English](README.md) | 中文

**一览**

| | |
|---|---|
| **是什么** | 一个单文件 Python 代理（只用标准库），夹在客户端和引擎之间；客户端看到的是普通的 OpenAI `/v1/chat/completions` 接口。 |
| **能干什么** | 会话空闲或被顶掉时把当前 KV 缓存存成槽；新请求来了挑最匹配的槽恢复；管理**热（显存）/ 温（内存）/ 冷（SSD）**三层，带预算和清理。 |
| **为什么这样做** | 家用服务器的显存买不起批处理引擎那种并发；把并发放到会话层，显存专供一段长上下文，而便宜的 DDR3 内存能常驻几十个长上下文槽。 |
| **跑在哪** | Ubuntu、双 V100 16GB、X99 主板、125 GB DDR3、Strata 0.2.31。单机验证，不是生产级软件。 |
| **兼容引擎** | **Strata**（0.2.31，Linux/CUDA）：三层槽全部功能，单卡、layer-split、peer 双卡都支持。批槽（`patches/0002`）是实验功能：正确性可用，但实测吞吐没有提升（见下文与 `docs/attempt-batch-slots-20261221.md`）。**llama.cpp `llama-server`**：老路径已实测可用（单热槽 + 存/取到磁盘槽，无温层）。 |

**关键数字**（同机实测；除注明外提示词约 10K token）：

- 从零 prefill 约 **6.4 秒** → 恢复一个存好的槽约 **0.7 秒**（整个请求 1.3 秒）
- 65 万 token 的 agent 会话做压缩、引擎用默认检查点数时只复用 10,137 token、重读 642,391
  （**614 秒**）；同类操作踩中存活检查点（39 万 token 那次）复用 389,532、重读 149（**10 秒**）
- 以 DDR3 的价格，`/dev/shm` 里能常驻几十个长上下文槽

## 能干什么

- **换会话只花一次换页，不是一次 prefill。** 每个存下来的会话——主 agent、子代理、另一个
  客户端——都是一个槽；新请求自动续上对的那个。
- **三层、默认值合理。** 热层是引擎当前的活跃会话（显存）；温层是 `/dev/shm`（内存，引擎
  或代理重启不丢，机器重启丢）；冷层是 SSD（重启不丢，受 LRU + 过期时间 + 容量预算约束）。
- **对 SSD 友好。** 温槽平时留在内存；停服或关机时调一次 `POST /v1/slots/archive` 才写一次
  SSD，或者温层内存真的超预算时才搬。
- **认模型。** 槽按模型指纹分开存，切模型不会恢复成别的模型的缓存。
- **可观测。** `GET /v1/slots` 只读元数据，长 prefill 期间也不阻塞；每个动作都有日志。
- **好跑。** 一个 Python 文件，不依赖第三方库。

| 场景 | 行为 |
|---|---|
| 新请求进来 | 先按「模型指纹 + key（会话 id 或稳定前缀）」精确匹配；否则找温/冷层里前缀相似度 ≥65% 的槽恢复。 |
| 热会话空闲 120 秒 | 自动存进温层。 |
| 别的会话要占热槽 | 先把上一段会话存进温层（switch），再恢复最匹配的槽。 |
| 服务停止 / 机器关机 | `POST /v1/slots/archive`：保存热槽，把温层全部搬到冷层。 |
| 温层内存超预算 | 最久没用的温槽挪到冷层。 |

## 它是怎么工作的

一次请求在代理里的走向：

```mermaid
flowchart TD
    C["客户端（agent 框架、脚本、其它工具）<br/>OpenAI 兼容请求，可带 session id"] --> K["kvslot-proxy :8000<br/>算 key = 模型指纹 + 会话 id 或稳定前缀"]
    K --> H{"和当前热槽是同一个 key？"}
    H -->|"是（热命中）"| F["转发给引擎 :8081"]
    H -->|"否"| S["先把热槽存进温层（switch）"]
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

槽在三层之间的流转：

```mermaid
stateDiagram-v2
    direction LR
    state "热 HOT · 显存里的当前会话" as HOT
    state "温 WARM · /dev/shm（内存）" as WARM
    state "冷 COLD · SSD" as COLD

    HOT --> WARM: 空闲 120 秒 / 别的会话来占热槽 / presave
    WARM --> HOT: 下一个匹配的请求恢复它
    WARM --> COLD: 停服归档 / 温层超预算（LRU）
    COLD --> WARM: 恢复它时先拷回温层（promote）
    COLD --> [*]: 过期（TTL）或按 LRU 清掉
```

请求的 key = 模型指纹 + 客户端给的会话 id（请求体 `session` / `conversation_id` 或请求头
`x-kvslot-session`）；客户端没给，就用请求的**稳定前缀**：从开头到第一条 user 消息为止。
恢复成功后，引擎从槽续上，不再从头 prefill。

## 为什么这样设计

家用服务器显存有限，而 agent 负载同时往三个方向拉：**大上下文窗口**（agent 会话很长，
硬截断会掉质量）、**输出速度**（流式吐字得让人或 agent 循环等得住）、**多会话并发的体感**
（主 agent、子代理、起标题的请求交错到达）。

vLLM 这类批处理引擎靠「把多条序列同时留在显存里」获得并发——这会成倍放大 KV 内存，恰恰
是这类机器最先见底的资源，能装下的上下文窗口也会变小。这套方案走另一条路：引擎**一次只
服务一条序列**，全速跑、整个上下文窗口放进显存；并发放到会话层面解决。不在生成中的会话
不占 GPU——它的 KV 缓存作为一个槽停在内存（或 SSD）里，下一轮到来时 0.4–0.8 秒就换回来
（按下面实测的槽大小）。agent 的流量天生是阵发的：一次模型调用，然后工具执行或用户回复，
再下一次调用。所以用「换槽」代替「重新 prefill」（几秒到几分钟），交错会话的体感已经接近
批处理服务，而显存始终留给一段长上下文。

X99 这类平台的长处正好在内存层：DDR3 极其便宜，125 GB 内存可以常驻很多个长上下文槽
（`/dev/shm`）——同样的容量换成显存价格完全不可行。

## 快速开始

需要 Python 3.8+（只用标准库），以及支持会话保存/恢复的引擎。三层槽逻辑目前只对 Strata
生效（见下方「适用范围」）。

1. 启动引擎，把会话保存目录指向温层目录（Strata 改配置里的 `slot_save_path`；
   llama.cpp 用 `--slot-save-path`）。
2. 建一个 `agents.json`（格式见 `examples/agents.json.example`）。`agent` 是一个名字加一段
   系统提示；请求里没有 system 消息时，会把 agent 的系统提示补在最前面（因而也成为槽 key
   里稳定前缀的一部分）。
3. 启动代理：

```bash
KV_MODELS_DIR=~/models \
UPSTREAM_PORT=8081 \
UPSTREAM_KIND=strata \
python3 kvslot_proxy.py
```

4. 像普通 OpenAI 接口一样调用，多两个可选字段 `agent`、`thinking`（或请求头
   `x-kvslot-session` / 请求体 `session` 指定会话）：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"your-model","agent":"default","messages":[{"role":"user","content":"你好"}]}'
```

5. 停引擎或关机前调 `POST /v1/slots/archive`（示例见 `examples/stop-hook.sh`）。

## 兼容性与复现能力

**代理本体：依赖很轻。** 一个 Python 文件，Python 3.8+，只用标准库——不用 pip 装包、不开子
进程、不调外部命令。对系统的假设只在温层和预算上：温层默认在 `/dev/shm`（Linux 的 tmpfs，
重启清空）；可用内存从 `/proc/meminfo` 读，读不到就只用静态预算；磁盘余量读不到就按冷层上限
算。所以它不是只能在某台机器上跑，拷走就能用；只是在没有 `/dev/shm`、`/proc/meminfo` 的系统
（macOS / Windows）上得把温层指到普通目录，内存水位保护也没了，而且没测过。

**引擎侧才是挑环境的地方。**

| 项目 | 现状 |
|---|---|
| 引擎版本 | 只在 Strata 0.2.31（engine 0.1.74）、Linux、CUDA 构建上测过。会话存取是引擎自带能力，代理只调它的 HTTP 接口 |
| 双卡两种跑法 | 按层拆分（`--layer-split`）和 peer（从卡只缓存专家权重、K/V 全在主卡）两种双卡方案都支持、都已实测。双卡会话文件是 v2 分阶段镜像（我们 12-20 的引擎改动），换别的 Strata 构建时确认带上 |
| 单卡 ↔ 双卡互认 | 需要 `patches/0001-cross-topology-session-reshape.patch`（按 0.2.31 源码制作，其它版本可能要重做） |
| 跨槽复用 | 按检查点，槽文件只带一个检查点（见下文「踩过的坑」） |
| 批槽（并行槽） | **实验功能：能跑，但我们实测没有更快。** 打上 `patches/0002-batch-slot-session.patch`、配 `"parallel": N`（或 `--batch N`）后，代理给每个批槽各维护一个热会话，最多 N 个会话在显存里并发，超出的请求排队等空槽。但在双 V100 机器上，单发速度和双发总吞吐都不如单槽方案，所以默认仍是单槽。实测数据见 [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md)。没打补丁的引擎在 `--batch` 下拒绝会话存取，代理退回「被判为不支持」的老行为 |
| 被拒绝的预设 | 没配 `slot_save_path` 的、模型名以 `hy4-flash` 开头的，以及没打批槽补丁却带并行/批处理参数的预设 |
| llama.cpp | 老路径可用（已用 `llama-server` + 0.5B 模型实测）：一个热槽 + `--slot-save-path` 存/取 + 磁盘槽 LRU；没有温层（存下来的槽直接落盘），三层槽还没接 |

**批槽尝试与结果（2026-12-21）**：我们在双 V100 16GB 上试了 `"parallel": 2`（`--batch-mtp --batch-groups 1`），每个批槽各配一个热会话。机制本身是通的——两路各 300 token 同时生成，总共 6.9 秒；第三路排队约 5.5 秒；被挤掉的槽约 0.4 秒存进温层，之后恢复 `cache_n 914`、prefill 162 毫秒；槽文件与单槽布局互通。**但速度不及预期**：单发 decode 约 70–78 token/s（单槽约 127–133），双发合计约 97–114 token/s，15.6K 冷 prefill 降到约 745–796 token/s（单槽约 1358–1587），宿主内存还多占约 48 GB。**目前不确定这是补丁/代理按槽处理的问题，还是该引擎批调度本身的每窗口固定开销**；引擎日志显示后者至少占一部分。因此**不推荐作为默认配置**，现役仍用单槽；补丁与代理的批槽支持保留供继续实验。完整数据与三条候选原因见 [`docs/attempt-batch-slots-20261221.md`](docs/attempt-batch-slots-20261221.md)。空闲自动保存、`presave`/`archive`/`evict` 都按槽逐个处理（只存不少于 `MIN_COLD_TOKENS` token 的槽）。

**llama.cpp 实测（2026-12-21）**：拿现成的 `llama-server` 在独立端口（18000 / 18081）、临时
目录、CPU 跑 0.5B 小模型，没碰现役配置。四轮请求：切换 agent 时自动保存槽（约 18 MB /
1498 token）；切回来 0.07 秒恢复、1496 token 直接命中（冷启动那次 2.68 秒）；同一 agent 再
请求走热命中 0.05 秒。也就是说「换会话只换页，不重新 prefill」在 llama.cpp 上同样成立，只是
槽直接落在 `--slot-save-path` 目录，没有 `/dev/shm` 温层和归档这一步。

**复现时要按你的环境改的约定**（都在 `kvslot_proxy.py` 里，改动量很小）：

- `PRESET_CFG`：预设名 → 配置文件（相对 `KV_MODELS_DIR`），默认是 Qwen 那几个
  （`strata-qwen4/strata.json` 等）。换模型或换名字改这张表。
- `KV_PRESET_FILE`（默认 `~/models/.model`）：里面写着当前预设名，读不到就用 `qwen4`。切换
  脚本不写这个文件的话，设这个环境变量或直接改默认值。
- 预设配置 JSON 只读这几个字段：`args`（判断有没有并行参数、取模型名）、`slot_save_path`、
  `api_key`、`model_name`。不用 Strata 原样的 `strata.json` 的话，给一份同结构的文件即可。
- 引擎日志：代理会去 `<配置目录>/logs/serve-8081.log` 末尾找 `slot save/restore on: <目录>`，
  因为引擎实际用的槽目录可能和配置里写的不一样。日志文件名是写死的；你的启动脚本日志命名不
  同，要么改 `_engine_logged_slot_dir()`，要么保证配置里的 `slot_save_path` 就是真实路径。
- 不想让它自动猜：用 `UPSTREAM_KIND=strata`、`UPSTREAM_PORT=...` 显式指定。

**结论**：代理本体容易搬；难搬的是引擎构建（Strata 0.2.31 + 本机双卡的引擎改动）和上面几处
目录、命名约定。在一台新机器上复现：准备同样的 Strata 构建（或任意能存/取会话的版本），配一
份 `strata.json` 同结构的预设配置，改 `PRESET_CFG` / `KV_PRESET_FILE` / 日志路径就能跑。单卡
+ 没改动过的原版 Strata 理论上也行（会话存取是引擎自带功能），但我们没在那套组合上实测。

## 踩过的坑与关键技术细节

### 复用是按检查点的，不是逐 token 的

- 引擎状态分两部分：**位置部分**（注意力 KV，每个 token 位置一份）和**递归部分**（描述
  「到目前为止」的递归与卷积历史，不能倒带）。**检查点**就是递归部分的一份拷贝，每个约
  118 MB 主机内存，只在读提示词经过边界时写（系统提示/工具段末尾、回合边界、每
  `--prompt-cache-every` 个 token）。
- 恢复只能从一个「是新提示词前缀」的检查点续上；该检查点之后的 token 即使位置 KV 还在文
  件里也要重读。
- 一个保存的会话文件只带**一个**检查点（最深的那个）。所以跨槽恢复要么是精确续写，要么
  退回那一个检查点；如果检查点在新提示词分叉点之后，就一个 token 都不复用。实测：相似度
  74% 和 70% 匹配上的槽，恢复后仍然是 `0 reused`。
- 所以**调低 `KV_MATCH_RATIO`（65%）没用**：它只决定挑中哪个槽，不决定能复用多少。

### 会话内压缩 / 回改历史需要更多检查点

- 会话内保留的检查点数量是 `--prompt-cache N`（默认 6），默认按 LRU 淘汰。长会话里中段检
  查点会被淘汰，于是「把历史往回改 N 个 token」的请求（比如压缩）找不到 ≤ 自己长度的检
  查点，退回根检查点、几乎整段重读。实测 79 万 token 的会话：65 万 token 的压缩请求只复
  用 10,137 token，重读 642,391（614 秒）。
- 会话会被压缩时，给引擎加 `--prompt-cache 24 --prompt-cache-spread`：检查点从会话末尾往
  回铺开（近密远疏），往回改 N 个 token 大约重读 N。每个检查点约 118 MB 主机内存（6 → 24
  约 +2.1 GB）；只影响主机内存和拷贝，不影响模型吞吐。
- 压缩请求踩中存活检查点时（39 万 token 那次）复用 389,532 token，重读 149（10 秒）。

```mermaid
flowchart TB
    Q["一个往回改尾部 N 个 token 的请求<br/>（比如压缩）能从哪里续上？"]
    Q --> A["默认 --prompt-cache 6，LRU 淘汰<br/>中段检查点被淘汰，请求末尾又早于<br/>还活着的那几个 → 退回根检查点"]
    Q --> B["--prompt-cache 24 --prompt-cache-spread<br/>检查点从会话末尾往回铺开<br/>往回改 N 个 token 大约只重读 N"]
    A --> A1["实测 65 万 token 压缩：<br/>复用 10,137 + 重读 642,391 = 614 秒"]
    B --> B1["实测 39 万 token 压缩：<br/>复用 389,532 + 重读 149 = 10 秒"]
```

### 单卡与双卡：为什么需要一个补丁

- 服务器有两张 GPU：大预设把模型按层拆到两张卡上（`--layer-split`）；小预设（或要把一张
  卡腾出来干别的）单卡跑。
- 还有一种 peer 跑法：从卡只缓存专家权重，整个 K/V 都在主卡，布局和单卡一样，所以 peer
  的槽与单卡槽互通，不需要补丁；只有单卡 ↔ layer-split 这种换布局才需要补丁。
- 引擎把 GPU 布局写进会话文件，恢复时布局对不上就拒绝。同一台机器会在预设之间切（单卡 ↔
  按层拆分），于是单卡存的槽在 layer-split 双卡下用不了、反之亦然。
- `patches/0001-cross-topology-session-reshape.patch` 在恢复时把各段在主机内存里拼回整模
  型、再按当前实际布局重新切分，单卡存的会话可以在双卡上恢复，反之亦然。代理本身不关心
  布局——只有这种跨布局恢复才需要这个补丁。

### 几条小经验

- **正常运行期间不写 SSD。** 温槽住在 `/dev/shm`；空闲降冷默认关闭
  （`KV_WARM_IDLE_DEMOTE_SEC=0`）；停服时一次 archive 全部搬到冷层。
- **匹配上的槽也可能一个 token 都不复用。** 看引擎日志的 `prompt X = Y reused + Z read`，
  别假设恢复就等于整段复用。
- **引擎在 prefill 时别去探它。** 长 prefill 会阻塞引擎自己的接口；`/v1/slots` 只读代理
  元数据。
- **槽文件很大**：约 24 KB/token，10K token 约 372 MB。内存和 SSD 预算要按这个算。

## 实测成果

不是跑分，只是这台机器上的实测（除注明外 Strata、FP16 KV、未量化 KV）：

| 项目 | 结果 |
|---|---|
| 无缓存冷算（约 10K token） | 约 6.4 秒 |
| 双卡存的槽 → 单卡恢复（需要补丁，10K token） | 恢复 0.71 秒，整个请求 1.3 秒 |
| 单卡存的槽 → 双卡恢复（需要补丁，10K token） | 恢复 0.67 秒，整个请求 1.6 秒 |
| 约 1.4K token 的槽恢复 | 0.4–0.5 秒 |
| 10K token 的会话文件 | 约 372 MB（约 24 KB/token） |
| 65 万 token 会话，压缩轮，默认 6 个检查点 | 复用 10,137 token，重读 642,391（614 秒） |
| 39 万 token 会话，压缩轮踩中存活检查点 | 复用 389,532 token，重读 149（10 秒） |
| 温层容量 | 125 GB 机器上 40 GiB 预算——`/dev/shm` 里几十个长上下文槽 |
| llama.cpp 老路径（CPU、0.5B，独立测试） | 冷启动 2.68 秒 → 恢复 0.07 秒、热命中 0.05 秒（1496 / 1497 token 命中） |

## 接口

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/health` | 存活检查 |
| GET | `/v1/models` | 上游模型列表 + 槽摘要 |
| POST | `/v1/chat/completions` | 转发到上游；多几个可选字段 `agent`、`thinking`、`session`、`id_slot`（批槽偏好）；或请求头 `x-kvslot-session` |
| GET | `/v1/slots` | 槽登记表：热/温/冷槽、大小、命中数、预算（只读元数据，不阻塞） |
| POST | `/v1/slots/presave` | 立刻把所有热槽（不少于 `MIN_COLD_TOKENS` token 的）存进温层 |
| POST | `/v1/slots/archive` | 保存所有热槽，再把所有温槽搬到冷层（停服/关机用） |
| POST | `/v1/slots/evict` | 保存所有热槽，再按 LRU 清冷层 |

## 环境变量

常用项（完整表格见英文 `README.md`）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `UPSTREAM_HOST` / `UPSTREAM_PORT` | `127.0.0.1` / `8080` | 引擎地址 |
| `UPSTREAM_KIND` | `auto` | `strata` 或 `llama`；`auto` 自动问引擎 |
| `LISTEN_HOST` / `LISTEN_PORT` | `0.0.0.0` / `8000` | 代理监听地址 |
| `KV_MODELS_DIR` | `~/models` | 预设和槽目录的根 |
| `KV_SHM_DIR` | `/dev/shm/kvslots` | 温层目录 |
| `KV_COLD_DIR` | `<KV_MODELS_DIR>/slots-ssd` | 冷层目录 |
| `KV_IDLE_SAVE_SEC` | `120` | 热会话空闲多少秒后存进温层 |
| `KV_WARM_IDLE_DEMOTE_SEC` | `0` | 0 = 空闲不降冷到 SSD |
| `KV_WARM_MAX_BYTES` | `40 GiB` | 温层内存预算（还受 `MemAvailable - reserve` 限制） |
| `KV_COLD_MAX_BYTES` / `KV_COLD_MAX_SLOTS` / `KV_COLD_TTL_SEC` | `60 GiB` / `16` / `7 days` | 冷层预算、槽数上限、过期时间 |
| `KV_MATCH_RATIO` | `0.65` | 相似匹配的最小前缀比例 |
| `KV_MIN_MATCH_CHARS` | `512` | 短于这个字符数的提示词不参与匹配 |

预设名与配置路径在代码里 "strata smart KV tiers" 一节的 `PRESET_CFG`，按自己的环境改。

## 适用范围与已知限制

- **三层槽逻辑（温/冷分层、归档、相似度匹配）目前只在上游是 Strata 时生效。**
  `llama-server` 上游走的是较简单的老路径：一个热槽 + 用 llama.cpp 自带的
  `/slots/:id?action=save|restore|erase` 手动存取 + 冷层 LRU。把三层槽也接到 llama.cpp
  还没做。
- **热槽：默认单槽；每批槽一个仅作实验**：单槽引擎仍是请求串行；打上 `patches/0002` 并配 `"parallel": N` 后有 N 个热槽、最多 N 个请求并发，机制可用，但实测比单槽慢（见 `docs/attempt-batch-slots-20261221.md`）。
- **跨卡型复用**（单卡存的会话给双卡恢复，反之亦然）需要打 `patches/` 里的引擎补丁，
  原版 Strata 还没有。还没提交给上游，如果开了 issue/PR 会在这里补链接。
- **恢复是按检查点的**：保存的槽只带一个检查点，匹配上的槽可能一个 token 都复用不了（如
  果检查点在分叉点之后）；会话内的收益取决于还留着的检查点（`--prompt-cache`、
  `--prompt-cache-spread`）。见上文「踩过的坑与关键技术细节」。
- 只在 **Linux、CUDA 构建、Strata 0.2.31（engine 0.1.74）** 上测过；只在一种机器上验证，
  不是生产级软件。

## 补丁与许可

- `patches/0001-cross-topology-session-reshape.patch`、`patches/0002-batch-slot-session.patch`：
  对 Strata 自身代码的修改（Strata 为 MIT 许可，见 `LICENSE-Strata` 与 `patches/NOTICE.md`）。
  `0002` 是实验性改动，让会话存取按批槽进行（`SAVE <slot> <path>` / `RESTORE <slot> <path>`、
  `/slots/<n>?action=save|restore`、聊天请求可选 `id_slot`），代理借此给每个批槽各养一个热会话；
  保留它是为了复现和继续调优，不是推荐配置（见 `docs/attempt-batch-slots-20261221.md`）。
- 本仓库代码：MIT（见 `LICENSE`）。

## 致谢

- [Strata](https://github.com/Niko1221/Strata) 作者 Niko1221 与贡献者——本工具基于它开发并实测。
- 社区里的思路（LMCache、SGLang HiCache、llama.cpp 的 `--cache-ram` 与槽存取）在设计时给了很多参考。
