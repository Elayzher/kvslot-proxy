# kvslot-proxy（中文说明）

一个放在本地 `llama-server` / [Strata](https://github.com/Niko1221/Strata) 引擎前面的
OpenAI 兼容代理：让 KV 缓存槽在请求、agent、模型切换和重启之间活下来——
**热**槽在显存，**温**槽在内存（`/dev/shm`），**冷**槽在 SSD。

> **先说清楚**：这是一个业余项目。我不是程序员，需求和大方向是我提的，代码是 AI 助手
> 帮我一起写的，试了很多次才跑通。README 和代码都会比较粗糙。只在一种机器上测过：
> 家用服务器（Ubuntu、两张 V100 32GB、老 X99 主板、125 GB 内存），跑 Strata 0.2.31。
> 它不是生产级工具。

## 它想解决什么问题

本地模型一次只服务一个会话时，每换一个会话 / agent，KV 缓存就丢了，下一次请求要把同样
的提示词重新算一遍（prefill）。我这边 10K token 的提示词算一遍约 6 秒，恢复一个存好的槽
约 0.7 秒。引擎自己能存、能恢复槽，但没人决定**什么时候存**、新提示词**该匹配哪个槽**、
槽**该放哪一层**。这个代理就是补这一层：

- **热（HOT）**：引擎当前会话，在显存里（单槽，请求串行处理）。
- **温（WARM）**：`/dev/shm` 里的会话文件（内存）。槽平时就待在这层；引擎或代理重启不丢，
  机器重启才丢。
- **冷（COLD）**：SSD 上的会话文件。重启不丢，有容量、数量和过期时间限制。

它自己会做的事：

| 场景 | 行为 |
|---|---|
| 新请求进来 | 先按「模型指纹 + 稳定前缀」精确匹配；否则找温/冷层里前缀相似度 ≥65% 的槽恢复，引擎只算尾部。 |
| 热会话空闲 120 秒 | 自动存进温层。 |
| 服务停止 / 机器关机 | 调一次 `POST /v1/slots/archive`：保存热槽，把温层全部搬到冷层。**平时不写 SSD**，温槽一直留在内存里，减少 SSD 磨损。 |
| 温层内存超预算 | 最久没用的温槽挪到冷层。 |
| 切换模型 / 预设 | 槽按模型指纹分开存，不会串到别的模型上。 |

## 快速开始

需要 Python 3.8+（只用标准库），以及支持会话保存/恢复的引擎。三层槽逻辑目前只对 Strata
生效（见下方「适用范围」）。

1. 启动引擎，把会话保存目录指向温层目录（Strata 改配置里的 `slot_save_path`；
   llama.cpp 用 `--slot-save-path`）。
2. 建一个 `agents.json`（格式见 `examples/agents.json.example`）。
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

接口、环境变量和默认值的完整表格见英文 `README.md`。

## 我机器上的数字

不是跑分，只是我这台机器上的实测（Strata、FP16 KV、未量化 KV），提示词约 10K token：

| 场景 | 结果 |
|---|---|
| 无缓存冷算 | 约 6.4 秒 |
| 双卡存的槽 → 单卡恢复 | 恢复 0.71 秒，整个请求 1.3 秒 |
| 单卡存的槽 → 双卡恢复 | 恢复 0.67 秒，整个请求 1.6 秒 |
| 约 1.4K token 的提示词 | 恢复 0.4–0.5 秒 |
| 10K token 的会话文件 | 约 372 MB |

## 适用范围（能用的 / 不能用的）

- **三层槽逻辑（温/冷分层、归档、相似度匹配）目前只在上游是 Strata 时生效。**
  `llama-server` 上游走的是较简单的老路径：一个热槽 + 用 llama.cpp 自带的
  `/slots/:id?action=save|restore|erase` 手动存取 + 冷层 LRU。把三层槽也接到 llama.cpp
  是我想做的下一步，但还没做。
- **单热槽、请求串行**：适合一个人（或一个 agent 框架）一次用一个模型。
- **跨卡型复用**（单卡存的会话给双卡恢复，反之亦然）需要打 `patches/` 里的引擎补丁，
  原版 Strata 还没有。还没提交给上游，如果开了 issue/PR 会在这里补链接。
- 只在 **Linux、CUDA 构建、Strata 0.2.31（engine 0.1.74）** 上测过。

## 补丁与许可

- `patches/0001-cross-topology-session-reshape.patch`：对 Strata 自身会话缓存代码的修改
  （Strata 为 MIT 许可，见 `LICENSE-Strata` 与 `patches/NOTICE.md`）。
- 本仓库代码：MIT（见 `LICENSE`）。

## 致谢

- [Strata](https://github.com/Niko1221/Strata) 作者 Niko1221 与贡献者——本工具基于它开发并实测。
- 社区里的思路（LMCache、SGLang HiCache、llama.cpp 的 `--cache-ram` 与槽存取）在设计时给了很多参考。
