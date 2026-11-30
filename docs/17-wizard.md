# 阶段 14：终端向导（whiten-setup）

PLAN 的验收：删 `.env` 重跑能完整引导；错误 Key 被拒绝且可重试；Key 不出现在
日志 / `.pi` / 命令行。

这一阶段把 `whiten-setup` 从占位变成可用工具，另加 `whiten_worker.prefetch` 负责
权重下载与校验。全部交互在终端完成，不打开浏览器。

## 1. 子命令

| 子命令 | 行为 |
|---|---|
| `check` | Python 3.12 / Node >= 20 / cargo / 磁盘余量，缺什么给安装指引；有硬失败退出 1 |
| `deps` | 建 `.venv`（优先 uv，失败回退 `python -m venv`），再装 `worker/requirements.txt` |
| `prefetch` | 调 `python -m whiten_worker.prefetch`；`--check` 只查、`--include-ground` 才拉开放词汇模型 |
| `config` | 交互向导写 `.env`；已有 `.env` 时问保留/重配（重配先备份 `.env.bak`） |
| `launch` | 确保服务 ready（没有就拉起），再启动 `pi` |
| `all` | check → deps → prefetch → config |

项目根由 `WHITEN_ROOT` 决定，缺省是当前目录。

## 2. `prefetch`：9 项权重，3 项需要下载

`worker/whiten_worker/prefetch.py` 的表格与 PLAN 的权重清单对齐：

| 项 | 处理 |
|---|---|
| retouch / facemesh / yunet / face_parsing / arcface | 仓库内，只校验大小（不下载） |
| Swin2SR | 检查 HF 缓存 `models/hf/hub/**/snapshots/*`，缺了用 `huggingface_hub` 拉 |
| GPEN 271MB / MUSIQ 104MB / joint 218MB | 外部 URL 下载，带 SHA-256 |
| GroundingDINO / SlimSAM | 默认**不拉**，`--include-ground` 才拉（D-038：本机 3GB 内存跑不动） |

下载规则：

- 写 `<文件>.part`，用 `Range` 断点续传；服务端不支持就从 0 重来；
- 每秒打一次进度到 stderr（stdout 保持干净，方便被向导调用）；
- 完成后核对大小与 SHA-256，再原子改名；
- `joint` 不是必需（`blemish_remove` 未实现），缺了只提示不失败。

这个子命令也是"首次启动自动下载"的落点：`launch` 会在起服务前调用
`prefetch --only gpen,musiq,joint`（前台带进度），直接起 `whiten-server` 则后台调用同一段。
失败才提示按 README 手动补，细节见 [18-auto-weights.md](18-auto-weights.md)。

证据（本机）：

```
$ whiten-setup prefetch --check
[6/9] gpen：已就绪（GPEN 人脸修复（缺了 /restore 返回 503））
...
[9/9] sr_swin2sr：已就绪（Swin2SR 超分（HF 缓存））
全部必需权重已就绪                     # exit 0
```

## 3. `config`：六选一 + 实测校验

服务商与默认值：

| 服务商 | Base URL | 默认模型 | 视觉 |
|---|---|---|---|
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` | 否 |
| 通义千问 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` | 否 |
| 火山方舟豆包 | `https://ark.cn-beijing.volces.com/api/v3` | `doubao-1-5-pro-32k-250115` | 否 |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` | 是 |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.0-flash` | 是 |
| 自定义 | `http://127.0.0.1:11434/v1` | 手填 | 手填 |

流程：服务商 → Base URL → Key（隐藏输入）→ 模型名 → 可选 `/models` 列表 →
VLM 自检开关（服务商默认不支持视觉时二次确认）→ 端口（默认 8765）→ 实测校验。

校验发一次最小 `chat/completions`（`max_tokens=1`），错误分类：

| 情况 | 提示 |
|---|---|
| 401 / 403 | Key 无效或没有权限 |
| 404 | Base URL 或模型名不对 |
| 超时 | 请求超时；检查网络或代理 |
| 连不上 | 连不上服务 |
| 200 但没有 `choices` | 可能不是 OpenAI 兼容接口 |

失败菜单：`[r] 重试  [k] 修改 Key  [b] 修改 Base URL/模型  [q] 退出`。
只有校验通过才写 `.env`。

### 证据（本地 mock，401 → 改 Key → 通过）

```
正在校验 Key 与连通性…… 失败
原因：Key 无效或没有权限（HTTP 401/403）
  [r] 重试  [k] 修改 Key  [b] 修改 Base URL/模型  [q] 退出 [r]: k
API Key（输入不回显）: 正在校验 Key 与连通性…… 通过
已写入 .../.env（权限已收紧）
  Key      ****-key
```

`config` 的其它验收：

- `.env` 权限 `600`（Windows 上走 `icacls /inheritance:r /grant:r <用户>:F`）；
- 已有 `.env`：`k` 保留（exit 0、文件不动）、`r` 先备份 `.env.bak` 再写；
- 模型列表拉取成功后可输序号选择（mock 里选中 `mock-vl`）；
- 输入被管道喂完时明确报 `输入结束（EOF）` 并退出 1，不会因为"空输入=默认值"死循环。

## 4. `launch`：先确保服务，再启动 pi

1. 读 `.env`，取 `WHITEN_PORT`；
2. 先检查三个外部权重：缺了就前台跑 `prefetch --only gpen,musiq,joint`，失败只提醒、
   不拦启动（`WHITEN_AUTO_PREFETCH=off` 时跳过这步）；
3. `GET /health`，不是 `ready` 就拉起 `whiten-server`：
   - 优先当前二进制旁边的 `whiten-server`，其次 `target/{debug,release}/`，最后 `cargo run --bin whiten-server`；
   - **服务日志写 `sessions/server.log`**，不继承 setup 的 stdout——否则调用方用管道接输出时，
     管道会被服务进程一直占住（这是冒烟时踩到的坑）；
4. 最多等 180s 到 `ready`；
5. 找 `pi`，找不到就中文报错退出 1；找到就以项目根为 cwd 启动，并把 `.env` 注入环境变量。

证据：

```
$ whiten-setup launch
已拉起 whiten-server（日志 .../sessions/server.log），等待就绪……
服务已就绪：http://127.0.0.1:18787
错误：找不到 pi 命令；请先安装 Pi 并确认在 PATH 里     # exit 1
```

本机没装 Pi，所以 `launch` 只能验证到"服务就绪 + 正确报错"这一步；`pi` 真正接起来
属于阶段 15。

## 5. `check` / `deps` 的实测与坑

本机 `check`：

```
✅ Python 3.12.3
❌ Node v18.19.1（需要 >= 20，Pi 运行需要）
✅ cargo
✅ 磁盘余量 4.6GB（提示：建议留 8GB 以上）
错误：1 项检查未通过                    # exit 1
```

这是真实现状：开发机 Node 18，`all` 会在这里停下，符合"不满足就给安装指引"的预期。

`deps` 的坑：uv 默认缓存目录 `~/.cache/uv` 在本机不可写，第一次跑报
`Could not create temporary file: Read-only file system`。修复：

- uv 统一用项目内 `UV_CACHE_DIR=<root>/.uv-cache`（已 gitignore）；
- uv 失败自动回退 `python -m pip install`，并设 `PIP_NO_CACHE_DIR=1`；
- 实测 `Checked 11 packages in 189ms`，exit 0。

## 6. 安全

- Key 只从隐藏输入读（终端里 `rpassword`，非 TTY 管道则读行），不回显、不作为命令行参数；
- 不打印完整 Key，摘要只给 `****后四位`；
- `.env` 原子写 + 权限收紧；`.env.tmp` 先设权限再改名；
- 校验失败绝不写 `.env`；
- `sessions/server.log` 只记服务日志，不含 Key（Key 经环境变量传入）。

## 7. 测试

```bash
cd whiten && cargo test --bin whiten-setup          # 4 项
cd whiten/worker && ../.venv/bin/python -m unittest tests.test_prefetch -v  # 9 项
```

覆盖：env 渲染/解析、Key 掩码、服务商表、超时/不可达分类、权重表唯一性、
外部权重 URL+SHA、仓库权重存在、缺文件/大小不符、HF 缓存识别、`--check` 返回码（含 HF 缺失）。

## 8. 未验证 / 边界

- **Windows 未实机**：`icacls`、`.venv/Scripts/python.exe`、`uv` 的 Windows 行为都只是按
  文档写的；目标机第一次跑 `check`/`deps` 时要重点看。
- **Pi 未安装**：`launch` 的 `pi` 启动部分没跑过，阶段 15 接。
- 服务商默认模型会随各家 API 更新而变化；向导允许改 Base URL 与模型名，不靠默认值赌。
- `all` 在本机被 Node 18 拦下，没有完整跑过；这是预期的门禁行为。
