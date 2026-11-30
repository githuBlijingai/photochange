# 阶段 14：终端向导（whiten-setup）

PLAN 的验收：删 `.env` 重跑能完整引导；错误 Key 被拒绝且可重试；Key 不出现在
日志 / `.pi` / 命令行。

这一阶段把 `whiten-setup` 从占位变成可用工具，另加 `whiten_worker.prefetch` 负责
权重下载与校验。全部交互在终端完成，不打开浏览器。

## 1. 子命令

| 子命令 | 行为 |
|---|---|
| `check` | Python 3.12 / Node / cargo / 磁盘余量；Node 不够只警告（`pi` 会装项目内那份），其余硬失败退出 1 |
| `deps` | 建 `.venv`（优先 uv，失败回退 `python -m venv`），再装 `worker/requirements.txt` |
| `pi` | 自安装项目内 Node 26.13.1 + Pi 1.7.0（只写 `.pi-runtime/`，不碰系统 Node） |
| `prefetch` | 调 `python -m whiten_worker.prefetch`；`--check` 只查、`--include-ground` 才拉开放词汇模型 |
| `config` | 交互向导写 `.env`；已有 `.env` 时问保留/重配（重配先备份 `.env.bak`） |
| `launch` | 确保服务 ready（没有就拉起），再启动 `pi` |
| `all` | check → deps → pi → prefetch（不写 Key，Key 留到 launch） |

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

`config` 也是 `whiten-setup launch` 首次启动时自动进入的交互：Key 在启动过程中填，
不需要先跑命令。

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

1. 没有 `.venv` 先跑 `deps`；
2. 读 `.env`；没有可用 Key（且环境变量也没有）就在当前终端跑 `config`，交互填完再继续；
3. 检查三个外部权重：缺了就前台跑 `prefetch --only gpen,musiq,joint`，失败只提醒、
   不拦启动（`WHITEN_AUTO_PREFETCH=off` 时跳过这步）；
4. `GET /health`，不是 `ready` 就拉起 `whiten-server`：
   - 优先当前二进制旁边的 `whiten-server`，其次 `target/{debug,release}/`，最后 `cargo run --bin whiten-server`；
   - **服务日志写 `sessions/server.log`**，不继承 setup 的 stdout——否则调用方用管道接输出时，
     管道会被服务进程一直占住（这是冒烟时踩到的坑）；
5. 最多等 180s 到 `ready`；
6. 找 `pi`：`PI_BIN` > `.pi-runtime` > PATH；都没有就自动跑一遍项目内安装；
7. 以项目根为 cwd 启动，并把 `.env` 注入环境变量。

证据：

- 本机按要求没有再启动服务；`launch` 的首启分支（缺 `.venv` → deps、缺 Key → config）
  由 setup 单测覆盖。
- 服务拉起链路此前用 stub 替 `pi` 验证过：`启动 pi（…）`，stub 收到 `WHITEN_SERVER`，
  exit 0；项目内 Pi 已就绪（见第 9 节），真 Pi TUI 与模型登录留阶段 15。

## 5. `check` / `deps` 的实测与坑

阶段 14 时本机 `check`（系统 Node 18，被门禁拦下）：

```
✅ Python 3.12.3
✅ Node v26.13.1（项目内 .pi-runtime）
✅ cargo
❌ 磁盘余量 2.1GB（至少 4GB）
错误：1 项检查未通过                    # exit 1
```

Node 现在来自项目内 `.pi-runtime`（`check` 优先用它），系统 Node 18 不再参与。
本机磁盘因为模型、Pi 运行时和 target 构建产物很紧，会触发 >=4GB 门禁；目标机 16GB 不受影响。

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
cd whiten && cargo test --bin whiten-setup          # 6 项
cd whiten/worker && ../.venv/bin/python -m unittest tests.test_prefetch -v  # 9 项
```

覆盖：env 渲染/解析、Key 掩码、服务商表、超时/不可达分类、权重表唯一性、
外部权重 URL+SHA、仓库权重存在、缺文件/大小不符、HF 缓存识别、`--check` 返回码（含 HF 缺失）、
项目内 Pi 查找与 Node PATH/agent 注入、Node 22.19 阈值、Key 是否为空；`lib` 侧另有 Node 包平台映射、
tar.gz/zip 解压、SHA-256 校验、zip slip 防护共 7 项。

## 8. 未验证 / 边界

- **Windows 未实机**：`icacls`、`.venv/Scripts/python.exe`、`uv` 的 Windows 行为都只是按
  文档写的；目标机第一次跑 `check`/`deps` 时要重点看。
- **Pi 的 TUI 没真跑**：已装 1.7.0 并用 stub 验证了 `launch` 的查找/环境注入，但模型登录、
  `.pi` 下的 skill 与真实对话要等阶段 15；本机也没有可用的 provider Key。
- 服务商默认模型会随各家 API 更新而变化；向导允许改 Base URL 与模型名，不靠默认值赌。
- `all` 在系统 Node 18 时会被拦下；`.pi-runtime` 就位后 Node 一项会通过。

## 9. 项目内 Node + Pi（自安装，不碰系统 Node）

用户要求：Node 26 和 Pi 只给这个项目用，自己装好，不和系统 Node 版本冲突。
实现为 `whiten-setup pi`（`whiten-setup launch` 缺了也会自动补）：

- 下载 Node 26.13.1 官方包（Linux/macOS `tar.gz`、Windows `zip`），先对
  `SHASUMS256.txt` 校验 SHA-256，再解压到 `.pi-runtime/node/`；
- 用 Node 自带的 npm 安装 `@earendil-works/pi-coding-agent` 到 `.pi-runtime/pi/`，
  npm 缓存也放项目内（家目录可能只读）；
- **不改系统 PATH、不装全局包**；只有 `pi` 子进程启动时临时前置
  `.pi-runtime/node/bin`，并设 `PI_CODING_AGENT_DIR=.pi-runtime/agent`；
- 官方源走 `ureq` 时 TLS 被拒（本机实测 nodejs.org 握手 `unexpected end of file`），
  自动回退系统 `curl`；也可以直接换镜像：

```bash
# 国内镜像（Node 与 npm 都可换）
NODE_MIRROR=https://npmmirror.com/mirrors/node \
PI_NPM_REGISTRY=https://registry.npmmirror.com \
  whiten-setup pi
```

目录：

```
.pi-runtime/
  node/       Node 26.13.1（版本号在 pi_runtime.rs 的 NODE_VERSION）
  pi/         npm --prefix，bin/pi + node_modules/@earendil-works/pi-coding-agent
  agent/      PI_CODING_AGENT_DIR
  .npm-cache  项目内 npm 缓存
```

实测（清空 `.pi-runtime` 后）：

```
$ whiten-setup pi
下载 Node 26.13.1（linux-x64，约 63MB）……
内置下载失败（…nodejs.org… TLS…），改用 curl 重试……
校验 SHA-256……
Node v26.13.1 已装到 …/.pi-runtime/node
安装 Pi（@earendil-works/pi-coding-agent，npm）……
added 123 packages in 30s
Pi 1.7.0 已就绪（…/.pi-runtime/pi/bin/pi）

$ whiten-setup pi          # 第二次
Node v26.13.1 已就绪
Pi 1.7.0 已就绪
```

升级 Node/Pi 时改 `NODE_VERSION` / 重跑 `whiten-setup pi`；旧 `node/` 会被整体替换。

手动运行要带上自带 Node（npm 的 `pi` 是 `#!/usr/bin/env node`，直接跑会用系统 Node）：

```bash
PATH="$PWD/.pi-runtime/node/bin:$PATH" .pi-runtime/pi/bin/pi
```

`whiten-setup launch` 会自动做这一步，所以正常入口不用管 PATH。

## 10. Windows 轻量安装器

Release 里的 `whiten-installer.exe`（约 2.8MB）负责安装：

- 下载 `whiten-windows-x64.zip`（完整包，约 330MB）；
- 装到 `%LOCALAPPDATA%\whiten`，`--dir` 可改；不申请管理员；
- 开始菜单 `人像精修.exe` 是 `whiten-setup.exe` 的无参副本，同目录 `install.json` 记录
  `install_dir`；无参启动默认 `launch`；
- HKCU 写卸载项，`uninstall.exe --uninstall` 清目录/入口并登记自身重启后删除。

首次启动没有系统 Python 3.12 时，`deps` 下载 embeddable Python 3.12.10 到 `.python/`，
改 `python312._pth` 打开 site-packages，装 get-pip 后再装 `worker/requirements.txt`。

本地只验证了安装/卸载与假包流程；Windows 真机安装仍需实跑（本机按要求不下载大包）。
