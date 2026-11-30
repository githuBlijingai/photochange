# 人像精修 Agent（photochange / whiten）

本地人像精修系统：**Rust 后端管状态与安全策略，Python 常驻进程只跑模型**，改完的东西一律过一层
不依赖模型的确定性 QC 再交付。

- 仓库：<https://github.com/githuBlijingai/photochange>（模型与文档一并入库，供多机协作）
- 计划书：[PLAN.md](PLAN.md)（v5.2，17 个阶段）
- 进度表：[PROGRESS.md](PROGRESS.md)
- 开发记录：[docs/](docs/README.md)
- 需要"一眼看清走到哪、还剩什么"：[docs/10-status.md](docs/10-status.md)
- 其他机器上的 agent 协作前先读：[AGENTS.md](AGENTS.md)

## 当前进度（2026-11-29）

按 PLAN 编号已完成 **15 个阶段**（1–14 + 17 记忆层），另做了一轮不在编号里的加固轮。
下一个编号阶段是 **阶段 15（Pi 接入 + 裁片自检闭环）**。

| 已完成 | 内容 |
|---|---|
| 1 | Rust workspace、配置、路径守卫、会话/产物/undo、配额骨架 |
| 2 | worker 子进程 JSONL 协议、崩溃重启、常驻池骨架、`/health` `/pool` |
| 3 | 确定性 QC 九项 + 三档门禁（零模型依赖，2048 图 425ms） |
| 4 | Swin2SR 分块超分（512→2048，峰值 1088MB） |
| 5 | 磨皮（UNet ROI 推理，ROI 外 0 改动） |
| 6 | 美白 + 16 个影调/色彩/质感算子（光源估计自动降强度） |
| 7 | 牙齿美白 + 眼白亮眼（FaceMesh 478 点 + 虹膜） |
| 8 | 部件定位（BiSeNet 19 类）+ oneclick（每步 QC 通过才提交） |
| 9 | 常驻池与队列：按评分预热、TTL 巡检、QC 独立快通道 |
| 10 | 质量评估（MUSIQ + 手工分兜底）+ 姿态接进门禁 |
| 11 | 身份一致性（ArcFace 13MB，侧脸/遮挡不假通过） |
| 12 | 人脸修复（GPEN，agent 决定；identity 不过自动回退） |
| 13 | API 收口 + `rt` CLI（17 个子命令、退出码 0/1/2）+ 连续 undo/export |
| 14 | 终端向导（check/deps/prefetch/config/launch，Key 校验 + 0600） |
| 17 | 记忆层（三层记忆、pHash 指纹、n<3 只展示不推荐） |
| 加固轮 | 修 6 个静默错误（多脸取错对象、断连产物悬空、并发交错等） |

待做 **2 个**：15 Pi 接入+裁片自检 → 16 端到端+阈值标定。

测试基线：Rust `99` 单测（lib 91 + rt 2 + setup 6）+ `30` 集成（1 项需真模型，`#[ignore]`），0 warning；Python `159` 项。

## 目录结构

```
backend/                Rust：whiten-server / rt / whiten-setup 三个 bin
  src/api.rs            HTTP 路由（session/analyze/retouch/upscale/whiten/op/restore/qc/diff/identity/pool/memory）
  src/session.rs        会话、产物、指针、undo、meta 原子写
  src/guard.rs          21 个算子白名单、Region、强度钳制、五类配额
  src/error.rs          错误码 → HTTP 状态（422/403/501/503）
  src/worker/           Python 子进程协议、超时、重启、/health
  src/memory/           三层记忆：指纹、经验、任务行
worker/                 Python：常驻进程 + 模型
  whiten_worker/__main__.py   JSONL 主循环（stdout 已被劫持）
  whiten_worker/ops.py        16 个算子 + 区域掩膜
  whiten_worker/qc.py         九项检查与阈值
  whiten_worker/gate.py       三档门禁
  whiten_worker/models/       Swin2SR、磨皮 UNet、常驻池
docs/                   每阶段"怎么做的、踩了什么坑"（见 docs/README.md）
models/                 权重（清单见下）
samples/                验证用样例图
sessions/ renders/ memory/   运行时产物（不入库）
```

## 快速开始（第一次用）

**只需要一条命令**（Windows 用 `whiten-setup.exe launch`，Linux/macOS 用 `whiten-setup launch`）：

```bash
whiten-setup launch
```

Windows 完整包在 GitHub Actions 的 `whiten-windows-x64` artifact（push `main` 自动构建，
也可在 Actions 页手动 `Run workflow`）。解压后包含三个 exe + `worker/` + `models/` + `samples/` + `docs/`：

1. 先装 Python 3.12（安装时勾选 Add to PATH）；
2. 在解压目录运行 `whiten-setup.exe launch`（**不要先双击 `whiten-server.exe`**，worker 与 `.venv` 还没准备）；
3. 首次启动会在终端里建 `.venv`、问模型 Key、下载 GPEN/MUSIQ/joint，然后进入服务与 Pi。

包里已带仓库内的 6 个权重；三个大权重仍按首次启动自动下载。

第一次启动会在**当前交互终端**里把缺的东西补齐，然后进入服务与 Pi：

| 顺序 | 缺什么 | 做什么 |
|---|---|---|
| 1 | `.venv` | 自动安装 Python 依赖（`deps`） |
| 2 | 模型 Key | **在终端里交互填**：服务商 → Base URL → Key（隐藏输入）→ 模型 → 端口，并做一次真实校验 |
| 3 | Node / Pi | 自动装到项目内 `.pi-runtime/`（不碰系统 Node） |
| 4 | 权重 | 自动下载 GPEN / MUSIQ / joint 并校验 SHA-256 |
| 5 | 服务 / Pi | 拉起 `whiten-server`，就绪后进入 Pi TUI |

Key 的输入支持快捷键：校验失败时 `[r] 重试`、`[k] 改 Key`、`[b] 改 Base URL/模型`、`[q] 退出`。
**Key 不需要在启动前准备，也不走命令行参数**；校验通过才写入 `.env`（权限 0600），
不进日志、不进 `.pi/`、不回显。

以后启动还是同一条 `whiten-setup launch`，不会再问 Key；要换 Key 用 `whiten-setup config`。
想先只装依赖和权重、不进入交互，可以跑 `whiten-setup all`（不写 Key）。

### 开发

```bash
# Rust（本机 rustc/cargo 装在 DS Bot/.rustup，未改系统 PATH）
export RUSTUP_HOME="/home/lijinghai/DS Bot/.rustup"
export CARGO_HOME="/home/lijinghai/DS Bot/.cargo"
export PATH="/home/lijinghai/DS Bot/.cargo/bin:$PATH"

cargo test                                     # 99 单测 + 30 集成
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .

# 只起服务（调试用；正常入口是 whiten-setup launch）
WHITEN_ROOT="$PWD" WHITEN_PORT=18780 WHITEN_WARMUP=off RUST_LOG=warn \
  cargo run --quiet --bin whiten-server
```

Python 环境：项目内 `.venv`（Python 3.12.3，torch 2.15 CPU、opencv-python-headless、transformers、psutil），
不入库，按 `worker/requirements.txt` 重建。Node 26 + Pi 1.7.0 由 `whiten-setup pi` 自安装到
项目内 `.pi-runtime/`（不入库），**不碰系统 Node、不改系统 PATH**，细节见
[docs/17-wizard.md](docs/17-wizard.md) 第 9 节。

> **有 3 个权重超过 GitHub 单文件 100MB 上限，不在仓库里，但不用你手动下。**
> `whiten-setup launch` 和直接起 `whiten-server` 首次都会自动下载 GPEN / MUSIQ / joint
>（约 600MB，断点续传 + SHA-256 校验）；下载期间其它功能照常，只有 `/restore` 返回 503 并带进度。
> **只有自动下载失败**（离线 / 代理 / 磁盘满）才需要按 [手动下载的权重](#手动下载的权重) 手动补；
> 也可以随时重跑 `whiten-setup prefetch`。离线机器可用 `WHITEN_AUTO_PREFETCH=off` 关掉自动下载。

## 模型清单

| 文件 | 大小 | 用途 | 是否入库 |
|---|---|---|---|
| `models/retouch/pytorch_model.pt` | 52MB | 磨皮 UNet | ✅ |
| `models/facemesh/face_landmarker_478.onnx` | 4.7MB | FaceMesh 478 点 + 虹膜 | ✅ |
| `models/face_detection/face_detection_yunet_2023mar.onnx` | 230KB | YuNet 人脸检测 | ✅ |
| `models/hf/hub/**`（Swin2SR） | 93MB | 超分（HF 缓存目录结构，snapshots 是指向 blobs 的相对软链） | ✅ |
| `models/face_parsing/face_parser_bisenet.onnx` | 53MB | 部件定位（BiSeNet 19 类） | ✅ |
| `models/arcface/w600k_mbf.onnx` | 13MB | 身份一致性（ArcFace，仅限非商用研究） | ✅ |
| `models/gpen/pytorch_model.pt` | 271MB | 人脸修复（GPEN 512 生成器） | ⬇️ 首次启动自动下载（失败见下），就绪前 `/restore` 返回 503 |
| `models/musiq/musiq_koniq_ckpt-e95806b9.pth` | 104MB | MUSIQ 质量分（vendor 的纯 torch 实现） | ⬇️ 首次启动自动下载（失败见下），缺了 `/metrics` 自动降级手工分 |
| `models/retouch/joint_20210926.pth` | 218MB | ModelScope 去瑕疵（`blemish_remove`，阶段未完成） | ⬇️ 首次启动自动下载（失败见下），缺了只影响未实现的 `blemish_remove` |
| `models/retouch/vendor`、`ms_wrapper.py` | 小 | 磨皮/去瑕疵推理封装（Apache-2.0） | ✅ |

### 手动下载的权重

正常情况下不用看这一节：首次启动会自动下载并校验，失败时 `/health` 的 `weights` 和 `/restore`
的 503 都会指向这里。只有自动下载失败（离线 / 代理 / 磁盘满）时才手动放到对应路径
（服务已起的话重启一次最稳妥），用 `sha256sum <文件>` 或 Windows 的
`certutil -hashfile <文件> SHA256` 核对：

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `models/gpen/pytorch_model.pt` | 271MB | `f1002c41add95b0decad69604d80455576f7187dd99ca16bd611bcfd44c10b51` |
| `models/musiq/musiq_koniq_ckpt-e95806b9.pth` | 104MB | `e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa` |
| `models/retouch/joint_20210926.pth` | 218MB | `c9e1388b19d9334c90db08308c86de208f535920ee381ae8a9cb63484a78351a` |

```bash
# 1) GPEN（人脸修复，缺了 /restore 返回 503，其它功能不受影响）
mkdir -p models/gpen
curl -L --fail -o models/gpen/pytorch_model.pt \
  "https://www.modelscope.cn/api/v1/models/iic/cv_gpen_image-portrait-enhancement/repo?Revision=master&FilePath=pytorch_model.pt"

# 2) MUSIQ（质量分，缺了 /metrics 自动降级为手工分）
mkdir -p models/musiq
curl -L --fail -o models/musiq/musiq_koniq_ckpt-e95806b9.pth \
  "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_koniq_ckpt-e95806b9.pth"

# 3) 去瑕疵（joint_20210926.pth，缺了只影响尚未实现的 blemish_remove）
mkdir -p models/retouch
curl -L --fail -o models/retouch/joint_20210926.pth \
  "https://www.modelscope.cn/api/v1/models/iic/cv_unet_skin_retouching_torch/repo?Revision=master&FilePath=joint_20210926.pth"
```

Windows PowerShell 用 `Invoke-WebRequest -OutFile <路径> <URL>`，其余步骤一样。

## 平台

- 目标：**Windows x86_64 与 Linux x86_64**。无 shell/bat/ps1 脚本、无 TS 前端、无 MCP、不引入 PyO3。
- 路径一律走 `np.fromfile` / `cv2.imdecode`（中文路径安全）；线程数按物理核；权重缓存固定在项目内 `models/hf`。
- 本机验证在 Linux；Windows 侧待验证项：`.venv/Scripts/python.exe` 路径、torch 安装源、icacls 与长路径。

## 协作

- 改动前读 `AGENTS.md`（硬边界与测试要求）与 `docs/decisions.md`（D-001~D-044，只追加不改写）。
- 每完成一个阶段：更新 `PROGRESS.md`（写具体命令与结果，不写"已验证"）、在对应 `docs/NN-*.md` 记决策与坑、
  有新拍板就追加 `decisions.md`。
- 文档用中文，代码注释跟随现有风格。
