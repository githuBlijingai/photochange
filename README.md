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

按 PLAN 编号已完成 **14 个阶段**（1–13 + 17 记忆层），另做了一轮不在编号里的加固轮。
下一个编号阶段是 **阶段 14（终端向导）**。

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
| 17 | 记忆层（三层记忆、pHash 指纹、n<3 只展示不推荐） |
| 加固轮 | 修 6 个静默错误（多脸取错对象、断连产物悬空、并发交错等） |

待做 **3 个**：14 终端向导 → 15 Pi 接入+裁片自检 → 16 端到端+阈值标定。

测试基线：Rust `80` 单测（lib 78 + rt 2）+ `27` 集成（1 项需真模型，`#[ignore]`），0 warning；Python `150` 项。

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

## 快速开始

```bash
# Rust（本机 rustc/cargo 装在 DS Bot/.rustup，未改系统 PATH）
export RUSTUP_HOME="/home/lijinghai/DS Bot/.rustup"
export CARGO_HOME="/home/lijinghai/DS Bot/.cargo"
export PATH="/home/lijinghai/DS Bot/.cargo/bin:$PATH"

cargo test                                     # 80 单测 + 27 集成
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .

# 起服务
WHITEN_ROOT="$PWD" WHITEN_PORT=18780 WHITEN_WARMUP=off RUST_LOG=warn \
  cargo run --quiet --bin whiten-server
```

Python 环境：项目内 `.venv`（Python 3.12.3，torch 2.15 CPU、opencv-python-headless、transformers、psutil），
不入库，按 `worker/requirements.txt` 重建。

## 模型清单

| 文件 | 大小 | 用途 | 是否入库 |
|---|---|---|---|
| `models/retouch/pytorch_model.pt` | 52MB | 磨皮 UNet | ✅ |
| `models/facemesh/face_landmarker_478.onnx` | 4.7MB | FaceMesh 478 点 + 虹膜 | ✅ |
| `models/face_detection/face_detection_yunet_2023mar.onnx` | 230KB | YuNet 人脸检测 | ✅ |
| `models/hf/hub/**`（Swin2SR） | 93MB | 超分（HF 缓存目录结构，snapshots 是指向 blobs 的相对软链） | ✅ |
| `models/face_parsing/face_parser_bisenet.onnx` | 53MB | 部件定位（BiSeNet 19 类） | ✅ |
| `models/arcface/w600k_mbf.onnx` | 13MB | 身份一致性（ArcFace，仅限非商用研究） | ✅ |
| `models/gpen/pytorch_model.pt` | 271MB | 人脸修复（GPEN 512 生成器） | ❌ 超过 GitHub 单文件 100MB，按 [docs/15](docs/15-restore.md) 的地址自取 |
| `models/musiq/musiq_koniq_ckpt-e95806b9.pth` | 104MB | MUSIQ 质量分（vendor 的纯 torch 实现） | ❌ 超过 GitHub 单文件 100MB，`qa.load()` 里写了下载地址 |
| `models/retouch/joint_20210926.pth` | 218MB | ModelScope 去瑕疵（`blemish_remove`，阶段未完成） | ❌ 超过 GitHub 单文件 100MB 限制，按下方方式自取 |
| `models/retouch/vendor`、`ms_wrapper.py` | 小 | 磨皮/去瑕疵推理封装（Apache-2.0） | ✅ |

`joint_20210926.pth` 取自 ModelScope `iic/cv_unet_skin_retouching_torch`，放到
`models/retouch/joint_20210926.pth` 即可；没有它只影响尚未实现的 `blemish_remove`，其它算子不受影响。

## 平台

- 目标：**Windows x86_64 与 Linux x86_64**。无 shell/bat/ps1 脚本、无 TS 前端、无 MCP、不引入 PyO3。
- 路径一律走 `np.fromfile` / `cv2.imdecode`（中文路径安全）；线程数按物理核；权重缓存固定在项目内 `models/hf`。
- 本机验证在 Linux；Windows 侧待验证项：`.venv/Scripts/python.exe` 路径、torch 安装源、icacls 与长路径。

## 协作

- 改动前读 `AGENTS.md`（硬边界与测试要求）与 `docs/decisions.md`（D-001~D-038，只追加不改写）。
- 每完成一个阶段：更新 `PROGRESS.md`（写具体命令与结果，不写"已验证"）、在对应 `docs/NN-*.md` 记决策与坑、
  有新拍板就追加 `decisions.md`。
- 文档用中文，代码注释跟随现有风格。
