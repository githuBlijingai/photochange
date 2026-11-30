# 开发记录

这里是"怎么做出来的"，不是"要做什么"——需求与验收标准在根目录 `PLAN.md`，
阶段进度在 `PROGRESS.md`。本目录按阶段记录**决策、踩坑、验证方式**，方便以后
回看"当时为什么这么写"。

## 索引

| 文档 | 内容 |
|---|---|
| [01-foundation.md](01-foundation.md) | 阶段 1：workspace、配置、路径守卫、会话与配额 |
| [02-worker.md](02-worker.md) | 阶段 2：worker 子进程协议、常驻池、崩溃重启 |
| [03-memory.md](03-memory.md) | 阶段 17：三层记忆、指纹、经验降级 |
| [04-qc.md](04-qc.md) | 阶段 3：确定性 QC 九项检查与门禁 |
| [05-sr.md](05-sr.md) | 阶段 4：Swin2SR 分块超分与羽化拼接 |
| [06-retouch.md](06-retouch.md) | 阶段 5：磨皮模型接入、通道/坐标/线程坑 |
| [07-hardening.md](07-hardening.md) | 系统性加固：6 个静默错误与防护 |
| [08-whiten-ops.md](08-whiten-ops.md) | 阶段 6：美白、光源估计、16 个影调/色彩/质感算子 |
| [09-teeth-eyes.md](09-teeth-eyes.md) | 阶段 7：FaceMesh 478 点、牙齿美白、眼白亮眼 |
| [10-status.md](10-status.md) | 进度快照：项目路径、已完成/剩余阶段一览、已知边角 |
| [11-localize-oneclick.md](11-localize-oneclick.md) | 阶段 8：BiSeNet 部件定位、oneclick 每步 QC 提交 |
| [12-pool-queue.md](12-pool-queue.md) | 阶段 9：按评分预热、TTL 巡检、QC 快通道 |
| [13-quality-gate.md](13-quality-gate.md) | 阶段 10：MUSIQ 可选 + 手工质量分、姿态进 gate |
| [14-identity.md](14-identity.md) | 阶段 11：ArcFace 身份一致性、5 点对齐、侧脸不假通过 |
| [15-restore.md](15-restore.md) | 阶段 12：GPEN 人脸修复、ROI 外零改动、identity 不过自动回退 |
| [16-api-cli.md](16-api-cli.md) | 阶段 13：export/preview/crop、rt CLI、undo 链路 |
| [17-wizard.md](17-wizard.md) | 阶段 14：whiten-setup 六子命令、prefetch、Key 校验与权限 |
| [18-auto-weights.md](18-auto-weights.md) | 增量：外部权重首次启动自动下载、/health 状态、失败兜底 |
| [decisions.md](decisions.md) | 决策记录（ADR 风格），只追加不改写 |

## 环境（本机开发）

| 项 | 情况 |
|---|---|
| 开发机 | Linux x86_64，无 CUDA |
| 目标机 | Windows i5-1135G7 / 16GB / Iris Xe（见 PLAN 顶部） |
| Rust | 1.100，装在 `DS Bot/.rustup` 与 `.cargo`（未改系统 PATH） |
| Python | 3.12.3，项目内 `.venv`，已装 numpy / opencv-python-headless / pillow / torch 2.15 CPU / transformers / onnxruntime |
| torch | 已装 CPU 版（阶段 4 起真跑）；Swin2SR、RetouchNet、YuNet、FaceMesh、BiSeNet、ArcFace 权重在 `models/`；GPEN 271MB 首次启动自动下载 |

## 常用命令

```bash
# 环境变量（每个新 shell 都要）
export RUSTUP_HOME="/home/lijinghai/DS Bot/.rustup"
export CARGO_HOME="/home/lijinghai/DS Bot/.cargo"
export PATH="/home/lijinghai/DS Bot/.cargo/bin:$PATH"

# Rust
cd whiten && cargo build && cargo test

# Python worker（独立测池逻辑，不需要 torch）
cd whiten/worker && ../.venv/bin/python -m unittest discover -s tests -t .

# 起服务（会用项目内 .venv 拉起 worker）
cd whiten && WHITEN_ROOT="$PWD" WHITEN_PORT=8765 cargo run --bin whiten-server
```

## 约定

1. **每阶段结束更新 `PROGRESS.md`**，验收证据写具体命令与结果，不写"已验证"。
2. 踩过的坑写进对应阶段的文档，尤其是"看起来没问题但会挂"的那类。
3. 计划里没写死的决策，先记进 `decisions.md` 再动手，避免同一件事反复拍。
