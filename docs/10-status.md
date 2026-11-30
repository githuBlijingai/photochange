# 进度总览（2026-11-28 23:55 快照）

> 这是某一时刻的**完整快照**，用于快速回答"走到哪了、还剩什么"。
> 逐阶段的验收证据以 `../PROGRESS.md` 为准；设计细节在各阶段文档。本文件只在
> 里程碑处整体刷新，不逐次追改。

## 1. 项目路径

| 项 | 路径 |
|---|---|
| 仓库 | <https://github.com/githuBlijingai/photochange>（代码 + 文档 + 模型） |
| 项目根 | `/home/lijinghai/DS Bot/whiten/` |
| 计划书 | `/home/lijinghai/DS Bot/whiten/PLAN.md`（v5.2，17 个阶段） |
| 进度表 | `/home/lijinghai/DS Bot/whiten/PROGRESS.md` |
| 开发记录 | `/home/lijinghai/DS Bot/whiten/docs/`（本目录） |
| 决策记录 | `/home/lijinghai/DS Bot/whiten/docs/decisions.md`（D-001 ~ D-022） |
| Rust 后端 | `backend/src/`：`api.rs`（HTTP）、`session.rs`（会话/undo）、`guard.rs`（白名单/配额）、`worker/`（子进程协议）、`memory/`（记忆层） |
| Python worker | `worker/whiten_worker/`：`__main__.py`（JSONL 主循环）、`ops.py`、`whiten.py`、`teeth.py`、`landmarks.py`、`qc.py`、`gate.py`、`models/` |
| 模型权重 | `models/`（375MB）、`models/hf/`（Swin2SR 93MB） |
| Python 环境 | `/home/lijinghai/DS Bot/whiten/.venv/`（1.4GB，Python 3.12.3） |
| 样例图 | `samples/`（人脸、暖光、微笑 CC0、超分输入等） |
| 运行时产物 | `sessions/`（会话与产物）、`renders/`、`memory/`（指纹与经验库） |
| 目标运行机 | Windows `d:\美白\`（开发验证在 Linux x86_64） |

环境变量（每个新 shell 都要）：

```bash
export RUSTUP_HOME="/home/lijinghai/DS Bot/.rustup"
export CARGO_HOME="/home/lijinghai/DS Bot/.cargo"
export PATH="/home/lijinghai/DS Bot/.cargo/bin:$PATH"
```

## 2. 已完成：11 个编号阶段（1–10 + 17 记忆层）+ 加固轮

> 进度口径按 PLAN 编号：已完成 11 个；加固轮不计入编号（是一轮额外排查）。下一个编号阶段是 11。

| 阶段 | 做了什么 | 关键产出 |
|---|---|---|
| 1 | Rust workspace、配置、路径守卫、会话/产物/指针、配额骨架 | 21 个算子白名单、`..` 一律 403、尺寸只读文件头、meta 原子写 |
| 2 | worker 子进程协议 + 模型池骨架 | JSONL 协议、脏 stdout 隔离、崩溃 4s 内重启、超时表、`/pool`、`/health` |
| 3 | 确定性 QC 九项 + 三档门禁（先于所有图像功能） | 零模型依赖、2048 图 425ms、改 1 像素报 1、接缝检测、ΔE00 |
| 4 | Swin2SR 分块超分 | 512→2048 严格尺寸、羽化拼接接缝 1.0、峰值 1088MB、242.8s/张（4 核） |
| 5 | 磨皮模型接入 | UNet ROI 推理、尺寸不变、ROI 外 0 改动、YuNet 人脸检测、物理核线程统一 |
| 6 | 美白 + 16 个影调/色彩/质感算子 | gamma 提亮、光源估计自动降强度、五官排除、失败退配额、未开放算子 501 |
| 7 | 牙齿美白 + 眼白亮眼 | FaceMesh 478 点+虹膜（cv2.dnn，6.7ms/脸）、牙齿 mask 25.6% 覆盖、眼白只动 L、失败 422 不落产物 |
| 8 | 部件定位 + oneclick | BiSeNet 19 类 ONNX（53MB、0.22s，`/parse`）；`/oneclick` 分析→超分(按需)→磨皮→美白，每步先暂存、QC 通过才提交 | 落点：skin 26.6% / face 21.0% / hair 15.4%；oneclick 212.1s、3 步全 pass、`pointer 3`、只扣 1 次变更；QC 不过停在 whiten 并给 suggest |
| 9 | 常驻池 + 队列 | 预热按评分挑前 3（`auto`）、TTL 巡检 60s、同模型并发只加载一次、`/pool` 增队列深度与快通道、**QC 独立快通道 worker** | `ttl_unloads 3` 且计数保留；模型 worker 被占 3s 时 `/qc` 仍 <2s（实测 0.04s）；Python 123 项、Rust 78+16 |
| 10 | 质量评估 + 姿态进 gate | `/metrics/{id}`：MUSIQ 可选 + 手工分（四分量加权），`score_source`/`degraded` 标明来源；`/analyze` 用 FaceMesh 算 yaw/roll/eye_open 交给 gate | 手工分 89.1 vs 模糊 54.7；MUSIQ 不可用时降级并写原因；face_test 33.9°→warn、正脸 -0.6°→pass；Python 131 项、Rust 78+18 |
| 17 | 记忆层（提前做） | 三层记忆、pHash 指纹、n<3 经验只展示不推荐、原子写、库内无图 |
| 加固轮 | 阶段 5 后按错误类型二轮排查 | 修 6 个静默错误：多脸取错对象、断连产物悬空、同会话并发交错、undo 后 mask 残留、tile 网格未落盘、尺寸变化仍逐像素比 |

当前测试基线：

- Rust：`78` 单测 + `18` 集成（1 项 `#[ignore]` 需真模型），**0 warning**
- Python：`131` 项（1 skipped，真模型用例需 `WHITEN_RUN_SLOW=1`）

## 3. 剩余：6 个编号阶段（11–16）

| 阶段 | 要做什么 | 怎么算完成 |
|---|---|---|
| 11 | **身份一致性**：ArcFace 13MB，同人 cosine > 0.8、不同人 < 0.5，侧脸/遮挡返回 `aligned:false` | 阈值达标；不假通过；权重常驻不超预算 |
| 12 | **人脸修复**：GPEN 走独立 `POST /restore`，`RESTORE_POLICY=agent/off/always`；identity 不过自动回退指针 | agent 能自主发起；`off` 返回 `restore_disabled`；只改人脸 ROI |
| 13 | **HTTP API 收口 + rt CLI + undo**：补齐剩余端点、CLI 真实调用、连续 undo 到任一历史产物 | 端点全通；退出码与提示正确；undo 可连续回退 |
| 14 | **终端向导**：删 `.env` 重跑能完整引导，错误 Key 可重试，Key 不进日志/`.pi`/命令行 | 引导闭环；Key 不泄漏 |
| 15 | **Pi 接入 + 裁片自检闭环**：`rt` 在 Pi 的 bash 可调用，`/skill:portrait-retouch` 按流程走，VLM 只收到 crop | 流程按 8.1 执行；配额生效 |
| 16 | **端到端 + 阈值标定**：低/中/高像素三张样例跑通，用样例回标 6.3 阈值写进 `qc.py` 与 SKILL.md，记录真实耗时 | 三档样例通过；阈值落定；耗时有数 |

## 4. 已知的边角（不阻塞，记着别忘）

1. **记忆层还差两件**：`face_hash` 未做；`attempts.jsonl` 未做；`POST /memory/record` 目前需显式调用（阶段 12 接自动记录）。
2. **断连不退配额**：客户端中途断开时 `PendingArtifact` 回滚产物但不退额度（Drop 里不知道算子）。用户已同意先不管。
3. **牙齿/眼白阈值是经验值**：等阶段 16 用样例回标。
4. **Windows 未实机验证**：目前只在 Linux 跑通；待验证项是 `.venv/Scripts/python.exe` 路径、torch 安装源、icacls 与长路径（阶段 13/14 适配）。
5. **人脸检测仍是 YuNet**：阶段 10 换 RetinaFace（计划），FaceMesh 关键点已在阶段 7 提前接入。

## 5. 怎么继续

```bash
# 全量测试
cd "/home/lijinghai/DS Bot/whiten" && cargo test
cd "/home/lijinghai/DS Bot/whiten/worker" && ../.venv/bin/python -m unittest discover -s tests -t .

# 真模型慢速用例
WHITEN_RUN_SLOW=1 WHITEN_MODELS_DIR=../models ../.venv/bin/python -m unittest discover -s tests -t .

# 起服务
cd "/home/lijinghai/DS Bot/whiten" && WHITEN_ROOT="$PWD" WHITEN_PORT=18780 WHITEN_WARMUP=off \
  RUST_LOG=warn cargo run --quiet --bin whiten-server
```

下一个动作：**阶段 11（身份一致性）**。
