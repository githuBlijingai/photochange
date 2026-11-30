# 进度总览（2026-11-30 00:55 快照）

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
| 决策记录 | `/home/lijinghai/DS Bot/whiten/docs/decisions.md`（D-001 ~ D-047） |
| Rust 后端 | `backend/src/`：`api.rs`（HTTP）、`session.rs`（会话/undo）、`guard.rs`（白名单/配额）、`worker/`（子进程协议）、`weights.rs`（外部权重自动下载）、`memory/`（记忆层） |
| Python worker | `worker/whiten_worker/`：`__main__.py`（JSONL 主循环）、`ops.py`、`whiten.py`、`teeth.py`、`landmarks.py`、`parse.py`、`qa.py`、`identity.py`、`restore.py`、`view.py`、`prefetch.py`、`qc.py`、`gate.py`、`models/` |
| 模型权重 | `models/`（813MB，含 104MB MUSIQ、271MB GPEN；`models/hf/` Swin2SR 93MB） |
| Python 环境 | `/home/lijinghai/DS Bot/whiten/.venv/`（1.5GB，Python 3.12.3） |
| 样例图 | `samples/`（人脸、暖光、微笑 CC0、超分输入等） |
| 运行时产物 | `sessions/`（会话与产物）、`renders/`、`memory/`（指纹与经验库） |
| 目标运行机 | Windows `d:\美白\`（开发验证在 Linux x86_64） |
| Pi / Node | 项目内 `.pi-runtime/`：`whiten-setup pi` 自安装 Node 26.13.1 + Pi 1.7.0（不入库，不碰系统 Node） |
| Windows 安装 | Release 里的 `whiten-installer.exe`（2.8MB）装完整包到 `%LOCALAPPDATA%\whiten`，开始菜单 + 卸载项 |

环境变量（每个新 shell 都要）：

```bash
export RUSTUP_HOME="/home/lijinghai/DS Bot/.rustup"
export CARGO_HOME="/home/lijinghai/DS Bot/.cargo"
export PATH="/home/lijinghai/DS Bot/.cargo/bin:$PATH"
```

## 2. 已完成：15 个编号阶段（1–14 + 17 记忆层）+ 加固轮

> 进度口径按 PLAN 编号：已完成 15 个；加固轮不计入编号（是一轮额外排查）。下一个编号阶段是 15。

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
| 10 | 质量评估 + 姿态进 gate | MUSIQ（vendor 纯 torch 实现）+ 手工分兜底；`/analyze` 用 FaceMesh 算 yaw/roll/eye_open 交给 gate | MUSIQ 68.76 vs 模糊 18.57、1.4s/张；缺权重时降级手工分（89.1 vs 54.7）并写原因；face_test 33.9°→warn、正脸 -0.6°→pass；Python 133 项、Rust 78+18 |
| 11 | 身份一致性 | ArcFace `w600k_mbf` 13MB ONNX（onnxruntime CPU）+ Umeyama 5 点对齐；`/identity` 与侧脸/遮挡降级 | 同人同机位 0.9672、同人跨姿势 0.7248、不同人 ≤0.106；侧脸 yaw 45.5°→degraded、遮脸→no_face；`/pool` arcface hot+pinned+13MB；Python 145 项、Rust 78+19 |
| 12 | 人脸修复 | GPEN 512（271MB 不入库、vendor 纯 torch、用完即 release）；`POST /restore` 预检 identity + gate，复检不过自动回退 | 默认 strength 0.8：identity 0.9619、roi 0、pointer 1、`restores_used 1`、第二次 429；off→403、无脸/gate reject→422、reason 空→400；身份回退 pointer 0、产物空；Python 150 项、Rust 78+24 |
| 13 | API 收口 + CLI + undo | `/export`（identity 硬闸门、QC fail 409/force）、`/preview`、`/crop`；`rt` 17 个子命令真实调用、`.rt-context.json`、退出码 0/1/2 | preview 18ms、crop 362×512/44ms；undo 2→1→0 每步可导出、再 undo 409；服务不可达 exit 2、404 exit 1；`/ground` 仍 501；Rust 80+27、Python 150 |
| 14 | 终端向导 | `whiten-setup` 六子命令 + `prefetch` 9 项权重表；config 实测校验、`.env` 0600；launch 日志落 `sessions/server.log` | check 拦下 Node 18；deps `Checked 11 packages`；401→改 Key→通过；已有 .env 的 k/r/EOF；拉起服务 10s ready、缺 pi 报错；Rust 84+27、Python 159 |
| 17 | 记忆层（提前做） | 三层记忆、pHash 指纹、n<3 经验只展示不推荐、原子写、库内无图 |
| 加固轮 | 阶段 5 后按错误类型二轮排查 | 修 6 个静默错误：多脸取错对象、断连产物悬空、同会话并发交错、undo 后 mask 残留、tile 网格未落盘、尺寸变化仍逐像素比 |
| P0 加固 | 并发审查的 6 条（4 P0 + 2 P1） | undo 沿父链（id/parent_id）、QC 按产物 id 挂、undo 拿 op_lock 撞任务 409、超时杀 worker 重启、暂存文件 UUID + 原子改名；见 `docs/19-p0-hardening.md` |

另有增量（不计入阶段编号）：**外部权重首次启动自动下载**、**项目内 Pi 运行时**、**P0 并发加固**。`whiten-setup launch` 前台带进度、
`whiten-server` 后台下载，`/health.weights` 暴露状态，`/restore` 在下载中返回 503 带进度、
失败才给 README 手动步骤；`WHITEN_AUTO_PREFETCH=off` 可关。细节见 `docs/18-auto-weights.md`。
Pi 运行时与 launch 的查找顺序见 `docs/17-wizard.md` 第 9 节。

当前测试基线：

- Rust：`105` 单测（lib 95 + rt 2 + setup 7 + installer 1）+ `30` 集成（1 项 `#[ignore]` 需真模型），**0 warning**
- Python：`159` 项（1 skipped，真模型用例需 `WHITEN_RUN_SLOW=1`）

## 3. 剩余：2 个编号阶段（15–16）

| 阶段 | 要做什么 | 怎么算完成 |
|---|---|---|
| 15 | **Pi 接入 + 裁片自检闭环**：`rt` 在 Pi 的 bash 可调用，`/skill:portrait-retouch` 按流程走，VLM 只收到 crop | 流程按 8.1 执行；配额生效 |
| 16 | **端到端 + 阈值标定**：低/中/高像素三张样例跑通，用样例回标 6.3 阈值写进 `qc.py` 与 SKILL.md，记录真实耗时 | 三档样例通过；阈值落定；耗时有数 |

## 4. 已知的边角（不阻塞，记着别忘）

1. **记忆层还差两件**：`face_hash` 已实现（`identity.face_hash`）但还没接进 `memory/fingerprints.json`；`attempts.jsonl` 未做；`POST /memory/record` 目前需显式调用（阶段 12 接自动记录）。
2. **断连不退配额**：客户端中途断开时 `PendingArtifact` 回滚产物但不退额度（Drop 里不知道算子）。用户已同意先不管。
3. **牙齿/眼白阈值是经验值**：等阶段 16 用样例回标。
4. **Windows 未实机验证**：目前只在 Linux 跑通；待验证项是 `.venv/Scripts/python.exe` 路径、torch 安装源、icacls 与长路径（阶段 14 适配）。
6. **`/ground` 仍 501**：GroundingDINO 690MB + SlimSAM 300MB，本机 3GB 内存跑不动（D-038）；队列优先级带/去重键也未做。
7. **向导的 Windows 路径未实机**：Node/Pi 可自安装到 `.pi-runtime`（`whiten-setup pi`）并用 stub 验证了 launch，但真 TUI、模型登录与 `.pi` skill 留阶段 15；Windows 的 `icacls`/`pi.cmd` 未实机。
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

下一个动作：**阶段 15（Pi 接入 + 裁片自检闭环）**。
