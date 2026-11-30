# AGENTS.md — 给开发 agent 的协作说明

这个仓库是**人像精修 Agent**：Rust 后端（`backend/`）+ Python 常驻模型进程（`worker/`）。
所有编排、状态、安全策略在 Rust；Python 只接受文件路径与参数、跑模型、写回文件、返回指标。

## 先读什么

1. `PLAN.md` —— 需求、架构、17 个阶段的验收标准（唯一需求来源，不要自立需求）。
2. `PROGRESS.md` —— 已完成到哪、每阶段的验收证据。
3. `docs/decisions.md` —— D-001~D-047，**只追加、不改写**。动手前先看有没有已拍板的决策。
4. `docs/10-status.md` —— 里程碑快照（走到哪、还剩什么、已知边角）。

## 硬边界（不要破）

- **只用 Rust 与 Python**。不加 shell / bat / ps1 脚本；不做 TS 前端；不引入 MCP；不引入 PyO3。
- **双平台**：Windows x86_64 与 Linux x86_64 都要能跑。平台专属 API（`os.uname`、`/proc`）要判存在。
- **线程数按物理核**，统一走 `worker/whiten_worker/hardware.py`；禁止 `cpu_count()//2`（有源码扫描测试守着）。
- 图片读写一律走 `np.fromfile` + `cv2.imdecode`（中文路径安全），不要用 `cv2.imread`。
- Python 侧启动即劫持 stdout（`protocol.py`），模型里随手 `print` 不会污染 JSONL 协议——这是故意的，别改。
- Rust 侧 `std::sync::Mutex` 守卫绝不跨 `await`；会话级串行化用 `tokio::sync::Mutex`。
- 产物回滚用 `PendingArtifact` Drop 守卫；算子失败必须退还配额（`refund_change` / `refund_upscale` / `refund_restore`）。
- 产物身份用 `Artifact.id` / `parent_id`：undo 沿父链走，QC 按请求前记录的产物 id 挂，不要再按 `pointer` 推断历史。
- worker 超时会杀进程重启（`deliberate_restart` 不计崩溃预算）；产物先写 UUID 临时文件、提交时原子改名，别直接写最终路径。
- 未实现的端点返回 **501**（不是 404）；路径含 `..` 一律 **403**。

## 环境搭建（新机器）

```bash
# 1) Rust 工具链（1.100）
export RUSTUP_HOME="/home/lijinghai/DS Bot/.rustup"
export CARGO_HOME="/home/lijinghai/DS Bot/.cargo"
export PATH="/home/lijinghai/DS Bot/.cargo/bin:$PATH"

# 2) Python 环境（不入库）
python3.12 -m venv .venv
.venv/bin/python -m pip install -r worker/requirements.txt

# 3) 模型：仓库带 6 个权重（含 53MB 部件定位、13MB ArcFace）。另外三个超 GitHub 单文件上限，
#    首次启动会自动下载（whiten-setup launch 前台带进度；whiten-server 后台下），不用手动 curl：
#    - models/gpen/pytorch_model.pt（271MB，人脸修复）→ 就绪前 /restore 返回 503
#    - models/musiq/musiq_koniq_ckpt-e95806b9.pth（104MB，MUSIQ 质量分）→ 缺了 /metrics 降级手工分
#    - models/retouch/joint_20210926.pth（218MB，去瑕疵，阶段未实现）
#    自动下载失败（离线/代理/磁盘满）才按 README「手动下载的权重」手动补；也可重跑 whiten-setup prefetch。
#    离线机器用 WHITEN_AUTO_PREFETCH=off 关掉自动下载。

# 4) Pi（可选，whiten-setup launch 用）：项目内自安装 Node 26.13.1 + Pi 1.7.0
target/debug/whiten-setup pi
#    只写 .pi-runtime/{node,pi,agent}，不碰系统 Node/PATH；launch 缺了会自动补
#    launch 查找顺序 PI_BIN > .pi-runtime/pi/bin/pi > PATH，用项目内那份时自动补
#    Node PATH 与 PI_CODING_AGENT_DIR，见 docs/17-wizard.md 第 9 节
```

Windows 上把 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

## 测试（提交前必须全绿）

```bash
cargo test                                                    # Rust：单测 + 集成
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .

# 真模型慢速用例（几十秒到几分钟）
WHITEN_RUN_SLOW=1 WHITEN_MODELS_DIR=../models ../.venv/bin/python -m unittest discover -s tests -t .
# 无模型环境下跳过真模型用例
WHITEN_SKIP_MODEL_TESTS=1 ../.venv/bin/python -m unittest discover -s tests -t .
```

当前基线：Rust 105 单测（lib 95 + rt 2 + setup 7 + installer 1）+ 30 集成（1 ignored）、0 warning；Python 159 项（1 skipped）。

## 千万不要提交

`.venv/`、`target/`、`sessions/`、`renders/`、`memory/`（运行时经验库）、`.smoke/`、`__pycache__/`、
`models/_*.png`（调试输出）、`models/usage.json`、`models/retouch/joint_20210926.pth`（218MB）、
`models/musiq/*.pth`（104MB）、`models/gpen/*.pt`（271MB）——后三个超 GitHub 单文件上限，`.gitignore` 已排除。
这些都在 `.gitignore` 里，别用 `git add -f` 加上去。

## 开发约定

- **一步步按 PLAN 第 10 节阶段顺序做**，不要跳阶段；每阶段完成就更新 `PROGRESS.md` 并写 `docs/NN-*.md`。
- 遇到要拍板的取舍（模型选型、默认参数、边界行为）**先问用户**，别自己定；定了就记 `decisions.md`。
- 验收证据写具体命令与数字（如 "mask 外 0 像素改动、0.18s"），不要写"已验证"。
- 错误码到 HTTP 状态的映射集中在 `backend/src/error.rs`，新增错误码要加映射与测试。
- 算子白名单在 `backend/src/guard.rs` 的 `Op::ALL`；未开放算子必须 501，且**在扣配额之前**拒绝。
- Python 侧新增算子：`worker/whiten_worker/ops.py` 里加函数 + `OP_TABLE` 注册，补 `worker/tests/` 用例。
- 文档、注释、提交信息用中文；提交信息一句话说明"改了什么、为什么"。

## 当前状态与下一步

- 已完成 15 个编号阶段（PLAN 1–14、17 记忆层）+ 加固轮 + P0 并发加固（6 条，见 `docs/19-p0-hardening.md`）；阶段 15–16 待做。
- 下一步：**阶段 15 Pi 接入 + 裁片自检闭环**。之后 16 端到端标定。
- Windows 由 `.github/workflows/windows.yml` 构建：`whiten-installer.exe`（轻量安装器）+ `whiten-windows-x64.zip`（完整包）；tag `v*` 发 Release，push main 只出 artifact。Windows 运行时尚未实机验证。
- 外部权重不再要求用户手动下：见 `docs/18-auto-weights.md`（launch 前台下、server 后台下，失败才给手动步骤）。
- 已知边角：`face_hash` 已实现但未接进记忆层、`attempts.jsonl` 未做；GPEN 权重 271MB 不入库；`/ground` 仍 501（D-038）；队列优先级带去重未做；向导的 Windows 路径未实机（Pi 用 stub 验证过 launch）；断连不退配额（用户同意先不管）；牙齿/眼白阈值等阶段 16 回标；
  Windows 未实机验证。
