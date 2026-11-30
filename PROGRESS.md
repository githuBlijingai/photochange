# 实施进度

对照 `PLAN.md` 第 10 节的 17 个阶段。每完成一个阶段更新一次，不攒到最后。

状态：✅ 完成并验证 / 🚧 进行中 / ⬜ 未开始

> 需要"一眼看清走到哪、还剩什么"时看 [docs/10-status.md](docs/10-status.md)（里程碑快照）。
> 仓库：<https://github.com/githuBlijingai/photochange>（文档与模型一并入库，其他机器的 agent 可直接拉取开发）。

| 阶段 | 内容 | 状态 | 验证证据 |
|---|---|---|---|
| 1 | Rust workspace + 配置 + 会话 + 守卫骨架 | ✅ | `cargo build` 通过（0 warning）；`cargo test` 35 项全过；冒烟：`/health`、`POST /session`、`GET /session/{id}`、`undo` 空栈回 409、未实现端点回 501、`../../..` 逃逸回 403、不存在文件回 404 |
| 2 | worker 协议 + 模型池骨架 | ✅ | `cargo test` 42 单测 + 6 集成全过；Python 11 项池测试全过；冒烟：`/health` worker=ready/device=cpu、`/pool` 480/4096MB、`/pool/pin`、`/pool/release` 生效；崩溃 4 秒内重启、脏 stdout 不崩、超时正确报错 |
| 3 | 确定性 QC + gate | ✅ | Python 38 项测试全过；Rust 63 单测 + 7 集成；2048×1365 全量 425ms（<1s）；改 1 像素报 1、高斯模糊 oversmooth 掉到 <0.55、注入接缝 >1.35；`GET /qc/{id}` 与 `POST /diff` 真服务跑通，meta.json 记住 last_qc |
| 4 | 超分模块 | ✅ | 512→2048 严格 2048×2048；seam pass(1.0)；峰值 1088MB（<6GB）；**242.8s/张**（4 核，需真实权重）；Python 54 项、Rust 63 单测 + 7 集成；真模型 E2E 66.6s 通过（`-- --ignored`） |
| 5 | 磨皮模块 | ✅ | 尺寸不变、ROI 外 0 改动、oversmooth 1.01（≥0.55）、3.0s/张；无脸 422 `no_face`、gate reject 422 且 0 产物；Python 71 项、Rust 63 单测 + 7 集成；真模型用例 2.2s 通过；线程数统一由 hardware 模块按物理核配置（4 线程） |
| 6 | 美白 + 影调/色彩算子 | ✅ | `whiten` 512×512 尺寸不变、mask 外 **0** 像素改动（自动 QC 与 `GET /qc` 双确认）、plaster 0.254、color_shift 1.531、0.18s；眼睛/嘴唇 mask=0；`strength=0` 时 changed_px=0；暖光样例 r/b=2.15 → factor 0.60、applied 0.21 并带警告；Python 97 项（新增 24）、Rust 75 单测 + 8 集成全过、0 warning；`/whiten`、`/op`（brighten/curve/hsl/box/whiten=0）、undo 后 QC 仍带 mask、失败退配额、未开放算子 501 |
| 7 | 牙齿美白 + 眼白亮眼 | ✅ | FaceMesh 478 点 + 虹膜（4.7MB ONNX，6.7ms/脸）；牙齿 mask 145px/嘴区 25.6%、L +6.35、b -1.08、ROI 外 0；眼白 L +3.25、a/b 漂移 <0.1、ROI 外 0；闭嘴样例 422 `no_teeth` 且 0 产物/0 配额；Python 107 项、Rust 75 单测 + 9 集成全过、0 warning；HTTP 冒烟含 `/pool` facemesh hot、undo 后 mask 保留 |
| 8 | 定位 + oneclick | ✅ | `/parse`：BiSeNet 19 类 ONNX 53MB、0.223s；`smile_cc0` skin 26.6% / face 21.0% / hair 15.4% / neck 7.3% / lips 0.94%，落点图见 docs/11；`/oneclick` 默认 512→2048 自动超分 + 磨皮 0.7 + 美白 0.35，整条 212.1s、3 步全 pass（seam 1.0、roi 0、plaster 1.559）、`pointer 3`、只扣 1 次变更；`smile_cc0` strength=1.0 停在 whiten（color_shift 9.878、plaster 7.432，给 suggest）且指针留在磨皮、失败产物已删；无人脸 422 且 0 产物/0 配额；Python 119 项、Rust 78 单测 + 14 集成（9 + 5 HTTP）全过、0 warning |
| 9 | 常驻池 + 队列 | ✅ | 预热改按评分挑前 3（`WHITEN_WARMUP=auto`，实测 `sr_swin2sr/retouch/retinaface`）；TTL 巡检任务 60s 一轮、队列忙时跳过，实测 `ttl_unloads 3` 且计数保留（retinaface 9 / retouch 19 / sr 14）；同模型并发只加载一次（`pool_reentry` 闸门 + 测试）；`/pool` 增 `queue_depth`、`fast_worker`、`stale` 兜底；**QC 快通道**：第二个 worker 跑 `/qc`、`/diff`、指纹，模型 worker 被占住 3s 时 `/qc` <2s 返回、实测 0.04s；Python 123 项、Rust 78 单测 + 16 集成全过、0 warning；细节见 docs/12 |
| 10 | 质量评估 + pose 进 gate | ✅ | **MUSIQ 可用**（vendor 的纯 PyTorch 实现，权重 104MB 不入库）：face_test **68.76** vs 高斯模糊 **18.57**、smile **74.32**，加载 1.6s、单张 1.4s；权重缺失时 `/metrics` 降级手工分（89.1 vs 54.7）并写原因、`score_source` 标明来源；`/analyze` 用 FaceMesh 算 yaw/roll/eye_open 交给 gate（face_test 33.9°→warn、smile 眯眼 0.238→warn、retouch_example_1 -0.6°→pass），`landmarks.points=478`；检查类端点只占 checks；Python 133 项、Rust 78 单测 + 18 集成全过、0 warning；细节见 docs/13 |
| 11 | 身份一致性 | ✅ | ArcFace `w600k_mbf` 13MB ONNX（onnxruntime CPU，94–128ms/对）：同人同机位 **0.9672**、同人跨姿势 **0.7248**（167MB 的 r50 也只有 0.767），不同人 0.106/0.102/0.028 全部 <0.5；`POST /identity` 真服务通过；`aligned:false` 覆盖 `no_face`/`pose`/`pose_unavailable`（合成侧脸 yaw 45.5°→degraded、黑块遮脸→no_face、cosine 为 null），不假通过；`/pool` 实测 arcface `hot + pinned + 13MB`；Python 145 项（+12）、Rust 78 单测 + 19 集成（1 ignored）全过、0 warning；细节见 docs/14 |
| 12 | 人脸修复（agent 决定） | ✅ | GPEN 512（`pytorch_model.pt` 271MB 不入库，vendor 纯 torch，71M 参数）：加载 3.6–14s、单张 **6–12s**、峰值 RSS 1496MB、用完即 release；`POST /restore` 按 policy→reason→gate→identity 预检→配额→生成→identity 复检+QC 顺序执行；`off` → 403 `restore_disabled`，无脸/gate reject → 422 且 0 配额，reason 空 → 400；成功（face_test，默认 strength 0.8）identity **0.9619**、`roi_outside_identical=0`、`pointer 1`、`restores_used 1`、第二次 429；身份回退实测（阈值抬到 0.99）`applied:false`、pointer 0、产物为空、配额仍 1；Python 150 项（+5）、Rust 78 单测 + 24 集成（1 ignored）全过、0 warning；细节见 docs/15 |
| 13 | HTTP API + rt CLI + undo | ✅ | 补齐 `/export`（identity 硬闸门、QC fail→409、`force` 只跳 QC、落在 renders/）、`/preview`（1024 JPEG，18ms）、`/crop`（100% 裁片 362×512、scale 1.4587、44ms）；`rt` 17 个子命令全部真实调用，`.rt-context.json` 记住会话，退出码 0/1/2（undo 到底 409→1、服务不可达→2、404→1）；undo→export 链路 pointer 2→1→0 每步可导出、再 undo 409；Python 150 项、Rust 80 单测 + 27 集成（1 ignored）全过、0 warning；`/ground` 仍 501（本机 3GB 内存跑不动 1GB 模型，D-038）；细节见 docs/16 |
| 14 | 终端向导 | ✅ | `whiten-setup` 六个子命令：`check`（Python 3.12.3 ✅ / Node v18 ❌ / cargo ✅ / 4.6GB ✅，exit 1）、`deps`（uv 项目内缓存 + pip 回退，`Checked 11 packages in 189ms`）、`prefetch`（9 项权重表，3 个外部 + HF 缓存 + SHA-256 + Range 续传，`--check` exit 0）、`config`（六服务商，401→改 Key→通过，`.env` 0600；已有文件的 k/r/EOF 三条路径）、`launch`（拉起 server、日志落 `sessions/server.log`、10s ready、缺 pi 中文报错 exit 1）；Pi 未安装、Windows 未实机；Python 159 项（+9）、Rust 84 单测（lib 78 + rt 2 + setup 4）+ 27 集成（1 ignored）全过、0 warning；细节见 docs/17 |
| 15 | Pi 接入 + 裁片自检闭环 | ⬜ | |
| 16 | 端到端 + 阈值标定 | ⬜ | |
| 17 | **记忆层** | ✅ | `cargo test` 63 单测 + 6 集成全过；Python 17 项全过；冒烟：冷启动 `available=false`、同标签记录 3 次后 `advisory_only=false`、同图二次进入命中指纹+经验、`/memory/stats` 与 `rollback` 正确、`memory/` 里 grep 不到 base64 与 sessions 路径；细节见 [docs/03-memory.md](docs/03-memory.md) |

## 阶段 14 交付物（终端向导）

```
worker/whiten_worker/prefetch.py   9 项权重表、Range 续传、大小/SHA-256 校验、HF 缓存
worker/tests/test_prefetch.py      9 项（表唯一性、外部 URL+SHA、缺失/大小不符、HF、--check 返回码）
backend/src/bin/setup.rs           check / deps / prefetch / config / launch / all
Cargo.toml                         rpassword、fs2（ureq 阶段 13 已加）
docs/17-wizard.md
```

## 增量：外部权重首次启动自动下载（docs/18）

阶段 14 的"让用户看 README 手动 curl"改成自动：缺权重时 `whiten-setup launch` 前台带进度下载，
直接起 `whiten-server` 则后台下载；只有失败或 `WHITEN_AUTO_PREFETCH=off` 才提示手动步骤。

| 入口 | 行为 |
|---|---|
| `whiten-setup launch` | 起服务前跑 `prefetch --only gpen,musiq,joint`，终端进度；失败只提醒不拦启动 |
| `whiten-server` | 启动时探测三个文件，缺了就后台 spawn 同一 prefetch；`/health` 立即 ready |
| `/health.weights` | `ready` / `downloading` / `failed` / `disabled` + 最近一行进度 + 兜底 hint |
| `POST /restore` | gate 之后、扣配额之前检查：下载中 503 带进度；失败才给 README 手动步骤 |

实测：

- 临时 root 只缺 joint：`/health` 报 `downloading`、`186.0MB / 217.1MB（85%）`；约 8s 后
  `ready`，文件 227,618,450 字节、SHA-256 `c9e1388b…78351a` 与仓库内副本一致；服务全程
  `state=ready`，模型 worker 与 QC 快通道正常。
- 缺 gpen + `WHITEN_AUTO_PREFETCH=off`：`/health.weights` 为 `disabled` 且带 README hint；
  `POST /restore` → 503 `model_unavailable`，`restores_used 0`、产物 0。
- `whiten-setup prefetch --only gpen,musiq,joint` 三个都在时 → 3 项已就绪、exit 0。
- 测试：Rust lib 84 + rt 2 + setup 4 = 90 单测、30 集成（1 ignored）、0 warning；Python 159 不变。

```
backend/src/weights.rs              探测、后台 prefetch、状态机与 503 措辞
backend/src/bin/server.rs           启动时探测并 autostart
backend/src/bin/setup.rs            launch 先跑 prefetch（失败不拦）
backend/src/api.rs / config.rs      /health.weights、/restore 闸门、WHITEN_AUTO_PREFETCH
backend/tests/http_endpoints.rs     2 项（/health.weights、下载期间 restore 不扣配额）
docs/18-auto-weights.md
```

## 增量：项目内 Node + Pi 自安装（阶段 15 前置）

本机系统 Node 18 不满足 Pi（要求 >= 22.19），家目录只读。改成**项目自己装、只写
`.pi-runtime/`、不碰系统 Node/PATH**：`whiten-setup pi` 下载 Node 26.13.1 官方包
（先对 `SHASUMS256.txt` 校验 SHA-256）→ 解压 → 用自带 npm 装
`@earendil-works/pi-coding-agent` 1.7.0。`launch` 缺 Pi 时自动跑同一段，也支持
`NODE_MIRROR` / `PI_NPM_REGISTRY`。

| 项 | 行为 |
|---|---|
| `whiten-setup pi` | 自安装 Node + Pi；幂等，已就绪约 0s |
| 下载 | 官方源 60MB；`ureq` TLS 被拒时自动回退 `curl`；`NODE_MIRROR` 可换镜像 |
| 校验 | Node 包对 `SHASUMS256.txt` 校验后才解压；zip 走 zip-slip 防护 |
| 隔离 | 只写 `.pi-runtime/{node,pi,agent,.npm-cache}`；仅 pi 子进程临时前置自带 Node PATH |
| `launch` | `PI_BIN` > `.pi-runtime` > PATH；缺了自动装；自动设 `PI_CODING_AGENT_DIR` |

实测：

- 清空 `.pi-runtime` 后 `whiten-setup pi`：下载 60.0MB → SHA-256 校验 → 解压 →
  npm `added 123 packages in 30s` → `Pi 1.7.0 已就绪`；第二次跑立即返回。
- 官方源在本机 `ureq` 握手失败（`tls connection init failed`），自动回退 `curl` 后成功；
  `NODE_MIRROR=https://npmmirror.com/mirrors/node` 也可直接下载。
- `whiten-setup launch` 用 stub 替 pi：10s 服务 ready → `启动 pi（…）`，
  stub 收到 `WHITEN_SERVER`，exit 0。
- `check`：Python 3.12.3 ✅ / Node v26.13.1（项目内）✅ / cargo ✅ / 磁盘 3.4GB ❌
  （本机装了运行时后低于 4GB 门禁；目标机 16GB 不受影响）。
- 测试：Rust lib 91（+7：平台映射、tar.gz/zip 解压、SHA-256、zip slip、查找与环境注入）
  + rt 2 + setup 6 = 99 单测、30 集成（1 ignored）、0 warning；Python 159 不变。

```
backend/src/pi_runtime.rs           下载/校验/解压、自安装、查找与 pi 环境
backend/src/bin/setup.rs            pi 子命令、launch 自动补装、check 的 Node 警告
backend/Cargo.toml                  flate2 / tar / zip / sha2
docs/17-wizard.md                   第 9 节：自安装、镜像、隔离
```

## 增量：首次启动并入 `launch`

模型 Key 改为**启动时在交互终端里填**，不再要求先跑 `whiten-setup config`：

- `launch` 缺 `.venv` 先 `deps`；缺 Key（`.env` 和环境变量都没有）就在当前终端进入
  `config`，填完才继续；校验失败支持 `[r]` 重试 / `[k]` 改 Key / `[b]` 改 Base URL / `[q]` 退出；
- `all` 不再写 `.env`，只做 check → deps → pi → prefetch，最后提示 `launch`；
- README 改成一条启动命令：`whiten-setup launch`。

本机按要求未启动服务；新增 setup 单测（Key 为空不算已配置），当前基线
Rust 99 单测（lib 91 + rt 2 + setup 6）+ 30 集成（1 ignored）。

## 增量：Windows exe 的 GitHub Actions 构建

新增 `.github/workflows/windows.yml`：push `main`（backend/Cargo/workflow 变更）或手动
`workflow_dispatch` 时在 `windows-latest` 上 `cargo build --release --locked --bins`，
把 `whiten-server.exe`、`rt.exe`、`whiten-setup.exe` 和 README/AGENTS 打成
`whiten-windows-x64.zip` 上传 artifact。

实测（run <https://github.com/githuBlijingai/photochange/actions/runs/46375188522>）：约 2 分 16 秒
成功；artifact 4.8MB，解压后三个文件均为 `PE32+ executable (console) x86-64`：

| 文件 | 大小 |
|---|---|
| `whiten-server.exe` | 4.4MB |
| `whiten-setup.exe` | 3.2MB |
| `rt.exe` | 2.9MB |

第一次跑失败（E0583 `file not found for module memory`）：`.gitignore` 里的 `memory/`
把 `backend/src/memory/` 源码目录也忽略了，模块一直没进仓库，本地有文件所以 Linux 构建
一直没暴露。改成 `/memory/` 并补提交 `backend/src/memory/{mod,hints,store}.rs`（5392749），
第二次构建通过。

## 增量：Windows 轻量安装器

新增 `whiten-installer`（Rust，约 2.8MB）：从 GitHub Release 下载完整包 →
装到 `%LOCALAPPDATA%\whiten`（可 `--dir`）→ 开始菜单入口 → 注册 HKCU 卸载项 →
自动进 `whiten-setup launch`。开始菜单入口是 `whiten-setup.exe` 的无参副本（无参默认
`launch`），靠同目录 `install.json` 的 `install_dir` 找到真实安装目录，不依赖 .lnk/COM。

首次启动如果没有系统 Python 3.12，`deps` 会下载 Windows embeddable Python 3.12.10 到
项目内 `.python/`，补 `_pth`、装 pip，再装 `worker/requirements.txt`；只写项目目录，
不装系统运行时、不改 PATH。

实测（本机只做轻量验证，不下载 Windows 包）：

- 本地假包 `--bundle X.zip --dir ... --no-launch`：安装、`install.json`、`uninstall.exe` 正确；
- `--uninstall` 删目录成功；zip slip 单测通过；
- Windows 编译在 Actions 通过（run 46378814539），Release `v0.1.0` 资产：
  `whiten-installer.exe` 2.8MB、`whiten-windows-x64.zip` 329.4MB。

```
backend/src/bin/installer.rs       安装/卸载、下载、解压、开始菜单、注册表
backend/src/download.rs            ureq + curl 回退的下载（Node/Python/安装包共用）
backend/src/bin/setup.rs           无参默认 launch；.python 运行时；嵌入 Python 引导
.github/workflows/windows.yml      tag v* 发布 Release（安装器 + 完整包）
```

## 增量：P0 并发与状态加固（docs/19）

针对 `api.rs` / `session.rs` / `worker/mod.rs` 的 6 条并发审查，全部修复：

| # | 问题 | 改法 |
|---|---|---|
| 01 | 超分期间 undo 会先成功、随后 commit 又把指针推回去 | undo 也拿 `op_lock`；任务在跑时 `try_lock` 失败回 409 |
| 02 | A→B→undo→C 后再 undo 回到 B | `Artifact` 加 `id` / `parent_id`，undo 与参照图都沿父链 |
| 03 | B 推理期间检查 A，QC 挂到 B | `attach_qc(Option<Uuid>, qc)` 按产物身份挂 |
| 04 | QC 返回时切了版本会串图 | `/qc` 请求前快照产物 id，返回后按 id 保存 |
| 05 | 超时只删 pending，旧任务继续占着单线程 worker | 超时杀进程，走 `on_child_exit` 重启；主动重启不计崩溃预算 |
| 06 | 失败/重试复用同名暂存文件，迟到写覆盖新产物 | 产物写 `.part-<uuid>.png`、提交时原子改名；mask 名带 UUID |

对外变化：undo 撞任务回 409；变更类响应的 `result.output` 改为最终路径；`meta.json`
新增产物 `id` / `parent_id` / `current_artifact`，`undo_depth` 改为父链深度；mask 文件名
带 UUID。细节见 `docs/19-p0-hardening.md`，决策 D-046/D-047。

```
backend/src/session.rs        Artifact id/parent_id、undo 父链、QC 按 id、临时文件
backend/src/api.rs            undo 拿锁、QC 快照 id、result.output 改为最终路径
backend/src/worker/mod.rs     超时杀进程重启、deliberate_restart 不计崩溃预算
backend/tests/http_endpoints.rs       undo 分支断言（A→B→undo→C→undo 回 A）
backend/tests/worker_integration.rs   超时后 6s 内重启、restarts 不涨
docs/19-p0-hardening.md
```

验证（本机轻量跑法）：`cargo test --lib --bins` 105 项全过；`http_endpoints` 14 项
（跳过 6 个重模型用例）+ `oneclick_gate_reject` 1 项全过；`worker_integration` 7 项
（跳过 3 个重模型用例）全过，含超时杀进程重启。真模型用例按用户要求不在 4GB 本机跑。

## 阶段 13 交付物（API 收口 + CLI + undo）

```
worker/whiten_worker/view.py        preview（长边 1024）与 crop（100% 局部裁片）
worker/whiten_worker/__main__.py    preview / crop 方法
backend/src/api.rs                  POST /export、GET /preview/{id}、GET /crop/{id}
backend/src/bin/rt.rs               17 个子命令、.rt-context.json、退出码 0/1/2
backend/src/error.rs                qc_failed→409、identity_failed→422
backend/tests/http_endpoints.rs     3 项（preview/crop、export、undo+export）
docs/16-api-cli.md
```

## 阶段 12 交付物（人脸修复）

```
worker/whiten_worker/restore.py     GPEN 512 推理、5 点对齐、羽化贴回、二值 ROI mask
worker/whiten_worker/models/vendor/gpen/gpen.py   生成器结构（ModelScope, Apache-2.0）
worker/whiten_worker/models/vendor/gpen/ops.py    FusedLeakyReLU / upfirdn2d 纯 PyTorch
worker/whiten_worker/__main__.py    restore 方法（ensure → 推理 → release）
worker/tests/test_restore.py        5 项（几何 3 + 真权重 2）
backend/src/api.rs                  POST /restore：policy/reason/gate/identity/QC/回退
backend/src/guard.rs                refund_restore（worker 报错才退）
backend/src/error.rs                identity_unavailable/identity_drift → 422
backend/tests/http_endpoints.rs     5 项（off/reason/gate reject/成功/身份回退）
docs/15-restore.md
```

## 阶段 11 交付物（身份一致性）

```
worker/whiten_worker/identity.py    ArcFace ONNX + Umeyama 5 点对齐 + 侧脸闸门 + face_hash
worker/whiten_worker/loaders.py     arcface 池加载器（onnxruntime，不依赖 torch）
worker/whiten_worker/__main__.py    identity 方法（arcface + facemesh 都从常驻池取）
worker/tests/test_identity.py       12 项（数学 4 + 真权重 8，含合成侧脸/遮挡）
backend/src/api.rs                  POST /identity（检查类，不占变更配额）
backend/tests/http_endpoints.rs     +identity_measures_same_person_and_degrades_without_face
models/arcface/w600k_mbf.onnx       13MB（InsightFace buffalo_s，入库；仅限非商用研究）
worker/requirements.txt             onnxruntime==1.32.0
docs/14-identity.md
```

补丁（2026-11-29，阶段 11 冒烟发现）：**`WHITEN_WARMUP=off` 真的不预热了**。原来
`init` 把空列表也当 auto，off 反而加载 480MB、ready 要 24s；现在只有显式 auto 才按评分挑，
集成测试加断言 `status.warmup.is_empty()`。实测 ready 24s → **3s**，启动 `/pool` 0MB，
跑一次 identity 后只加载 arcface+facemesh（23MB）。细节见 docs/12 末尾。

## 加固轮（阶段 5 之后）

按错误类型做的第二轮排查，详见 [docs/07-hardening.md](docs/07-hardening.md)。
修掉 6 个：多脸取错对象、断连产物悬空、同会话并发交错、undo 后 mask 残留、
超分 tile 网格未落盘导致从没查过接缝、尺寸变化仍比逐像素。

补丁（2026-11-29，D-023）：**产物先暂存、生成+校验通过才提交**。原流程先登记产物再生成，
推理期间 `current` 指向半成品；现在 `begin_artifact` 只写 `staging`、不动指针，
`commit_artifact` 才推进，断连/失败 `discard_staging` 原地回滚。
证据：超分进行中 `GET /session` 显示 `pointer 0 / current original.png / staging {seq:1,upscale}`；
中断连接后 `staging null`、`artifacts/` 空目录。Rust `78` 单测 + `9` 集成、0 warning。

补丁（2026-11-29，D-024）：**卸载模型只清 handle，条目与统计保留**。原来 `release`/TTL/淘汰
`pop()` 整个条目，历史 `uses` 跟着消失，评分与阶段 9 预热会选错对象；现在统一走 `_unload()`
（`handle=None`、`state=cold`），重新加载原地复用条目、计数累加。冒烟：release 后
`facemesh cold uses 1 / idle null`，再跑一次 `uses 2 / loads 2`。Python `112` 项。

## 阶段 7 交付物（牙齿 + 眼白）

```
worker/whiten_worker/landmarks.py      FaceMesh 478 点 + 虹膜 + pose（cv2.dnn）
worker/whiten_worker/teeth.py          牙齿/眼白/嘴唇 mask（纯几何 + HSV）
worker/tests/test_teeth.py             10 项（对齐、落点、降级、区域、只动 L）
worker/whiten_worker/ops.py            teeth_whiten / eye_brighten 算子
worker/whiten_worker/loaders.py        facemesh 池加载器
worker/whiten_worker/__main__.py       landmarks 方法、op 接入 FaceMesh
backend/src/error.rs                   no_teeth/no_sclera/landmark_failed → 422
backend/tests/worker_integration.rs    +teeth_and_eyes_end_to_end
models/facemesh/face_landmarker_478.onnx   4.7MB（Apache-2.0）
samples/smile_cc0.jpg                  张嘴样例（Wikimedia Commons, CC0）
docs/09-teeth-eyes.md  docs/img/teeth-mask.png  docs/img/eye-mask.png
```

## 阶段 6 交付物（美白 + 影调/色彩算子）

```
worker/whiten_worker/ops.py             区域掩膜、16 个算子入口、精确合成
worker/whiten_worker/whiten.py          美白算法、光源估计、导向滤波
worker/tests/test_ops.py                24 项（strength=0、掩膜外零改动、五官排除、光源、方向）
worker/whiten_worker/__main__.py        whiten / op 方法
backend/src/guard.rs                    implemented()/signed()/default_strength、退款
backend/src/api.rs                      POST /whiten、POST /op、自动 QC
backend/src/session.rs                  faces_data、产物级 mask、undo 按序号保留
backend/tests/worker_integration.rs     +whiten_and_ops_end_to_end
samples/face_test_warm.jpg              暖光样例（由 face_test 压蓝通道派生）
docs/08-whiten-ops.md
```

## 阶段 5 交付物（磨皮）

```
worker/whiten_worker/models/retouch.py                混合图推理 + ROI 粘贴 + mask 落盘
worker/whiten_worker/models/vendor/skin_retouch/      UNet 结构与 ROI 工具（ModelScope, Apache-2.0）
worker/whiten_worker/faces.py                        YuNet 人脸检测（OpenCV 5 已无 Haar）
worker/whiten_worker/hardware.py                     物理核数与 torch 线程（统一入口）
worker/tests/test_hardware.py                        4 项（含"禁止再猜线程数"的源码扫描）
worker/tools/retouch_bench.py                        验收脚本
worker/tests/test_retouch.py                         8 项（含真模型用例，WHITEN_RUN_SLOW=1）
backend/src/api.rs                                   POST /analyze、POST /retouch
docs/06-retouch.md
```

模型：`models/retouch/pytorch_model.pt`（53MB，磨皮）、`joint_20210926.pth`（227MB，阶段 6 去瑕疵）、
`models/face_detection/`（YuNet 230KB）。

## 阶段 4 交付物（超分）

```
worker/whiten_worker/models/sr_swin2sr.py  分块推理 + 羽化拼接 + 物理核线程
worker/tools/upscale_bench.py              验收/基准脚本（Win/Linux 通用）
worker/requirements.txt                    固定版本，Linux x86 实跑验证
worker/tests/test_sr.py                    16 项（几何/覆盖/接缝/尺寸）
backend/src/api.rs                         POST /upscale（配额 1 次，失败撤回产物）
backend/tests/worker_integration.rs        +upscale_end_to_end（#[ignore]，需真模型）
docs/05-sr.md
```

## 阶段 3 交付物（QC + gate）

```
worker/whiten_worker/imageio.py    中文路径安全读写
worker/whiten_worker/metrics.py    清晰度/高频/噪声/截断/肤色掩膜/ΔE00/PSNR/SSIM
worker/whiten_worker/qc.py         9 项检查 + 建议映射
worker/whiten_worker/gate.py       三档门禁（pass/warn/reject）
worker/tests/test_qc.py            21 项（含性能与 ROI 零容差）
backend/src/api.rs                 GET /qc/{id}、POST /diff
backend/tests/worker_integration.rs  +qc_runs_without_any_model
docs/04-qc.md
```

## 阶段 17 交付物（记忆层）

```
backend/src/memory/mod.rs      门面：hints / record / stats / rollback
backend/src/memory/store.rs    三个文件：指纹、经验、任务行；原子写、坏文件不阻断
backend/src/memory/hints.rs    条件匹配、置信度、advisory 降级
worker/whiten_worker/fingerprint.py   pHash 指纹（cv2，中文路径安全）
worker/tests/test_fingerprint.py      亮度不变性/结构区分性测试
docs/03-memory.md              设计说明与踩坑
```

## 阶段 2 交付物

```
backend/src/worker/protocol.rs   协议解析（响应/进度/脏行）+ 超时表
backend/src/worker/mod.rs        子进程生命周期、写队列、oneshot 表、重启、/health 状态
backend/tests/worker_integration.rs  6 项真进程集成测试
worker/whiten_worker/__main__.py JSONL 主循环 + 方法分发表
worker/whiten_worker/protocol.py stdout 劫持 + 协议原语
worker/whiten_worker/config.py   池参数（环境变量覆盖）
worker/whiten_worker/registry.py 设备探测 + 10 个模型规格
worker/whiten_worker/loaders.py  加载器注册表（当前全是桩）
worker/whiten_worker/models/pool.py 常驻池：预算/槽位/TTL/评分/用量持久化
worker/tests/test_pool.py        11 项池逻辑测试
```

## 阶段 1 交付物

```
Cargo.toml                     workspace + 共享依赖
backend/Cargo.toml             lib + 3 bins（whiten-server / rt / whiten-setup）
backend/src/lib.rs
backend/src/config.rs          Config、RestorePolicy 三态、目录装配
backend/src/error.rs           AppError → {"error":{code,message,hint}}，码表稳定
backend/src/guard.rs           PathGuard、Op 白名单 21 个、Region、FaceSelector、
                               强度钳制、curve 校验、Quota 五类额度
backend/src/session.rs         会话/产物/指针/undo/几何重置/meta 原子写/尺寸探测
backend/src/api.rs             health、session、undo + 10 个 pending 端点
backend/src/bin/server.rs
backend/src/bin/rt.rs          子命令契约（阶段 13 接真实调用）
backend/src/bin/setup.rs       子命令契约（阶段 14 实现）
.env.example  .gitignore
```

## 关键决策

完整清单见 `docs/decisions.md`。这里只留最容易被忘记的几条：

1. **`restore` 不进 `/op` 白名单**：21 个算子走 `/op`，人脸修复单独走 `POST /restore`，因为它有独立的预置条件（gate + identity 参照）和配额。
2. **`..` 一律拒绝**：路径含父目录组件时直接 403，不依赖目标是否存在，行为可预测、不泄露文件是否存在。
3. **图片尺寸由 Rust 只读文件头解析**（PNG IHDR / JPEG SOF），不依赖 worker，也不把整图读进内存。
4. **meta.json 原子写**：先写 `.tmp` 再 rename。
5. **未实现端点返回 501 而不是 404**：客户端能区分"路由写错"和"还没做"。
6. **`std::sync::Mutex` 守卫绝不跨 `await`**：单线程 runtime 下会整条线程死锁（见 docs/02-worker.md）。
7. **Python 侧启动即劫持 stdout**：模型代码里随手 print 也不会污染协议。

## 环境说明

本机（Linux）已把 rustc/cargo 1.100 装在 `DS Bot/.rustup` + `.cargo`
（未改系统 PATH）。项目内 `.venv`（1.2GB）已装 numpy / opencv-python-headless /
pillow / **torch 2.15.0+cpu** / transformers 5.24.1；Swin2SR 权重落在 `models/hf`（93MB）。

目标双平台：**Windows x86_64 与 Linux x86_64 都要能跑**。目前已做的保证：
路径全走 `np.fromfile/imdecode`（中文路径安全）、线程数按物理核、
权重缓存固定在项目内 `models/hf`、无 shell 依赖。Windows 上还需验证的只有
`.venv/Scripts/python.exe` 路径与 torch 安装源。

目标运行环境仍是 Windows（`d:\美白\`），构建验证在 Linux 上做，Windows 相关代码
（路径、icacls、长路径）要等到对应阶段再适配。
