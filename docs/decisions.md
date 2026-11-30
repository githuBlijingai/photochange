# 决策记录（ADR）

只追加不改写。每条写清：背景 / 决定 / 代价。计划里已定的不重复记，
这里只记**计划没写死、落地时必须拍**的那些。

---

## D-001 未实现端点返回 501 而不是 404

- 背景：阶段 1 只落地 3 个端点，其余 12 个在计划里有定义但还没实现。
- 决定：按计划的路由表先注册，统一返回 `501 not_implemented` + 中文说明。
- 代价：客户端会看到一个"空壳端点"，但能明确区分"路由写错（404）"和"还没做（501）"，
  对 agent 尤其重要——它不会误以为自己参数错了。

## D-002 `restore` 不进 `/op` 白名单

- 背景：计划 5.2 的算子表把 `restore` 列在"局部"组，但它的前置条件和配额都与
  其他算子不同（需要 gate 非 reject + identity 参照，1 次/会话）。
- 决定：`/op` 只收 21 个确定性算子；人脸修复走独立 `POST /restore`。
- 代价：多一个端点，但"确定性"与"生成式"的校验彻底分开，不会互相污染。

## D-003 路径含 `..` 一律 403

- 背景：只靠 `canonicalize` 兜底时，逃逸到不存在路径会返回 404，行为取决于
  目标是否存在。
- 决定：`PathGuard::absolute` 里直接拒绝 `ParentDir`。
- 代价：理论上不支持合法的 `..` 路径，但项目里所有路径都由我们生成，没有合法场景。

## D-004 图片尺寸由 Rust 读文件头

- 背景：建会话需要宽高，但阶段 1 还没有 worker。
- 决定：Rust 直接解析 PNG IHDR / JPEG SOF，失败时明确报"只支持 PNG / JPEG"。
- 代价：多一份格式解析代码；好处是会话创建不依赖 worker，worker 崩了也能建会话。

## D-005 worker 起不来不影响服务启动

- 背景：worker 依赖 Python 环境和 torch，任何一个出问题都可能拉不起来。
- 决定：服务照常监听，`/health` 如实报 `degraded` + 最后错误；涉及模型的端点报错。
- 代价：可能出现"服务在跑但什么都干不了"，所以 `/health` 必须能一眼看出原因。

## D-006 池与 worker 都是桩优先

- 背景：本机没有 torch，也不能为了验证协议去下几个 GB 权重。
- 决定：`loaders.build_loaders()` 返回空表，缺失时回退到 `stub_loader`；池的
  预算/淘汰/TTL 逻辑与真权重无关，先在桩上验证。
- 代价：真模型接入时要补加载器；但协议、重启、池策略这些**最容易出错的胶水**
  已经验证过了。

## D-007 重启上限 2 次，之后停在 degraded

- 背景：无限重启会掩盖问题（每次都短暂"看起来好了"）。
- 决定：超过 2 次停止重启，把最后错误写进 `/health`。
- 代价：需要人工介入；但比"看起来在跑、实际每张图都失败"好。

## D-008 QC 与 gate 不加载模型（不占池）

- 背景：计划要求每步都验，如果验证要排队加载模型，就会拖慢整条链。
- 决定：QC / gate / crop / diff 不经过模型池，走独立快通道，用 numpy + cv2。
- 代价：需要在 Python 里重写一部分图像统计逻辑（而不是复用 torch 算子），
  但换来"验证永远比改动快"。

## D-009 尺寸变化的产物不传参照图

- 背景：超分后产物 2048、原图 512，QC 仍拿原图当参照，报 `size_match fail`。
- 决定：`reference_is_comparable()` 为 false 时不传 `ref`，相关检查直接缺席。
- 代价：超分产物只能查接缝/截断/噪声；换来的是一条能看懂的 QC 结果。
- 反例记录：第一版把 `ref` 指向产物自己，QC 会静默给出 100% 分数——比误报更危险。

## D-010 未提交产物由 Drop 守卫回滚

- 背景：超分跑几分钟，客户端断开时 axum drop 掉 future，错误分支不执行，产物悬空。
- 决定：`PendingArtifact` 守卫，成功才 `commit()`，否则 Drop 里撤回并回退指针。
- 代价：Drop 里要拿会话锁（同步操作，安全）；换来的是"中断也不会留下坏状态"。

## D-011 同一会话的变更类请求串行化

- 背景：并发请求会让第二个看到"已登记未写完"的产物。
- 决定：会话级 `tokio::sync::Mutex`，变更类端点先取锁再干活。
- 代价：同一会话不能并行跑两个模型任务；本来 CPU 也只有一串。

## D-012 undo 时清空 masks

- 背景：mask 是最新一次操作的派生物，undo 后与图像不匹配，QC 会拿错 mask。
- 决定：`undo()` 清空 masks 目录，需要时重算。
- 代价：多花一次 mask 计算；正确性优先。

## D-013 undo 只删比指针新的 mask（取代 D-012 的清空做法）

- 背景：D-012 为了防"mask 与图不匹配"清空整个 masks 目录。但阶段 6 的 QC 靠
  mask 判断"该变哪里"，回退后目标产物的 mask 也没了，QC 会把整张图当 ROI，
  报出几万像素"越界"。
- 决定：mask 文件名带产物序号（`01_skin.png`、`02_brighten.png`）。undo 只删
  序号大于新指针的 mask，保留目标产物自己的那一张；被删产物的 `mask` 字段置空。
- 代价：文件名规则必须和 `add_artifact` 的序号一致；换来的是回退后 QC 仍然准确。
- 测试：`undo_keeps_target_mask_and_drops_newer_ones`、`undo_clears_stale_masks`。

## D-014 美白用 gamma 提亮，锚定两端

- 背景：计划写"亮度 S 曲线"。S 曲线会压暗部，对本来就偏暗的肤色越修越脏。
- 决定：`t' = t^gamma`，`gamma = 1 - 0.25·s_eff`（最低 0.75），0 与 100 不动；
  再叠回高频细节，细节保留 `1 - 0.15·s_eff`。默认强度 0.35。
- 代价：高光不会被推爆，但整体对比度略降；由后续 `contrast` / `clarity` 补。
- 参数确认：0.35 是阶段 6 开工前与用户逐项确认的推荐值。

## D-015 光源估计两路取交集

- 背景：只看肤色区暖度会把所有照片判成暖光（肤色本身是暖的）。`face_test.jpg`
  肤色 r/b≈1.18，属于正常。
- 决定：高光白片 `r/b` 为主判据（≥1.32 且肤色暖度 ≥0.18 判暖），四象限肤色暖度
  极差 ≥0.22 判混合光。暖光把有效强度压到 0.60~1.00，并返回中文警告。
- 代价：需要额外算高光掩膜与四象限统计（几毫秒）；换来的是暖光下不假面。

## D-016 掩膜外整像素拷贝，而不是整图转换后混合

- 背景：`BGR(uint8)→Lab(float)→BGR` 往返最大差 1（实测 0.91），整图转换再混合
  会让掩膜外也差 1，`roi_outside_identical` 必挂。
- 决定：只在 `mask>0` 的位置写结果，其余 `img.copy()`；羽化权重 <0.002 清零，
  保存的 mask 把所有 >0 的像素写成 255。
- 代价：多一份 `sel` 布尔掩膜的内存；换来的是"零改动"是硬事实而不是误差范围。
- 测试：`test_outside_mask_is_bitwise_identical`、集成用例里对真实文件断言 0。

## D-017 算子失败退还配额；自动 QC 只报告不阻断

- 背景：`/op` 先扣配额再调 worker，worker 校验失败（如 hsl 缺 shift）时没有产物，
  配额却已经花了。另外调色算子本来就可能让 `color_shift` 超阈值。
- 决定：失败分支 `refund_change` / `refund_upscale`；成功后自动跑一次 QC 写进
  响应和产物 `qc`，但不回滚、不拒绝。
- 代价：Agent 需要自己判断 QC fail 是否可接受；换来的是参数试错不烧额度。
- 测试：`quota_refund_on_failure`；HTTP 冒烟：失败 hsl 后 `changes_used` 不变。

## D-018 阶段 6 只开放 16 个算子

- 背景：21 个算子同时上线会把参数空间和测试面一次放大，且 `teeth_whiten` /
  `eye_brighten` 依赖还没做的部件 mask。
- 决定：`Op::implemented()` 明确区分——影调/色彩/美白/质感共 16 个可用；
  `blemish_remove`、`teeth_whiten`、`eye_brighten`、`crop`、`rotate` 返回 501，
  且在扣配额之前拦。
- 代价：Agent 看到 501 要等后续阶段；换来的是不会有"调用成功但什么都没改"。
- 测试：`stage6_ops_are_explicitly_split`（16/21）。

## D-019 FaceMesh 用 ONNX + cv2.dnn，不装 mediapipe

- 背景：PLAN 的模型表写的是 MediaPipe PyPI。但 mediapipe 依赖
  `opencv-contrib-python`，会和项目的 `opencv-python-headless` 抢同一个 `cv2`，
  Windows 上尤其容易出现"导入成功但行为异常"；它还会带 matplotlib / sounddevice。
- 决定：用 MediaPipe 的 Face Landmarker ONNX（478 点，含虹膜），
  `cv2.dnn.readNetFromONNX` 直接跑。模型 4.7MB，Apache-2.0。
- 代价：模型来自第三方导出（已核对与官方实现一致）；换来的是零新运行时依赖、
  两平台同一套代码。SHA-256 记在 docs/09。

## D-020 FaceMesh 提前到阶段 7，只提前关键点

- 背景：阶段 7 的牙齿/眼白需要内唇轮廓与虹膜，YuNet 5 点不够；PLAN 把 FaceMesh
  排在阶段 10。
- 决定：阶段 7 实现 `landmarks.py`（478 点 + pose/eye_open），阶段 10 只补
  MUSIQ 质量分和把 pose 接进 gate，不重写关键点。
- 代价：阶段 7 多一个 4.7MB 模型；换来的是牙齿/眼白有真实几何，而不是用 5 点瞎估。

## D-021 牙齿 mask：外扩 15% 再裁下唇 30%

- 背景：PLAN 6.2 写"内唇多边形向内缩 15% 作牙齿区"。实测窄笑时内唇多边形只有
  十几像素高，向内缩会把整排牙齿裁掉，只剩最亮的下唇高光被选中（等于"美白了下巴"）。
- 决定：内唇多边形**外扩 15%**，再裁掉区域底部 30%，区内按 HSV 低饱和高亮 +
  横向连通域过滤。
- 代价：不同光照/张口幅度下阈值需要阶段 16 回标；换来的是 `smile_cc0.jpg` 上
  12.2% 的牙齿覆盖、嘴唇零误伤。对比证据在 docs/09。

## D-022 部件 mask 失败：422、不落产物、不占配额

- 背景：牙齿/眼白是最容易被看出假的地方，宁可不动也不能乱涂。
- 决定：`no_teeth` / `no_sclera` / `landmark_failed` 一律 422；失败分支撤回产物、
  退还变更配额。`teeth_whiten` 只允许 `region=teeth`，`eye_brighten` 只允许
  `region=eye_white`，传错直接 400。
- 代价：Agent 需要换图或换参数，不能靠重试；换来的是不会出现"眼睛被涂白"的产物。

## D-023 产物先暂存，生成+校验通过才提交（指针在推理期间不动）

- 背景：原实现是 `add_artifact` 先登记产物并把指针移到它身上，再让 worker 去写
  文件。推理期间 `current` 指向的是一个还没写完（甚至不存在）的文件；`/qc`、
  `GET /session` 直接读指针，读到的是半成品。CPU 上超分要几分钟，这个窗口很大；
  阶段 9 给 QC 做独立快通道后，窗口会从"被队列堵住"变成"真的读到半成品"。
- 决定：产物分两段。`begin_artifact` 只登记到 `Session::staging`（不动指针、
  不进 `artifacts`）；worker 写 `staging.path`；生成并（可选）验证通过后
  `commit_artifact` 追加进产物列表、移动指针、写 meta。失败或客户端断连走
  `discard_staging`：删文件和掩膜，指针原地不动。
- 细节：`/session` 响应新增 `staging` 字段，客户端据此区分"正在生成"和"已完成"；
  同一会话已有 staging 时再开会返回 409 conflict（正常路径由 `op_lock` 串行挡住）。
- 代价：成功后多一次 `commit_artifact()` 调用，忘了它就等于产物白做——所以
  `PendingArtifact` 的 Drop 守卫改成回滚 staging，且单测覆盖"提交/回滚/指针不动"。

## D-024 卸载模型只清 handle，条目与统计保留

- 背景：`release` / TTL 到期 / 预算淘汰都是 `pop()` 整个条目，历史 `uses`
  跟着消失。一个用过 100 次的模型闲置被降级后，下次加载从 1 重新计数，`score()`
  近 7 天频率项永远上不去——阶段 9 的"按分数预热前 3"和 LRU 淘汰会选错对象。
- 决定：统一走 `_unload()`：`handle = None`、`state = COLD`、`loaded_at = 0`，
  条目与 `uses` / `uses_7d` / `size_mb` 原地保留。`ensure()` 重新加载时原地复用
  条目；加载失败也保留计数；`_load_usage()` 恢复 `uses` 总次数。
- 代价：`_entries` 里会长久保留冷条目（10 个模型量级，可忽略）；换来的是评分与
  预热决策依据真实历史，而不是"谁最近被重载过谁就热"。

## D-025 部件定位用 BiSeNet ONNX，不用 SegFormer

- 背景：PLAN 第 4 节点名 `jonathandinu/face-parsing`（SegFormer，19 类，估 60MB）。
  实测权重 **338MB**，512 输入在 4 核 CPU 上 **9–13s**，而且依赖 torchvision 的
  预处理（本机没装，只能走 PIL 后备）。
- 决定：改用同一套 19 类的 BiSeNet ONNX（`bluefoxcreation/Face_parsing_onnx`，
  权重来自 zllrunning/face-parsing），**53MB、0.3–1.0s、`cv2.dnn` 直接跑**，
  和 FaceMesh / YuNet 一样零新运行时依赖，权重也放得进 git。
- 代价：类别索引是 BiSeNet 的固定顺序（不是 SegFormer 的 id2label），合并部件时
  必须按下标映射、不能按名字索引；换来的是 10 倍速度和 1/6 体积。
  对比证据在 docs/11。

## D-026 oneclick 在 Rust 编排，每步"先暂存、QC 通过才提交"

- 背景：PLAN 6.2 把 `oneclick.py` 放在 worker，但状态（产物、指针、配额）全在
  Rust；worker 侧编排会让"哪一步失败、回滚到哪"变成跨进程猜。
- 决定：`POST /oneclick` 在 Rust 编排：分析/门禁 → 超分（按需）→ 磨皮 → 美白，
  每一步复用 `begin_artifact` / `commit_artifact`，并且**先跑该步 QC，通过才提交**；
  任一步 QC 不过就丢弃该步暂存、停在上一张合格图，返回 `stopped.step` 与
  `suggest`。整条链路只占 **1 次变更配额**，内部超分只占"超分 1 次/图"。
- 细节：超分产物尺寸变了，QC 不传参照（同 `/qc` 的规则），否则 `size_match`
  会把成功的超分判成失败——第一版就踩了这个坑。
- 代价：oneclick 一步到底，中间步骤不在产物列表里（整体可 undo，不能逐步回退）；
  换来的是失败时状态干净、配额只算一次。

## D-027 QC 快通道 = 第二个 worker 进程

- 背景：worker 是单进程串行 JSONL，一次 4 分钟的超分会把排在后面的 `/qc` 堵死
  （阶段 8 冒烟里实测 `/qc` 30 秒超时）。PLAN 7.3 要求 QC 不排模型队列。
- 决定：server 额外起一个 worker 进程（`WHITEN_WARMUP=off`），`/qc`、`/diff`、
  指纹走它；模型类请求仍走模型 worker。`WHITEN_FAST_WORKER=off` 或快通道启动
  失败时自动退回模型 worker（功能不缺损）。
- 代价：多一个 Python 进程（约 100MB 常驻）；换来的是 QC 永远不排队（实测 0.04s），
  这是"每一步都验"的前提。

## D-028 预热名单按评分选，不写死

- 背景：`WorkerConfig.warmup` 原来写死 `["sr_swin2sr","retouch","retinaface"]`，
  而 PLAN 7.2 要求"分数前 3"，评分里含近 7 天使用频率——写死名单等于忽略用量。
- 决定：`WHITEN_WARMUP` 未设置或 `auto` 时，用 `pool.warmup_plan(3)` 按当前评分挑；
  基础分为 0 的懒加载模型不参与；排序键 `(-score, -uses_7d, name)` 保证可复现。
  显式名单与 `off` 仍然可用（测试与调试都靠它）。
- 代价：启动时加载哪 3 个模型会随用量变化，日志里会打出选中的名单；
  换来的是预热跟着实际使用走，而不是跟着代码里的常量走。

## D-029 MUSIQ 保持可选，手工分兜底（本机不可用）

- 背景：PLAN 指定 `pyiqa` 的 MUSIQ（~90MB）。实际试装：`pyiqa` 依赖
  `opencv-python`（非 headless），会和项目的 `opencv-python-headless` 抢 `cv2`；
  用 `--no-deps` 装 `pyiqa` + `torchvision==0.29.2` 后，`import torchvision` 报
  `operator torchvision::nms does not exist`（与 torch 2.15.0+cpu 二进制不兼容）。
- 决定：MUSIQ 作为**可选增强**——`qa.load()` 动态 import pyiqa，装不上就
  `degraded=true` + 具体原因，返回手工分（0–100，四分量加权）。
  `score_source` 明确区分 `musiq` / `manual`，两把尺子的阈值不许混用。
- 代价：默认环境没有模型级质量分；换来的是环境不被 opencv 冲突污染，
  且"质量分"这一栏永远有值、永远说明来源。

## D-030 姿态在 /analyze 里算，gate 只消费

- 背景：gate 早就有 pose / eye_open 阈值，但调用方从来没给过值，一直是 skipped。
- 决定：`/analyze` 拿到人脸框后跑 FaceMesh，把 `yaw/roll/eye_open` 传给
  `gate.evaluate(pose=…)`；FaceMesh 不可用时这两项标 `skipped` 并写原因，不阻断。
  越界结论是 **warn**（偏侧脸仍可磨皮/美白，只是部件定位会偏）。
- 代价：每次 analyze 多 6.7ms 与一次 FaceMesh 加载；换来的是门禁第一次真正
  "有数可依"，而不是永远 skipped。

## D-031 MUSIQ 改为 vendor 实现（取代 D-029 的"不可用"结论）

- 背景：D-029 的结论是"pyiqa 装不上，所以 MUSIQ 只能可选"。复核后发现卡住的只是
  **打包依赖**：MUSIQ 网络本身只依赖 torch。`pyiqa` 的 arch 代码里
  `arch_util` 顺手 import 了 torchvision 与 huggingface_hub，才把整个包带崩。
- 决定：把 IQA-PyTorch 的 MUSIQ 实现 vendor 进
  `worker/whiten_worker/models/vendor/musiq/`（arch/padding/multiscale/util 四个文件，
  Apache-2.0，保留来源说明），权重单独放 `models/musiq/`（104MB，不入库，`qa.load()`
  里写着下载地址）。`qa.load()` 不再 import pyiqa。
- 代价：多 600 多行第三方代码要跟上游对（版本钉在 pyiqa 0.1.17）；换来的是
  MUSIQ 真的可用（68.76 vs 模糊 18.57，1.4s/张），且环境不需要 torchvision /
  opencv-python。权重缺失时仍按 D-029 的规则降级为手工分。

## D-032 身份一致性用 13MB 的 ArcFace mbf，硬阈值 0.72

- 背景：PLAN 第 4 节点名 ArcFace `w600k_mbf.onnx`（13MB）+ onnxruntime。实测本仓库最难的
  同人跨姿势样例（`retouch_example_1` vs `retouch_example_2`）只有 0.7248，而 167MB 的
  `w600k_r50` 也只到 0.7670——低于 PLAN 验收写的 ">0.8"，但差距来自姿态，不是权重体积。
- 决定：仍用 13MB 的 mbf（能入库、符合预算），`PASS_THRESHOLD=0.72`（与 PLAN 7.6 的
  restore 回退阈值一致）；">0.8" 只作为"同人同机位"的验收目标，写在测试与 docs/14 里。
  0.72 是唯一的业务阈值，阶段 16 回标时只改这一处。
- 代价：跨 30° 以上姿态的同人对会贴着阈值（0.7248），余量很小；换来的是模型能随仓库走、
  常驻只占 13MB。若以后商用，许可需要单独处理（InsightFace model zoo 仅限非商用研究）。
- 另：`face_hash` = 512 维符号位打包成 128 hex，只返回不落盘；同人一致率 0.77–0.90，
  不同人 0.52–0.54，等接记忆层时再标阈值。

## D-033 身份比对里任何一侧不可对齐都返回 degraded，不退回粗估姿态

- 背景：ArcFace 依赖 5 点对齐；侧脸、遮挡、太小的人脸都不可靠。FaceMesh 在极端侧脸上
  会直接失败，而 YuNet 的 5 点粗估 yaw 会明显低估（实测横向压到 0.65 时 FaceMesh 失败、
  YuNet 只报 14.7°）——退回粗估就会把侧脸判成"可对齐"，等于假通过。
- 决定：`aligned:false` 有五种原因：`no_face` / `too_small` / `pose`（|yaw|>45°）/
  `pose_unavailable`（FaceMesh 失败）/ `landmark_bad`。任一侧不可对齐时
  `cosine:null`、`pass:false`、`verdict:"degraded"`，调用方必须当"没有结论"，
  不能当通过也不能当 0 分。`/identity` 仍返回 HTTP 200，把判断留给调用方。
- 代价：没有 FaceMesh 权重的环境里 identity 永远 degraded；换来的是侧脸/遮挡不会假通过
  （PLAN 第 11 节风险表的要求）。

## D-034 GPEN 只取 271MB 生成器，vendor 纯 PyTorch，用完即释放

- 背景：PLAN 第 4 节把 GPEN 记为 ~1.07GB（ModelScope 整个仓库）。实际仓库里
  `pytorch_model.pt`（512 生成器）271MB，其余是判别器、RetinaFace、ArcFace、
  face_quality、2x RealESRNet——这几项本项目都已有替代（YuNet / ArcFace /
  MUSIQ+手工分 / Swin2SR）。
- 决定：只下 `models/gpen/pytorch_model.pt`（271MB，不入库），网络结构 vendor
  到 `models/vendor/gpen/`，只保留纯 PyTorch 分支（不编译 CUDA 扩展、不引
  basicsr/facexlib）。worker 每次 `ensure("gpen")` 后跑完立刻 `release`，不进常驻池。
- 代价：少了原 pipeline 的 2x SR 与 eqface 质量/身份过滤；这两件事分别由显式
  `/upscale` 和 Rust 的 ArcFace 复检承担。换来的是模型体积从 1.07GB 降到 271MB、
  跑完内存不留在池里。CPU 实测单张 6–12s、峰值 RSS 1496MB。

## D-035 restore 的闸门顺序、复检与"回退不退配额"

- 背景：restore 是唯一生成式算子。PLAN 8.4 要求 agent 有决策权、Rust 只保留
  不可越过的硬约束；7.6 要求 identity 不过自动回退指针、1 次/会话、必须带 reason。
- 决定：Rust 按固定顺序拦：`RESTORE_POLICY=off`（403）→ reason 非空（400）→
  faces/gate 非 reject（422）→ 前置 `identity(original, current)` 可对齐且 pass
  （422 `identity_unavailable` / `identity_drift`）→ 扣配额 → 生成 → 复检
  `identity(original, restored)` + 自动 QC。identity 不过或 QC 的
  `roi_outside_identical`/`size_match` fail，就丢暂存产物、指针不动，HTTP 200 返回
  `applied:false` 与全部数字。
- 回退**不退配额**：生成已经花掉，且 1 次/会话是硬约束；只有 worker 报错（没生成
  出图）才 `refund_restore`。identity 阈值不写死在 Rust，直接用 worker 返回的
  `pass`/`threshold`（`WHITEN_IDENTITY_THRESHOLD`，默认 0.72），阶段 16 只改一处。
- 代价：跨 0.72 的生成结果会被直接回退，agent 没法"再试一次"；换来的是"改脸"这件事
  有不可绕过的上限，且失败时状态干净（指针、产物、mask 都回到上一张合格图）。
- 默认 `strength=0.8`：实测 face_test identity 0.9619；1.0 时 0.9494，都过闸门，
  但 0.8 保留更多原肤质。

## D-036 导出的硬规则：identity 不可绕过，QC 可用 force 跳过

- 背景：PLAN 8.4 要求"导出哪一版 agent 定，但 identity 必须过；qc 有 fail 时要求
  `--force`"。需要一个明确的端点行为，而不是让 agent 自己记得检查。
- 决定：`POST /export` 在 Rust 侧重新算 `identity(original, current)`（有人脸时），
  `aligned=false` 或 `pass=false` 一律 422 `identity_failed`，`force` **不能**绕过；
  QC 用产物提交时的结论，`pass=false` 且未带 `force` 返回 409 `qc_failed` 并列出
  fail 项。导出到 `renders/{id8}_{pointer:02}_{kind}.png`，同名覆盖，不占配额。
- 代价：每次导出多一次 ArcFace 比对（~0.1s）；换来的是"改脸后的图"不可能被
  悄悄导出，且 agent 的 `--force` 语义只有一层（只作用于 QC）。

## D-037 rt 用项目内 `.rt-context.json` 记住当前会话

- 背景：PLAN 8.3 的 CLI 是 `rt session <img>` 之后 `rt analyze` / `rt qc` 这样用，
  需要"当前会话"的概念；Pi 每次 bash 调用都是新进程。
- 决定：`rt session` 把 `{server, image_id}` 原子写进项目根（`WHITEN_ROOT` 或 cwd）的
  `.rt-context.json`，后续命令默认读它；全局 `--image` 覆盖。退出码固定：
  成功 0、后端错误 1、连不上/协议错误 2；错误一律中文 + hint 到 stderr。
- 代价：多一个本地状态文件（已 gitignore）；换来的是 agent 不用在每步自己拼
  image_id，也不会把会话状态塞进对话上下文。

## D-038 `/ground` 与队列优先级带推迟到目标机

- 背景：阶段 13 的验收写"全部端点跑通"，但 `/ground` 需要 GroundingDINO-tiny
  （690MB）+ SlimSAM（300MB），本机只有 3GB 内存、约 1GB 可用，SAM 的 1024
  输入编码器会 OOM；队列优先级带（PLAN 7.4）也需要真实耗时分布才好定阈值。
- 决定：`/ground` 保持 501（能力保留在 registry/PLAN，不砍），等目标 Windows 机
  （16GB）接；队列优先级带与去重键留给阶段 16 标定后做。当前"单模型 worker +
  QC 独立快通道"已满足交互路径：长任务不挡 QC，检查类不排队。
- 代价：v5 的开放词汇定位本机不可用；换来的是不在 3GB 机器上写一套跑不通、
  无法给出真实数字的模型接入代码。

## D-039 prefetch 只认 9 项权重，开放词汇模型默认不拉

- 背景：PLAN 的 prefetch 要"下载并校验全部模型"，但仓库已带 6 个权重；真正缺的只有
  GPEN / MUSIQ / joint 三个超 100MB 的文件。GroundingDINO + SlimSAM 约 1GB，而本机
  3GB 内存跑不动（D-038），拉了也验不了。
- 决定：`whiten_worker.prefetch` 维护 9 项表（仓库内 5 项只校验、Swin2SR 查 HF 缓存、
  3 项外部下载带 SHA-256）。GroundingDINO/SlimSAM 放进 `--include-ground` 开关，默认不拉。
  外部文件写 `.part` + Range 续传，大小与 SHA 对上才原子改名。
- 代价：默认一次 `prefetch` 约 600MB 而不是 1.6GB；换来的是在 3GB 开发机上也能完整跑通，
  且开放词汇能力没被砍，只是延迟到目标机再下。

## D-040 向导只在校验通过后写 .env，服务日志落文件

- 背景：阶段 14 的三条硬要求是"错误 Key 被拒绝且可重试、Key 不进日志/命令行、
  删 .env 能重跑"。另外冒烟发现：`launch` 拉起的子进程若继承 setup 的 stdout，
  调用方用管道接 setup 输出时会被服务进程一直占住，命令不退出。
- 决定：`config` 先做真实 `chat/completions` 校验，失败给
  `[r] 重试 / [k] 改 Key / [b] 改 Base URL+模型 / [q] 退出`，只有通过才原子写 `.env`
  （0600；Windows icacls）；Key 只在隐藏输入里读，摘要只显示后四位。
  `launch` 拉起的 `whiten-server` 把 stdout/stderr 追加到 `sessions/server.log`，
  stdin 置空，不再继承终端管道。
- 代价：多一次网络校验（约 1s）才能写完配置；换来的是坏 Key 不会落盘，
  自动化调用 `launch` 也不会卡在管道上。管道 EOF 现在明确报错退出，不再按默认值死循环。

## D-041 外部权重首次启动自动下载，失败才提示手动

- 背景：D-039 之后三个外部权重（GPEN 271MB / MUSIQ 104MB / joint 218MB）仍要用户
  先读 README、手动 `curl` 并核对 SHA-256，第一次打开就想修图的路径被文档卡住。
  用户要求改成"第一次打开自动下载，失败才提醒"。
- 决定：`whiten-setup launch` 在起服务前**前台**跑
  `whiten_worker.prefetch --only gpen,musiq,joint`，进度打在终端；直接起
  `whiten-server` 时探测三个文件，缺了就 `tokio::spawn` 同一个 prefetch，**后台**下载。
  状态进 `/health.weights`（ready / downloading / failed / disabled）；
  `/restore` 在 gate 之后、身份预检与扣配额之前检查，下载中 503 带进度，
  失败或 `WHITEN_AUTO_PREFETCH=off` 才给 README 手动步骤。
  Rust 只判文件存在性，大小/SHA-256 仍只由 `prefetch.py` 维护一份。
- 代价：首次启动多约 600MB 流量；换来的是一条命令即用，失败路径也有明确兜底。

## D-042 Pi 运行时放项目内，launch 固定查找顺序

- 背景：阶段 15 要用 Pi，但本机系统的 Node 18 不满足 Pi（npm 包
  `@earendil-works/pi-coding-agent`，要求 Node >= 22.19），且家目录只读，
  Pi 默认的 `~/.pi/agent` 无法创建。把 Node/Pi 装到系统 PATH 也不现实。
- 决定：Node 26.13.1 + Pi 1.7.0 装在项目内 `.pi-runtime/`（`node/`、`pi/`、`agent/`，
  已 gitignore）；`whiten-setup launch` 按 `PI_BIN` > `.pi-runtime/pi/bin/pi` > PATH 查找，
  用项目内这份时自动把 `.pi-runtime/node/bin` 前置到 PATH，并在未设置时把
  `PI_CODING_AGENT_DIR` 指向 `.pi-runtime/agent`。`check` 的 Node 检查同样优先用项目内 Node，
  阈值从 >=20 改为 >=22.19（与 Pi 实际要求一致）。
- 代价：多一份约 400MB 的运行时（不入库、换机器按文档重装）；换来的是 `launch` 一条命令
  可重复，不受系统 Node 与家目录权限影响。

## D-043 Pi 运行时由项目自安装，官方源 + curl 回退

- 背景：D-042 把 Node/Pi 放进 `.pi-runtime`，但换机器仍要人手动下载 Node、跑 npm；
  用户要求"内置在项目里、它自己安装好、不和系统 Node 冲突"。
- 决定：新增 `whiten-setup pi`，用 Rust 下载 Node 26.13.1 官方包（`SHASUMS256.txt`
  校验 SHA-256）→ 解压到 `.pi-runtime/node` → 用自带 npm 装 Pi 到 `.pi-runtime/pi`；
  `launch` 缺 Pi 时自动执行同一段。只写项目内目录，不改系统 PATH/PATH 全局包。
  官方源在部分网络下 `ureq` TLS 握手失败，自动回退系统 `curl`；`NODE_MIRROR` /
  `PI_NPM_REGISTRY` 可换镜像。`check` 的 Node 项改为警告，不再拦 `all`。
- 代价：首次约 60MB 下载 + 400MB 落盘、npm 约 30s；换来的是换机器一条命令、
  与系统 Node 完全隔离，且下载有官方校验。

## D-044 Key 在首次启动的交互终端里填，不在启动前

- 背景：用户要求模型 Key 由用户在项目启动时自己填，而不是先跑 `config` 再启动；
  交互流程要支持失败后的快捷键（重试 / 改 Key / 改 Base URL）。
- 决定：`whiten-setup launch` 负责首次启动：缺 `.venv` 先 `deps`；`.env` 与环境变量都没有
  可用 Key 时，直接在当前终端跑 `config`（隐藏输入 + 真实校验 + `[r]/[k]/[b]/[q]`），
  通过后才写入 `.env` 并继续拉起服务与 Pi。`all` 不再写 `.env`，只预装依赖/权重。
  Key 依然只进 `.env`（0600），不进命令行、日志和 `.pi/`。
- 代价：首次启动会停在交互输入上，不能全自动无人值守；换来的是符合"启动时自己填"的
  使用流程，且校验不通过不会落盘。

## D-045 Windows 用轻量安装器，不把安装包塞进 setup.exe

- 背景：便携 zip 让用户手动解压、自己找 `whiten-setup.exe`，还被误当成"三个 exe 就能跑"；
  用户要求做成 setup.exe 安装后才有 whiten-server 的形态。
- 决定：`whiten-installer.exe` 只负责安装（约 2.8MB），完整包从 GitHub Release 下载；
  装到 `%LOCALAPPDATA%\whiten`（免管理员，可 `--dir`），开始菜单入口是
  `whiten-setup.exe` 的副本（无参默认 `launch`），靠 `install.json` 定位安装目录；
  HKCU 注册卸载项，`uninstall.exe --uninstall` 删除文件并登记自删。
  首次启动缺 Python 3.12 时下载项目内 embeddable Python，不碰系统运行时。
- 代价：安装时需要约 330MB 下载；换来的是标准 Windows 安装体验，安装器本身很小，
  Python/Pi/大权重仍按需下载。

## D-046 产物用 id/parent_id 标识，undo 沿父链，QC 按产物身份挂

- 背景：审查发现 undo 只做 `pointer -= 1`。A→B→undo→C 之后再 undo 会回到 B；
  B 推理期间检查 A，QC 报告会挂到 B；QC 返回时切了版本也会串图。
- 决定：`Artifact` 增加 `id`（UUID）和 `parent_id`（None = 原图）。undo 沿
  `parent_id` 找父版本，参照图也按父版本取；`pointer` 保留为当前产物下标以兼容
  既有 JSON/rt，`undo_depth` 改为父链深度。QC 统一走
  `attach_qc(Option<Uuid>, qc)`：`/qc` 在请求前快照产物 id，返回后按 id 落；
  算子内自动 QC 用 staging 的 id，不再按"当前"。
- 代价：放弃的分支仍留在 `artifacts` 里（不可达、不删文件），meta 字段多两个；
  换来的是 undo 语义确定、QC 不会串图。

## D-047 worker 超时直接杀进程重启；产物先写 UUID 临时文件再原子改名

- 背景：超时只删 pending，Python 仍在跑；主循环是单线程 `for line in sys.stdin`，
  旧任务不结束，后续请求会排队一起超时。暂存文件名由 seq+kind 决定，失败重试
  复用同名文件，迟到写可能覆盖新一轮产物。
- 决定：超时后 `kill` 子进程并走正常重启（`deliberate_restart` 不消耗
  `MAX_RESTARTS` 的崩溃预算）。每个产物先写 `artifacts/.part-<uuid>.png`，提交时
  rename 成 `{seq:02}_{kind}.png`；mask 文件名也带 UUID。`discard_staging` 与
  `PendingArtifact` 只清自己那份临时文件。
- 代价：超时会让 worker 短暂不可用（约 1–3s 重启），迟到响应只能丢弃；换来的是
  旧任务不能继续占着 worker，也不能覆盖新产物。
