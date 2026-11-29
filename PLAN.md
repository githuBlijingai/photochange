# 人像精修 Agent 实施计划

> 版本：v5.2（Rust 后端 + 模型常驻池 + 确定性 QC 闭环 + 产品记忆层）
> 技术边界：项目只使用 Rust 与 Python。没有 shell / bat / ps1 脚本，没有 TS 前端，没有 MCP。
> 运行环境：Windows / i5-1135G7（4C8T）/ 16GB / Intel Iris Xe / 无 CUDA；Python 3.12；Node 26（Pi 需要）
> 已确认决策：Rust 做后端与所有编排；Python 只承载模型推理函数；Pi TUI 作为 agent 入口；常驻推理进程；允许云端 VLM 看图自检；输出长边上限 2048/3072；美白自实现（不装 TensorFlow）；模型集补质量评估 + FaceMesh + 可选人脸修复；常驻池用 LRU + TTL + 权重预算。
> v5 新增决策：**小模型只负责"改"，另加一层确定性 QC 负责"验"**；补 ArcFace 身份一致性闸门；VLM 自检改为看 100% 局部裁片而不是整图缩放；算子白名单补齐（含牙齿美白、眼白亮眼）；加会话 undo；GroundingDINO-tiny + SlimSAM 保留（按需懒加载，不预热）。
> v5.1 新增决策：**人脸修复（GPEN）开关由 agent 在规划时决定**，不再写死"默认关 + 固定条件"；Rust 只保留不可越过的安全校验（见 7.6 与 8.4）。
> v5.2 新增决策：**加产品记忆层**——工作记忆 / 任务记忆 / 长期经验三层，经验以"条件→动作→结果"的结构化统计存储，n<3 只展示不推荐，版本一变自动降权（见第 12 节）。

---

## 1. 职责划分

```
Pi TUI（agent，云端多模态 LLM）
   │  bash 调用 rt.exe 子命令
   ▼
Rust 后端
    ├─ whiten-server：HTTP API、会话状态、路径白名单、算子白名单、次数配额、QC 结论汇总
    ├─ rt：CLI 客户端，薄封装 HTTP（Pi 的工具入口）
    └─ whiten-setup：首次部署向导（终端交互、依赖安装、权重下载、健康检查、拉起服务）
    │  stdin/stdout JSONL
    ▼
Python 模型层（常驻子进程，whiten_worker）
    ├─ 改：torch 模型 Swin2SR / RetouchNet / RetinaFace / face-parsing / GroundingDINO / SAM / GPEN
    └─ 验：确定性 QC（numpy + cv2 + onnxruntime），无模型幻觉、可给阈值和修正建议
```

边界原则：

- **Rust 拥有全部状态与安全策略**：会话、产物、配额、白名单都在 Rust 侧；Python 进程无会话状态，只接收文件路径、执行、写回文件、返回指标。
- **Python 不做编排、不调 LLM、不读配置**：由 Rust 传参。这样换模型、重试、限流都不需要动 Python。
- **"改"和"验"分离**：所有生成式/小模型改动之后，必须有一条不依赖模型的数字检查（见第 6.3 节）。VLM 只负责"像不像人、好不好看"这类主观判断，不负责"磨糊了没有、接缝有没有"这类可量化判断。
- **不引入 PyO3**：torch + numpy 的 DLL 加载、GIL、Windows 下 Python ABI 与 Rust 构建链耦合，崩溃会把整个后端带走。用子进程隔离，崩溃可重启、协议可观测、调试简单。
- **不引入任何脚本语言胶水**：启动、装依赖、下权重、配置向导全部由 Rust 二进制完成。

---

## 2. 进程与通信协议

Python worker 由 Rust 以子进程方式拉起，长期驻留：

```
.venv/Scripts/python.exe -u -m whiten_worker --models-dir models --device auto
```

- 传输：stdin/stdout，行分隔 JSON（JSONL），UTF-8，无二进制内联；图片一律通过文件路径交换。
- stdout 只允许输出协议 JSON；日志全部走 stderr（Rust 转 tracing，避免污染协议）。
- Rust 侧单请求串行：一个 `mpsc` 写队列 + `id → oneshot` 待响应表，天然避免并发抢显存/内存。
- 超时按方法配置：`init/upscale/oneclick` 3600s，其余 600s。
- 崩溃处理：子进程退出时，待响应请求统一返回 `worker_closed`；Rust 最多自动重启 2 次，并把 `/health` 置为 `degraded`。

请求 / 响应 / 进度：

```json
{"id":"7f3c...","method":"retouch","params":{"input":"sessions/x/artifacts/01_sr.png","output":"sessions/x/artifacts/02_retouch.png","degree":1.0}}
{"id":"7f3c...","ok":true,"result":{"output":"...","width":2048,"height":1365,"faces":1,"mask_coverage":0.18,"timings":{"sec":41.2}}}
{"id":"7f3c...","ok":false,"error":{"code":"no_face","message":"未检测到人脸","hint":"换一张包含正脸的照片"}}
{"event":"progress","id":"7f3c...","stage":"sr","pct":0.42,"detail":"tile 21/48"}
```

方法清单：`init` / `pool_status` / `ensure` / `release` / `analyze` / `quality` / `landmarks` / `upscale` / `retouch` / `restore` / `whiten` / `parse` / `ground` / `op` / `oneclick` / `preview` / **`qc`** / **`diff`** / **`identity`** / **`crop`** / `shutdown`。

v5 新增的四类返回都必须可直接驱动 agent 决策，不允许只给裸数字：

```json
// qc：每项检查独立给 status / value / threshold / hint，末尾给一次修正建议
{"id":"...","ok":true,"result":{
  "pass":false,
  "checks":[
    {"name":"roi_outside_identical","status":"pass","value":0.0},
    {"name":"oversmooth","status":"fail","value":0.41,"threshold":0.55,
     "hint":"skin 区高频能量只剩原图 41%，磨皮过重"},
    {"name":"plaster_face","status":"warn","value":5.8,"threshold":4.0,
     "hint":"脸颊与颈部色差超出原图，美白强度建议降到 0.5"}
  ],
  "suggest":{"op":"retouch","degree":0.5,"then":"whiten","strength":0.5}
}}

// identity：需要人脸对齐，不可用时明确降级而不是静默返回 1.0
{"id":"...","ok":true,"result":{"cosine":0.86,"aligned":true,"threshold":0.72,"pass":true}}

// diff：ROI 外零改动是本项目的硬验收项
{"id":"...","ok":true,"result":{"psnr":38.2,"ssim":0.981,"changed_ratio":0.183,
  "outside_mask_changed_px":0,"size_match":true}}

// crop：100% 像素裁片，供 VLM 判断纹理
{"id":"...","ok":true,"result":{"output":"sessions/x/crops/face0_512.png","width":512,"height":512,"scale":1.0}}
```

---

## 3. 目录结构

```
d:\美白\
  PLAN.md
  Cargo.toml                   Rust workspace
  .gitignore                   .env / .venv / models / sessions / renders / target
  .env.example
  pip.ini                      Python 镜像源（项目内固化）
  backend\
    Cargo.toml
    src\
      lib.rs                   模块导出
      config.rs                环境配置与路径解析
      error.rs                 AppError → 统一 JSON 错误
      guard.rs                 路径白名单、算子白名单、强度钳制
      session.rs               会话与产物注册表、undo 指针栈
      qc.rs                    QC 报告汇总与门禁判定（不重算，只判定）
      memory\
        mod.rs                 记忆门面：写入、查询、统计、回滚
        store.rs               三个文件的原子读写与索引
        hints.rs               条件匹配与置信度，最多 3 条
      worker\
        mod.rs                 子进程生命周期、JSONL 收发、超时、重启
        protocol.rs            请求/响应/进度结构
      api.rs                   axum 路由与处理器
      bin\
        server.rs              whiten-server
        rt.rs                  rt CLI
        setup.rs               whiten-setup 向导
  worker\
    requirements.txt
    whiten_worker\
      __main__.py              JSONL 主循环
      config.py
      registry.py              模型懒加载与设备选择
      imageio.py               Windows 非 ASCII 路径安全读写
      metrics.py               清晰度/噪声/肤色覆盖率/直方图
      qc.py                    确定性检查集：ROI 一致性、过磨、接缝、假面、裁切、噪声
      gate.py                  出图前门禁：人脸比例、姿态、开合、清晰度
      crop.py                  100% 局部裁片（VLM 输入）
      prefetch.py              权重预下载与校验
      models\
        pool.py                  常驻池 / 待命池、加载卸载、使用统计
        sr_swin2sr.py
        retouch.py
        whiten.py
        teeth.py                 牙齿美白 / 眼白亮眼（FaceMesh 几何抠图，不加模型）
        parse.py
        ground.py
        qa.py                    质量评估（MUSIQ）
        landmarks.py             五官关键点（FaceMesh）
        identity.py              身份一致性（ArcFace ONNX）
        restore.py               人脸修复（GPEN，由 agent 决定）
        ops.py
        oneclick.py
        usage.json               使用统计（运行时生成）
  .pi\
    AGENTS.md                  策略、步数预算、禁止项
    settings.json              非密钥配置（模型选择）
    skills\portrait-retouch\
      SKILL.md                 触发词、命令表、质量阈值
  memory\
    fingerprints.json         图/人指纹索引（只有指纹与统计，没有图）
    tasks.jsonl               任务级记录，逐行追加
    experience.json           长期经验：条件→动作→结果，原子写
  models\  samples\  sessions\  renders\
```

---

## 4. 模型清单

| 用途 | 模型 | 来源 | 约体积 |
|---|---|---|---|
| 超分 | `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr` | HF | ~180MB |
| 磨皮/去瑕疵 | `iic/cv_unet_skin_retouching_torch`（`model.pth` + `joint_20210926.pth`） | ModelScope | ~200MB |
| 人脸检测 | `damo/cv_resnet50_face-detection_retinaface` | ModelScope | ~100MB |
| 人脸部件 | `jonathandinu/face-parsing`（SegFormer 19 类） | HF | ~60MB |
| 开放词汇定位 | `IDEA-Research/grounding-dino-tiny` | HF | ~690MB |
| 开放词汇分割 | `Zigeng/SlimSAM-uniform-77`（transformers SamModel） | HF | ~300MB |
| 质量评估 | MUSIQ（`pyiqa`，koniq10k 权重） | PyPI | ~90MB |
| 五官关键点 | MediaPipe FaceMesh（468 点 + 虹膜） | PyPI | ~10MB |
| **身份一致性** | **ArcFace `w600k_mbf.onnx` + `onnxruntime`（CPU）** | **ONNX 权重** | **~13MB（+运行时 ~15MB）** |
| 人脸修复（agent 决定，非默认链路） | `iic/cv_gpen_image-portrait-enhancement` | ModelScope | ~1.07GB |

- 全部落在项目内 `models/`（`HF_HOME`、`MODELSCOPE_CACHE` 指过去），不污染全局缓存。
- 官方 TF 图 `model_graph.pb` 不下载、不加载。
- 开放词汇分割选 SlimSAM 而不是 MobileSAM：transformers 原生支持，不需要额外仓库代码，仍是纯 Python 依赖。
- 人脸修复选 ModelScope 的 GPEN 实现，不引 `basicsr` / `facexlib`，避免 `torchvision.transforms.functional_tensor` 被移除后的兼容坑。
- **不装 `insightface` 包**：它带 C 扩展、在 Windows + numpy 2 上编译坑多。只下 ArcFace 的 ONNX 权重，用 `onnxruntime` 直接跑，5 点相似变换用 `cv2.getAffineTransform` 自己实现（约 80 行，在 `identity.py`）。
- 不含 GPEN 的基础权重约 1.6GB；开启 GPEN 后约 2.7GB。
- GroundingDINO + SlimSAM 保留，但**不预热、不参与默认评分基础分**，只在 `ground` 首次调用时加载（v5 决策：保留能力，不占常驻预算）。

---

## 5. Rust 后端设计

### 5.1 依赖

`axum 0.8`、`tokio`（full）、`tower-http`（trace / 体积限制）、`serde` / `serde_json`、`thiserror`、`anyhow`、`uuid`、`chrono`、`tracing` / `tracing-subscriber`、`dotenvy`、`clap 4`、`dialoguer 0.11`、`reqwest 0.12`（rustls，供向导校验）。

### 5.2 HTTP API（whiten-server，仅监听 127.0.0.1）

| 端点 | 作用 | 关键返回 |
|---|---|---|
| `GET /health` | 服务与 worker 状态 | `state`（loading / ready / degraded）、已加载模型、设备 |
| `POST /session` | 载入图片创建会话 | `image_id`、宽高、人脸数、初始指标、**gate 结论** |
| `GET /session/{id}` | 会话详情 | 当前产物、产物列表、配额余量、**undo 深度** |
| `POST /upscale` | 4x 超分（每会话限 1 次） | 新产物、尺寸、耗时、**seam 检查** |
| `POST /retouch` | 磨皮/去瑕疵 | 新产物、瑕疵覆盖率、**oversmooth 检查** |
| `POST /whiten` | 美白匀肤 | 新产物、肤色覆盖率、**plaster_face 检查** |
| `POST /parse` | 人脸部件 mask | 各部件覆盖率、mask 路径 |
| `POST /ground` | 开放词汇定位 | 框、mask、score |
| `POST /op` | 局部算子 | 新产物、变化像素占比、**qc 摘要** |
| **`POST /restore`** | **人脸修复（GPEN，agent 决定）** | **新产物、identity 结果、是否自动回退、`restore_disabled`** |
| `POST /oneclick` | 确定性一键精修 | 产物列表、分段耗时、指标、**最终 qc 结论** |
| **`GET /qc/{id}`** | **当前产物的 QC 报告**（Rust 汇总 worker `qc`，带历史对比） | **checks 列表、pass、suggest** |
| **`POST /diff`** | **两个产物的数值差异** | **psnr / ssim / outside_mask_changed_px** |
| **`POST /identity`** | **两图身份相似度** | **cosine、pass** |
| **`GET /crop/{id}`** | **生成 100% 局部裁片** | **裁片路径、尺寸、scale** |
| **`POST /session/{id}/undo`** | **产物指针回退一步** | **当前指针、回退后产物、是否需重算 mask** |
| `POST /export` | 导出到 `renders/` | 路径、尺寸 |
| `GET /preview/{id}` | 生成并返回预览路径 | JPEG 路径（长边 1024） |
| `GET /metrics/{id}` | 当前质量指标 | JSON |
| `GET /pool` | 常驻池状态 | 已加载模型、权重占用、命中/淘汰次数、队列深度 |
| `POST /pool/release` | 手动卸载指定模型 | 释放结果与剩余预算 |
| `POST /pool/pin` | 置顶/取消置顶模型 | 当前 pin 列表 |
| **`GET /memory/hints`** | **当前图的经验提示（最多 3 条）** | **hints、每条带 source/n/confidence/advisory_only** |
| **`POST /memory/record`** | **记录一次任务结果** | **记录 id** |
| **`GET /memory/stats`** | **记忆库规模与命中率** | **各层条数、最近使用、命中率** |
| **`POST /memory/rollback`** | **删除一条坏经验** | **删除结果与剩余条数** |

约束：

- 请求体只传路径与参数，不传图片字节；限制 1MB。
- 所有路径先 `canonicalize`，再校验必须位于 `samples/`、`sessions/`、`renders/` 之一。
- `op` 白名单（v5 扩充）：

  | 组 | 算子 | 说明 |
  |---|---|---|
  | 影调 | `brighten` `curve` `levels` `contrast` `dodge` `burn` | `curve` 接受最多 8 个控制点；`dodge`/`burn` 需要 mask 或半径 |
  | 色彩 | `saturate` `temperature` `tint` `hsl` `whiten` | `hsl` 只动选定色相带 |
  | 质感 | `clarity` `texture` `sharpen` `denoise` `smooth` `blemish_remove` | `clarity` = 中频对比，`texture` = 高频锐化（反向于 clarity） |
  | 局部 | `teeth_whiten` `eye_brighten` | 区域由 FaceMesh 几何自动生成（见 6.2）。`restore` 不在 `/op` 白名单内，走独立端点 `POST /restore`（见 7.6） |
  | 几何 | `crop` `rotate` | 仅允许作用于 `original`，每会话 1 次，见下 |

- 所有算子统一签名 `out = img*(1-m) + op(img)*m`，`m` 由 `region` 参数决定：`skin` / `face` / `teeth` / `eye_white` / `lips` / `all` / `box:{x,y,w,h}`（归一化坐标）。
- **几何算子会改变画布**：执行后立即清空 masks 与后续产物，只在 `original` 上允许一次；避免出现"mask 与图对不上"的静默错误。
- **`restore` 是唯一需要预置条件的算子**：执行前必须已有 `identity` 参照（来自 `original` 或当前链头），且 `gate` 不是 reject；执行后强制跑 `identity`，不过即自动回退指针。配额 1 次/会话；调用必须带一句 `reason`（落进 `meta.json`）。
- strength 服务端钳制 [0,1]；单会话最多 12 次变更操作；超分 1 次；几何 1 次；`restore` 1 次。
- 检查类端点（`qc` / `diff` / `identity` / `crop` / `metrics` / `preview`）**不计入变更配额**，但限 60 次/会话，防止 agent 靠刷数字试探。
- worker 未就绪时返回 503 与 `state`，不排队堆积。

### 5.3 会话与产物

```
sessions/{uuid}/
  original.png
  artifacts/01_sr.png  02_retouch.png  03_whiten.png ...
  masks/skin.png  eyes.png  teeth.png ...
  crops/face0_512.png ...
  preview.jpg
  meta.json
```

- `meta.json`：源图路径、尺寸、人脸数、gate 结论、指标、产物列表、当前指针、**undo 栈**、每次变更的 QC 摘要、配额计数。
- 每个会话只保留最近 3 个热点产物，更早的移到 `sessions/{uuid}/cold/`，保留可追溯性；`undo` 到冷区产物时自动取回。
- 产物编号由 Rust 分配，Python 只按给定路径写文件，避免两边各自命名对不上。
- `undo` 只回退指针，不删产物：agent 可以 `undo` 后换个参数重试，也能回到任意历史版本导出。

### 5.4 worker 管理（`worker/mod.rs`）

- 启动后异步 `init`；`/health` 在 `init` 完成前返回 `loading`。
- 写队列 + 待响应表 + 每方法超时；响应按 `id` 派发。
- stderr 按行转 `tracing`（info/warn），不进入协议通道。
- 子进程 `kill_on_drop`，服务退出时先发 `shutdown` 再终止。
- 重启计数与最近一次错误暴露在 `/health`，便于定位。

### 5.5 QC 汇总（`qc.rs`）

Rust 不重算指标，只做三件事：

1. 按产物类型决定要跑哪些检查项（超分产物查 seam，磨皮产物查 oversmooth + ROI 一致性……）。
2. 把 worker 返回的 checks 与阈值表比对，得出 `pass / warn / fail`。
3. 把历史 QC 记进 `meta.json`，`/qc` 返回"这一步比上一步好在哪、坏在哪"。

阈值表放在 `qc.rs` 的常量里（不从 `.env` 读），保证同一版本行为可复现；阈值标定见第 10 阶段 16。

---

## 6. Python 模型层设计

### 6.1 原则

- 单线程主循环，无会话状态，无配置读取，无网络调用（模型下载除外）。
- 所有输入输出都是绝对路径；写文件前自行确保父目录存在。
- 路径统一用 `np.fromfile + cv2.imdecode` / `cv2.imencode + tofile`，规避 Windows 中文路径坑。
- 模型一律通过常驻池获取（见第 7 节），不再直接持有引用；`init` 只加载池元数据与用量记录。
- **QC 与 gate 不加载任何模型**（身份一致性除外，它只有 13MB）：它们是 agent 唯一不会"看错"的信息来源，必须便宜、快到可以每步都跑。

### 6.2 模块要点

| 模块 | 实现 |
|---|---|
| `pool.py` | 常驻池 / 待命池、评分淘汰、TTL 降级、single-flight 加载、用量持久化 |
| `sr_swin2sr.py` | 分块 256 / 重叠 32，反射 padding，重叠区羽化加权；输入先压到 `long_side/4` 以内，输出严格 4x；`inference_mode` + 物理核线程数；tile 网格参数随结果返回，供 seam 检查复用 |
| `retouch.py` | 复用 ModelScope `skin_retouching` 的 `UNet` / `RetouchingNet` / `DetectionUNet` 与 utils，复刻 `predict_roi` / `retouch_local`，去掉 TF 美白分支；只替换人脸 ROI，其余像素不变 |
| `whiten.py` | 肤色 mask（YCrCb ∩ HSV，排除眼睛/嘴唇/眉毛）+ 导向滤波分离高低频 + 亮度 S 曲线，边缘羽化；**先做光源估计（gray-world + 高光白片），混合光/暖光下自动下调强度并返回警告** |
| `teeth.py` | **不加模型**：FaceMesh 内唇多边形向内缩 15% 作牙齿区，区内 HSV 取低饱和高亮像素 + 形态学开闭 + 羽化；`eye_brighten` 用虹膜环外到内眼线之间的多边形，取 sclera 高亮区，只提亮不改色相 |
| `parse.py` | SegFormer 19 类，在最终分辨率推理；取最大连通域 + 膨胀 + 羽化；`face` 由多个部件合成 |
| `ground.py` | GroundingDINO-tiny 出框，SlimSAM 出 mask；只在需要非人脸目标时加载 |
| `qa.py` | MUSIQ 打分（0–100）+ 手工指标兜底；模型不可用时只返回手工指标并标注降级。**MUSIQ 只作参考分，不作为通过/不通过闸门**（它是自然图像模型，对磨皮过度不敏感） |
| `landmarks.py` | FaceMesh 468 点 + 虹膜；额外导出 yaw / roll / 眼开合比，供 gate 使用；失败时降级为 RetinaFace 5 点，不阻断流程 |
| `identity.py` | **ArcFace ONNX**：用 5 点做相似变换对齐 112×112，L2 归一化后取余弦；两图任一侧无法对齐时返回 `aligned:false` 并让 Rust 降级（不假报通过） |
| `restore.py` | GPEN 人脸修复，只作用于人脸 ROI；是否调用由 agent 决定（见 7.6）；输出强度与原图混合；**必须配 identity 闸门** |
| `ops.py` | 全部算子的统一入口，`out = img*(1-m) + op(img)*m`；`blemish_remove` 复用 RetouchNet 的 inpaint；`curve` 用单调三次插值；`dodge`/`burn` 用低/高通分离 + 加法混合 |
| `oneclick.py` | 分析 → gate → 质量评估 → 超分（按需）→ 长边降采样 → 磨皮 → 美白 → 预览 → 指标 → **QC**，任一项 fail 就停并返回建议 |
| `prefetch.py` | 下载并校验全部模型（含 GPEN、MUSIQ、FaceMesh、ArcFace ONNX），打印进度与落盘路径，可中断重跑 |

### 6.3 确定性 QC（`qc.py`）与门禁（`gate.py`）

这是 v5 的核心补充。全部是 numpy / cv2 计算，单张 2048 图在 1 秒内跑完。

| 检查 | 算法 | 用在 | 默认阈值 |
|---|---|---|---|
| `roi_outside_identical` | 与参照产物逐像素比较，mask 外差异像素数 | 磨皮、美白、局部算子 | 必须 = 0 |
| `oversmooth` | 皮肤 mask 内拉普拉斯能量 / 原图同区域；再看 8–16px 尺度的高频分位 | 磨皮、局部平滑 | ≥ 0.55 |
| `seam` | 沿超分 tile 网格（256/32，网格来自 worker）取边界行列梯度均值 / 邻域均值 | 超分 | ≤ 1.35 |
| `plaster_face` | 脸颊 vs 颈部/耳部 Lab ΔE00，与**原图同两处的 ΔE00** 之差 | 美白 | ≤ 4.0 |
| `color_shift` | 肤色区 Lab 均值漂移 ΔE00；a/b 通道偏移方向 | 美白、色温 | ≤ 6.0 |
| `clipping` | 高光 / 暗部截断像素比 | 影调类算子 | ≤ 0.5% |
| `noise_sigma` | 平坦区中值绝对偏差估计 | 建议 denoise / smooth 强度 | 只作建议 |
| `detail_loss` | 全图拉普拉斯方差比 + 五官边缘锐度比 | 任意产物 | ≥ 0.7 |
| `size_match` | 宽高与参照一致 | 非几何算子 | 必须相等 |
| `face_area` | 人脸框短边像素、占长边比例 | 会话创建、gate | ≥ 120px 且 ≥ 3% |
| `pose` | FaceMesh 关键点解 yaw / roll | gate | \|yaw\| ≤ 25°，\|roll\| ≤ 20° |
| `eye_open` | 上下眼睑距离 / 眼宽 | gate | ≥ 0.35 |
| `sharpness` | 人脸 ROI 拉普拉斯方差 | gate | 低于阈值就给 `warning`，不阻断 |

`gate` 的结论分三档：`pass` 照常走；`warn` 照常走但在返回里带 `warnings`（例如"人脸偏侧 18°，部件 mask 可能偏移"）；`reject` 直接拒绝执行磨皮/美白并给替代建议（例如"人脸只占 1.2%，请先超分或换图"）。**拒绝的判定发生在做事之前**，这是"只改 ROI 不出事故"的前提。

`qc` 的返回必须带可执行建议（`suggest`），agent 不应该自己猜阈值。

---

## 7. 模型常驻与待命池

### 7.1 三类状态先分清

| 概念 | 存在位置 | 卸载后是否丢失 |
|---|---|---|
| 会话上下文（原图、产物、mask、指标） | Rust 内存 + `sessions/` 磁盘 | 不丢 |
| 常驻池（权重已加载） | Python worker 进程内 | 丢失，重新加载为秒级 |
| 请求队列（等待模型的任务） | Rust 侧 | 不丢，模型就绪后继续 |

### 7.2 默认策略

| 项 | 默认值 |
|---|---|
| 权重预算 | 4096MB |
| 最大常驻模型数 | 6 |
| 空闲降级 TTL | 15 分钟 |
| 最短驻留时间 | 3 分钟（防抖动） |
| 启动预热 | 分数前 3：SR / 磨皮 / 人脸检测 |
| 常驻固定项 | 身份一致性（13MB，始终热，占 1 个槽位额度但不参与淘汰评分） |
| 手动置顶 | 支持，置顶模型不参与淘汰 |
| 用量持久化 | `models/usage.json`，原子替换，重启延续 |

评分：`0.45×最近使用 + 0.35×近 7 天频率 + 0.15×阶段权重 + 0.05×置顶`。SR、磨皮、人脸检测给固定基础分，避免被开放词汇模型挤出；GroundingDINO / SlimSAM 基础分为 0，只在触发 `ground` 时靠"最近使用"临时升分。

### 7.3 请求路径

1. Rust 收到请求 → 入任务队列（带 priority、超时、去重键）。
2. 调 worker `ensure(model)`：命中则直接执行；未命中则检查预算。
3. 预算不足 → 淘汰分数最低且「未在运行、未置顶、已过最短驻留」的模型。
4. 加载走 single-flight：同模型并发请求只触发一次加载，其余等待。
5. 加载期间请求排队，最长等待 120s，超时返回 503 与当前池状态。
6. 执行完成后不立即卸载，交给 TTL 定时任务降级。
7. **QC / gate / crop / diff 走独立快通道**：不排队、不占模型槽、不受并发 1 限制，保证每一步都能立刻验。

### 7.4 队列与并发

- CPU 全局并发 1，避免多个大模型同时占用内存；按模型 FIFO，两条优先级带（交互 / 批处理）。
- 去重键：输入路径 + mtime + 参数哈希；命中直接复用产物（`oneclick` 不去重）。**QC 结果同键复用**，避免同一产物反复算。
- 正在执行的任务不做强制中止，v1 只标记 `cancelled` 并等待当前分块结束。

### 7.5 可观测

`GET /pool` 返回：每个模型的状态（hot / loading / cold）、权重占用、最近使用、命中与淘汰次数、加载耗时、队列深度。`/health` 复用同一份数据。

### 7.6 人脸修复的开关归谁

v4 是"默认关 + 两个固定条件"。v5.1 改为：**由 agent 在规划时决定开不开，Rust 只负责"能不能真跑"。**

| 层 | 负责 | 不负责 |
|---|---|---|
| agent（Pi） | 判断这张图要不要修复：用户意图、gate 输出、`qc.sharpness` / `detail_loss` / `face_area` 数字 | 不判断配额、不判断内存、不判断身份合规 |
| Rust | gate 必须非 reject、identity 参照必须存在、配额（1 次/会话）、预算检查、失败自动回退 | 不替 agent 做"该不该修"的业务判断 |

`.env` 的 `RESTORE_ENABLED` 改为三态 `RESTORE_POLICY`：

| 值 | 行为 |
|---|---|
| `agent`（默认） | agent 可自由调用 `rt restore`，Rust 做安全校验 |
| `off` | 硬禁用，`rt restore` 返回 `restore_disabled`，给用户留一个总闸 |
| `always` | 预留，不建议使用 |

agent 的判断依据写进 SKILL.md，不让它凭感觉：

- **倾向开**：人脸框短边 < 300px 且 `qc.sharpness` 低于阈值；`detail_loss` < 0.7 且丢失集中在五官区；用户说"糊 / 不清楚 / 老照片 / 修复一下"
- **不该开**：`gate` 是 warn/reject；用户只是想"变白 / 皮肤好一点"；要求保留真实肤质（皱纹、毛孔、痣）；原图本身清晰只是噪点多（那是 `denoise` 的活）
- **开了之后**：产出必须过 `identity`，cosine < 0.72 由 Rust 自动回退指针并把 fail 写进返回，agent 不许绕过重试
- **`oneclick` 不含 restore**：确定性一键链路里没有生成式步骤，想修复必须显式调用

---

## 8. Agent 编排

- `.pi/AGENTS.md`：角色、工具契约（只通过 `rt.exe`）、标准流程、硬约束、失败处理（最多重试 1 次）。
- `.pi/skills/portrait-retouch/SKILL.md`：触发词、中文指令 → 子命令映射、质量阈值、输出规范。

### 8.1 自检闭环（v5 改写）

旧流程是"看指标 → 不达标就发整图给 VLM"，问题在于 1024 长边预览已经把纹理抹平，VLM 看不出磨糊、接缝、色斑。新流程：

```
1. rt analyze        → gate：pass / warn / reject
2. rt oneclick / op  → 变更
3. rt qc             → 确定性检查，先看数字
4. 若 qc.pass        → 直接导出，不看图
   若 qc 某项 fail  → 有 suggest 就按建议改一次，再回 3
   若 qc 全 pass 但
   主观不确定         → rt crop 取人脸 100% 裁片，再交 VLM
5. rt export
```

规则：

- **VLM 只看裁片（crop），不看整图缩放**。整图只在"构图/曝光/整体气色"这类全图判断时才用，且明确告知 VLM 这是缩略图，纹理不可评。
- 每轮最多 3 次 VLM 调用；`VLM_REVIEW=off` 时只用 qc 数字判断。
- 指标异常（qc 有明显 fail）时**禁止**先看图：那是拿模糊证据覆盖确定证据。
- agent 不许自己发明阈值；阈值来自 `/qc` 返回的 `threshold` 与 SKILL.md 的表。

### 8.2 工具配额

| 类别 | 上限 | 说明 |
|---|---|---|
| 变更类（upscale/retouch/whiten/op/oneclick/restore/geometry） | 12 次/图 | 超分 1 次、几何 1 次 |
| 检查类（analyze/qc/diff/identity/crop/metrics/preview） | 60 次/图 | **不计变更配额**，鼓励多验 |
| VLM 复看 | 3 次/图 | 走 crop 或 preview |
| 失败重试 | 1 次/步 | 同一参数不重试 |

单图正常路径约 6–8 次调用（analyze → oneclick → qc → 可能 1 次修正 → qc → crop+VLM → export）。**12 次变更预算是够的，但不能靠试错用掉**，所以 qc 必须给 suggest。

### 8.3 rt 子命令 ↔ 端点

| `rt` 子命令 | 端点 | 计变更配额 |
|---|---|---|
| `rt session <img>` | `POST /session` | 否 |
| `rt analyze` | `POST /session` 的结果 / `GET /metrics/{id}` | 否 |
| `rt oneclick` | `POST /oneclick` | 是 |
| `rt retouch` / `rt whiten` / `rt upscale` | 对应端点 | 是 |
| `rt op <name> --region ... --strength ...` | `POST /op` | 是 |
| `rt restore` | `POST /restore`（v5 补端点，等价 op `restore`） | 是 |
| `rt qc` | `GET /qc/{id}` | 否 |
| `rt diff <a> <b>` | `POST /diff` | 否 |
| `rt identity <a> <b>` | `POST /identity` | 否 |
| `rt crop --face 0 --size 512` | `GET /crop/{id}` | 否 |
| `rt undo` | `POST /session/{id}/undo` | 否 |
| `rt preview` | `GET /preview/{id}` | 否 |
| `rt export` | `POST /export` | 否 |
| `rt pool` | `GET /pool` | 否 |

- `.pi/settings.json` 只放模型名等非密钥项；Key 只存在于 `.env`，Pi 启动时由 Rust 注入环境变量。Pi 的 settings schema 以实现时安装版本为准，不预先臆造字段。
- 输出统一 `--json` 可选，失败一律非 0 退出码 + 中文错误到 stderr。

### 8.4 决策权与安全边界

凡是"会影响画质真实性"的重决策都交给 agent 在规划时定，Rust 只保留不可越过的硬约束：

| 决策 | 谁定 | Rust 的硬约束 |
|---|---|---|
| 要不要超分 | agent | 每会话 1 次；内存不足直接拒绝 |
| **要不要 GPEN 修复** | **agent** | **gate 非 reject、identity 参照存在、1 次/会话、预算检查、不过自动回退** |
| 磨皮 degree / 美白强度 | agent（可参考 `qc.suggest`） | 钳制 [0,1]；`oversmooth` / `plaster_face` fail 时返回警告但不阻断 |
| 用哪个算子 | agent | 白名单 21 个 |
| 导出哪一版 | agent | identity 必须过；`qc` 有 fail 时要求 `--force` 才导出 |

原则：**agent 有决策权，没有豁免权。** 决定的边界在哪里由 Rust 画，画完就不可协商。

---

## 9. 首次部署与终端向导

`whiten-setup` 是 Rust 二进制，全部交互在终端完成，不打开浏览器、不要求手改文件：

| 子命令 | 内容 |
|---|---|
| `check` | 检查 Python 3.12、Node ≥ 20、cargo、磁盘余量；不满足时给安装指引 |
| `deps` | 建 `.venv`（优先 uv，回退 venv），按 `pip.ini` 镜像装 `worker/requirements.txt`（含 `onnxruntime`） |
| `prefetch` | 调 `python -m whiten_worker.prefetch`，设置 HF/ModeScope 镜像与项目内缓存目录；单独拉 ArcFace ONNX |
| `config` | 交互向导；已有 `.env` 时询问保留或重配 |
| `launch` | 确保服务健康（未起则拉起），然后以当前目录启动 `pi`，注入 `.env` 环境变量 |
| `all` | check → deps → prefetch → config |

`config` 向导：

1. 服务商六选一：DeepSeek / 通义千问 / 火山方舟豆包 / OpenAI / Gemini / 自定义 OpenAI 兼容。
2. Base URL（按服务商给默认值，可改）。
3. API Key：隐藏输入，不回显、不进日志、不作为命令行参数。
4. 模型名：默认值 + 手填；可选拉取 `/models` 列表，失败回退手填。
5. VLM 自检开关，选开但模型无视觉能力时明确警告。
6. 服务端口，默认 8765。
7. 实测校验：发一次最小 `chat/completions`；401 / 404 / 超时 / 不可达分别给中文原因，可重试或回退上一步。
8. 写入 `.env` 后用 `icacls` 收紧到当前用户；摘要只显示 Key 后 4 位。

`.env` 里 `RESTORE_POLICY` 默认写 `agent`，向导不询问；想全局关掉生成式修复时手改成 `off` 即可。

---

## 10. 实施阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| 1 | Rust workspace + 配置 + 会话 + 守卫骨架 | `cargo build` 通过；单测覆盖路径白名单、强度钳制、配额、几何算子清空 masks |
| 2 | worker 协议 + 模型池骨架 | 子进程拉起后 `/health` 从 loading 变 ready；池状态可查询；脏 stdout 不会让后端 panic |
| **3** | **确定性 QC + gate（先于所有图像功能）** | **`roi_outside_identical` 造一张人为改一个像素的图能报出 1；`oversmooth` 对原图/高斯模糊图给出可区分分数；`seam` 能检出人为注入的接缝；单张 2048 图耗时 < 1s；无模型依赖下全部通过** |
| 4 | 超分模块 | 512 输入输出严格 2048；`seam` 检查通过（≤1.35）；峰值内存 < 6GB |
| 5 | 磨皮模块 | 输出尺寸不变；`roi_outside_identical` = 0；`oversmooth` ≥ 0.55；无人脸返回明确错误码；`gate` reject 时不出图 |
| 6 | 美白 + 影调/色彩算子 | strength=0 逐像素一致；眼睛/嘴唇不被误伤；`plaster_face` ≤ 4.0；暖光样例自动降强度并给警告 |
| 7 | **牙齿美白 + 眼白亮眼** | **牙齿 mask 落在牙齿上（样例目视 + 覆盖率合理）；不误伤嘴唇/舌头；眼白提亮不改色相；失败时降级为不执行而不是乱涂** |
| 8 | 定位 + oneclick | 部件 mask 落点正确；一键精修一次请求完成；oneclick 内部 QC fail 能停下并给建议 |
| 9 | 常驻池 + 队列 | 启动按分数预热前 3；TTL 到期卸载；预算不足按分数淘汰；同模型并发只加载一次；`/pool` 数据正确；QC 快通道不被模型队列阻塞 |
| 10 | 质量评估 + FaceMesh | MUSIQ 分数可用且模型缺失时能降级；关键点落到眼睛/嘴唇；能解出 yaw/roll/眼开合 |
| 11 | **身份一致性** | **同人不同图 cosine > 0.8，不同人 < 0.5；侧脸/遮挡时返回 `aligned:false` 而不是假通过；13MB 权重常驻不超预算** |
| 12 | 人脸修复（agent 决定） | `RESTORE_POLICY=agent` 下 agent 能自主发起并拿到校验结果；`off` 时返回 `restore_disabled`；只改人脸 ROI；**identity 不过自动回退指针**；gate reject 时拒绝执行 |
| 13 | HTTP API + rt CLI + undo | 全部端点跑通；非 0 退出码与错误提示正确；undo 能连续回退到任一历史产物并正常导出 |
| 14 | 终端向导 | 删 `.env` 重跑能完整引导；错误 Key 被拒绝且可重试；Key 不出现在日志/`.pi`/命令行 |
| 15 | Pi 接入 + 裁片自检闭环 | `rt` 可在 Pi 的 bash 中调用；`/skill:portrait-retouch` 按 8.1 流程执行；配额约束生效；VLM 只收到 crop |
| 16 | 端到端 + 阈值标定 | 低/中/高像素三张样例跑通；**用样例回标 6.3 的阈值，把最终值写进 `qc.rs` 与 SKILL.md**；记录每阶段真实耗时；VLM 只在开关打开时发生 |
| 17 | **记忆层** | **同图二次进入能命中指纹；n<3 的经验只展示不推荐；版本变化后旧经验降级；回滚能删除单条；库文件无图只有指纹** |

每完成一个阶段同步进度，不攒到最后。

---

## 11. 风险与应对

| 风险 | 应对 |
|---|---|
| Python 向 stdout 污染输出 | 进程内禁止 print；日志强制 stderr；协议解析失败只记录不崩 |
| worker 崩溃 | 待响应请求统一失败返回；最多重启 2 次；`/health` 暴露 degraded 与最后错误 |
| CPU 上超分慢 | 跳过超分路径；agent 每图只超分一次；进度事件经 TUI 日志可见 |
| Windows 中文路径 | `imdecode/imencode` + `fromfile/tofile`；Rust 侧统一 UTF-8 |
| Pi 无权限弹窗 | Rust 侧白名单 + 配额；AGENTS.md 约束；只在项目目录运行 |
| VLM 把原图外发 | 只允许 crop 或预览图 + `VLM_REVIEW` 开关；AGENTS.md 禁止上传 `samples/` |
| **VLM 把"磨糊了"判成"挺好"** | **VLM 不作为纹理质量的判据；纹理由 `oversmooth` 数字判定；VLM 只看裁片** |
| **QC 阈值拍脑袋导致误判** | **阶段 3 用合成图验证算法方向，阶段 16 用真实样例回标；阈值集中在 `qc.rs` 与 SKILL.md 一处** |
| **ArcFace 在侧脸/遮挡下不可靠** | **返回 `aligned:false`，Rust 降级为"要求 VLM 复核"而不是默认通过；gate 阶段就该拦掉极端侧脸** |
| **QC 与模型结果不同步** | **QC 永远基于落盘文件 + 明确 ref 路径重算，不信任 worker 自报数字；`outside_mask_changed_px` 是硬断言** |
| 算子扩充后参数空间爆炸 | 每个算子固定参数集 + 服务端钳制；`curve` 限制 8 个控制点；agent 只能通过 `rt op` 的枚举参数调用 |
| 几何算子与 mask 失配 | 只允许作用于 `original` 且执行后清空 masks；在 guard 里硬拦 |
| Key 泄漏 | 只写 `.env` 并收紧 ACL；向导不回显、不传参、不写 `.pi/` |
| 模型下载失败/中断 | 项目内镜像与缓存目录；打印模型 ID 与镜像地址；可重跑续传 |
| 美白假面/磨皮过度 | 肤色 mask + 强度上限 + **plaster_face / oversmooth 数字闸门** + VLM 复核 |
| 会话状态膨胀 | 热点产物最多 3 个，其余冷存；QC 报告只留最近 5 条摘要 |
| 模型池抖动 | 最短驻留 3 分钟；TTL 到期才卸载；同一模型并发只加载一次 |
| GPEN 内存峰值 | 不进常驻池；调用前检查预算，必要时淘汰开放词汇模型；失败不影响主链路 |
| **GPEN 改脸** | **identity 硬闸门 < 0.72 自动回退指针 + 1 次/会话配额；SKILL.md 给判断表，不让它每张都开** |
| **agent 滥用 restore** | **配额 + gate 前置 + identity 回退三道闸；另有 `RESTORE_POLICY=off` 可全局硬关** |
| **agent 决策与用户意图对不上** | **每次调用 `restore` 必须带一句 `reason`（写进 `meta.json` 与返回），便于事后核对它当时凭什么开的** |
| **记忆被脏数据污染** | **n<3 只展示不推荐；每条经验可回滚；写入必须带来源与版本；经验更新按样本量加权，新样本不能单条覆盖历史** |
| **记忆变成 token 洪水** | **hints 硬上限 3 条；只给结构化建议不给散文；无命中就明确说没有** |
| **换了模型后旧经验还在误导** | **每条经验绑 `model_set` 与 `qc_version`，不一致自动降级为 advisory_only** |
| **记忆库泄漏隐私** | **只存哈希与统计量，不存图、不存原始路径；`memory/` 可单独删除而不影响 sessions** |
| MUSIQ / FaceMesh 装不上或权重下载失败 | 两者都是增强项：QA 降级手工指标，关键点降级 RetinaFace 5 点，主流程不阻断；牙齿/眼白降级为不执行 |
| pyiqa 依赖与 numpy/torch 版本冲突 | 固定版本组合写入 requirements；冲突时保留手工指标并明确报降级原因；**MUSIQ 本就不作闸门，冲突代价可控** |

---

## 12. 记忆层

小模型只管单张图，agent 只管单次会话。**记忆负责把一次的经验变成下一次的先验。**

### 12.1 三层分开

| 层 | 作用域 | 存哪里 | 生命周期 | 回答的问题 |
|---|---|---|---|---|
| 工作记忆 | 单会话 | `sessions/{uuid}/meta.json` + `attempts.jsonl` | 会话结束冷藏 | 这张图我改到第几步了？上一步结果如何？ |
| 任务记忆 | 同图 / 同人 | `memory/fingerprints.json` | 长期，带 LRU | 这张脸（这个人）以前用过什么参数？哪步失败过？ |
| 长期经验 | 跨任务 | `memory/tasks.jsonl` + `memory/experience.json` | 长期，带版本与衰减 | 遇到这种条件，通常该怎么办？ |

`attempts.jsonl` 是新增的：每行一次变更（算子、参数、qc 结论、reason），agent 换手或
重开会话时靠它接上，而不是靠上下文。

### 12.2 指纹

两套指纹，解决两类复用：

| 指纹 | 算法 | 稳定于 | 用于 |
|---|---|---|---|
| `phash` | DCT 感知哈希（8×8，64 bit） | 调色、轻度压缩 | 同一张图重做、批量里的重复图 |
| `face_hash` | ArcFace embedding 量化 | 同一人的不同照片 | 同一个人换姿势/换光重拍 |

`phash` 由 Python 侧算（`fingerprint.py`，cv2 十行）；`face_hash` 复用阶段 11 的
ArcFace，不额外装模型。两者都**只存哈希与统计量，不存图**。

### 12.3 经验的形状

不存散文，存可校验的结构：

```json
{
  "id": "rule_7f3c",
  "tags": ["oversmooth_fail", "face_area_lt_3pct", "op_retouch"],
  "action": {"op": "retouch", "degree": 0.5},
  "outcome": {"n": 12, "success": 10, "fail": 2},
  "confidence": 0.83,
  "model_set": "2026-11-27",
  "qc_version": "2026-11-27",
  "created_at": "...",
  "updated_at": "..."
}
```

匹配方式：查询带一组 tags（来自 gate 结果、qc 的 fail 项、当前 op、face_area 分桶），
按 tag 重合度排序，取前 3。**不做模糊语义匹配**——宁可少给，不要给错。

### 12.4 五条硬规矩

1. **记忆是数据不是指令**：每条 hint 必带 `source` / `n` / `confidence` / `advisory_only`。
2. **n < 3 只展示不推荐**：`advisory_only = true`，agent 不许拿它当依据。
3. **失败经验优先**：记录失败的门槛低于记录成功，失败是硬事实。
4. **客观事实 Rust 记，主观判断 agent 记**：qc 数字、identity 余弦、耗时由 Rust 自动写；
   agent 只补 `reason`。只靠 agent 主动写，它一定会忘。
5. **hints 最多 3 条**：记忆一旦变成 token 洪水，就会把真正重要的上下文挤掉。

### 12.5 冷启动与陈旧

- **冷启动**：`GET /memory/hints` 在没有足够样本时返回 `available: false` 与原因，
  **不能返回空列表让 agent 以为"没建议 = 用默认值"**。
- **陈旧**：每条经验绑 `model_set` 与 `qc_version`。两者任一与当前不一致时，该条
  降级为 `advisory_only: true` 并在 hint 里说明原因（换了模型/改了阈值，旧经验不再可信）。
- **回滚**：`POST /memory/rollback` 删除单条，用于一条坏经验污染了后续任务时立刻止血。

### 12.6 写入时机

| 时机 | 谁写 | 写什么 |
|---|---|---|
| 每次变更后 | Rust 自动 | `attempts.jsonl`：op、参数、qc 摘要、耗时 |
| 导出时 | Rust 自动 | `tasks.jsonl`：最终参数、整体 qc、identity、fingerprint |
| 导出时 | agent 可选 | `reason`：为什么这么改，供以后回看 |
| 经验更新 | Rust 计算 | 同 tags 同 action 的结果累加，重算 confidence |

agent 不需要"记得写记忆"——客观事实全自动落盘，它只负责在导出时补一句人话。

### 12.7 端点

| 端点 | 作用 |
|---|---|
| `GET /memory/hints?input=<path>&op=<name>` | 算指纹 + 匹配经验，返回 ≤3 条 |
| `POST /memory/record` | 记录一次任务结果（导出时调用） |
| `GET /memory/stats` | 各层条数、命中率、最近更新 |
| `POST /memory/rollback` | 删除单条经验或指纹 |

---

## 13. 不做的范围

- 不做 Web 前端（入口是 Pi TUI）。
- 不写 TypeScript 扩展、不接 MCP、不做子 agent。
- 不用 PyO3 嵌入解释器。
- 不做视频、不训练模型、不使用扩散模型改图。
- 不引入 shell / bat / ps1 胶水脚本。
- 人脸修复只做 agent 按图决定的选项，不进 `oneclick` 默认链路，不做整图生成式重绘。
- 不做 LUT / 预设管理、不做批量队列、不做多人协作。
- 不接本地 LLM，不自建模型评测服务。
