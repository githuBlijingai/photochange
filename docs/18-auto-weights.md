# 增量：外部权重首次启动自动下载

三个权重（GPEN 271MB、MUSIQ 104MB、joint 218MB）超过 GitHub 单文件 100MB 上限，
仓库里放不下。阶段 14 的结论是"让用户看 README 手动 curl"，实际用起来第一步就卡人：
克隆完想修一张脸，先要读文档、复制三条命令、自己核对 SHA-256。

这次把它们改成**首次启动自动下载，失败才提示手动步骤**，能力不砍、文档不删，
只是把"读文档"从必经路径降级成兜底。

## 1. 两个触发点

| 入口 | 行为 |
|---|---|
| `whiten-setup launch` | 起服务**之前**先跑 `whiten_worker.prefetch --only gpen,musiq,joint`，进度直接打在终端；下载失败只打印提醒，不拦启动 |
| 直接起 `whiten-server` | 启动时探测三个文件，缺了就 `tokio::spawn` 同一个 prefetch；服务立刻可响应 `/health`，下载在后台 |

两条路都复用阶段 14 已有的 `prefetch.py`：`.part` 临时文件、Range 续传、大小 +
SHA-256 对上才原子改名。Rust 侧不重复维护大小/SHA-256，只判断"文件在不在"。

`whiten-setup launch` 是推荐入口，所以下载是**前台带进度**的；开发时 `cargo run`
直接起服务则走后台，不耽误 `/analyze`、`/qc` 这些不依赖缺失权重的端点。

## 2. 状态：`/health.weights`

```json
"weights": {
  "managed": true,
  "auto": true,
  "state": "downloading",
  "missing": ["joint"],
  "detail": "186.0MB / 217.1MB（85%）",
  "hint": null
}
```

- `state`：`ready` / `downloading` / `failed` / `disabled`；
- `detail`：最近一行 prefetch 输出（进度、失败原因）；
- `hint`：只有失败或关闭自动下载时才给 README 的手动步骤；
- `managed=false`：测试或嵌入式使用 `AppState::new` 时的默认值，行为与加这个功能之前一致。

每次读状态都会用磁盘实际情况校正 `missing`：用户在服务运行期间手动下好了权重、
或 `launch` 先下完再拉起服务，都不会被旧状态一直拦着。

## 3. `/restore` 的闸门

检查位置在 `policy → reason → 人脸/gate` 之后、身份预检与扣配额之前：

- 权重缺、但正在下载 → **503 `model_unavailable`**，message 带进度，
  hint 指向 `GET /health` 的 `weights.detail`；
- 下载失败 / `WHITEN_AUTO_PREFETCH=off` → **503**，hint 给 README「手动下载的权重」
  与 `whiten-setup prefetch`；
- 权重就绪 → 原流程不变。

不扣配额、不建产物；gate 拒绝（422）仍然优先于权重检查，不会因为权重没下完就把
"这张图没有脸"报成 503。

## 4. 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `WHITEN_AUTO_PREFETCH` | `on` | `off` 时服务只探测、不下载，`/restore` 直接给手动步骤；`whiten-setup launch` 也跳过预下载 |

离线机器、CI、或明确想自己管 `models/` 的场景用 `off`。

## 5. 实测

**后台下载（临时 root，gpen/musiq 硬链接、只缺 joint，端口 18790）**

```
06:36:29 weights: 外部权重缺失，开始后台自动下载 missing=["joint"]
06:36:29 [1/3] gpen：已就绪
06:36:29 [2/3] musiq：已就绪
06:36:29 [3/3] joint：missing，开始处理
06:36:32 whiten-server 监听 http://127.0.0.1:18790
06:36:37 [3/3] joint：完成 → .../models/retouch/joint_20210926.pth
06:36:37 外部权重已全部就绪
```

下载期间 `/health` 实测：

```
ready {'managed': True, 'auto': True, 'state': 'downloading',
       'missing': ['joint'], 'detail': '186.0MB / 217.1MB（85%）', 'hint': None}
```

约 8 秒后（本机网络，218MB）：

```
{'state': 'ready', 'missing': [],
 'detail': '已自动下载并通过大小/SHA-256 校验', 'hint': None}
```

文件 227,618,450 字节，SHA-256 `c9e1388b…78351a`，与仓库内既有副本一致；
服务全程 `state=ready`，模型 worker 与 QC 快通道正常就绪。

**关闭自动下载（缺 gpen，`WHITEN_AUTO_PREFETCH=off`，端口 18791）**

```
/health.weights = {state: disabled, missing: ["gpen"],
                   detail: "WHITEN_AUTO_PREFETCH=off，跳过自动下载",
                   hint: "按 README「手动下载的权重」用 curl…"}

POST /restore → HTTP 503
{"error":{"code":"model_unavailable",
          "message":"GPEN 人脸修复 权重缺失，人脸修复（/restore）不可用；…",
          "hint":"按 README「手动下载的权重」… 或重跑 whiten-setup prefetch"}}

配额：restores_used 0，artifacts 0
```

**向导同一段命令**（三个文件都在时）：

```
$ WHITEN_ROOT="$PWD" whiten-setup prefetch --only gpen,musiq,joint
[1/3] gpen：已就绪
[2/3] musiq：已就绪
[3/3] joint：已就绪
全部必需权重已就绪                     # exit 0
```

测试：Rust lib 84 项（新增 6 项：缺三件、齐全、刷新、失败提示、未托管、截断）+
rt 2 + setup 4，集成 30 项（新增 `/health.weights`、下载期间 restore 不扣配额）；
Python 159 项不变。全量 0 warning。

## 6. 边界

- 只做**存在性**探测。已有文件被截断/损坏时不触发重下（大小与 SHA-256 检查在
  prefetch 内）；修复用 `whiten-setup prefetch`。
- 两个 `whiten-server` 同时指向同一个 root 会并排下载同一个文件；没有加跨进程锁，
  正常用向导或单实例不会遇到。
- 首次启动多约 600MB 流量，这是"开箱即用"的代价；`WHITEN_AUTO_PREFETCH=off` 可关。
- Windows 未实机：走的仍是 `Config::resolve_python` 与 `tokio::process`，路径不含
  平台专属 API；失败兜底文案里给了 PowerShell 的 `Invoke-WebRequest`。

## 7. 决策

见 `docs/decisions.md` D-041。
