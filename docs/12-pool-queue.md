# 阶段 9：常驻池 + 队列

这一阶段的验收是六件事：启动按分数预热前 3、TTL 到期卸载、预算淘汰按分数、
同模型并发只加载一次、`/pool` 数据正确、**QC 快通道不被模型队列阻塞**。
前四件在阶段 2/5 已有骨架，这一轮补齐并验证；重点是最后一件——它决定
"每一次改完能不能马上验"。

## 1. 预热：从写死名单改成按评分挑前 3

原来 `WorkerConfig.warmup` 是写死的 `["sr_swin2sr", "retouch", "retinaface"]`。
PLAN 7.2 要求"分数前 3"，而评分里有一项是**近 7 天使用频率**——写死名单等于永远
忽略用量。改成：

```
WHITEN_WARMUP 未设置 / auto  → pool.warmup_plan(3)  按当前评分挑前 3
WHITEN_WARMUP=off            → 不预热（测试默认）
WHITEN_WARMUP=a,b,c          → 显式名单，用于调试
```

`warmup_plan` 的规则：

- 基础分为 0 的懒加载模型（GroundingDINO / SlimSAM / GPEN）不参与预热；
- 从没用过的模型也能凭阶段基础分入选（冷启动可用）；
- 排序键 `(-score, -uses_7d, name)`，同分时按 7 天次数、再按名字，**每次启动可复现**。

实测（本机 `usage.json` 有历史）：`warmup = ['sr_swin2sr', 'retouch', 'retinaface']`，
`/health` 能看到这个列表和 `queue_depth`。

## 2. TTL 到期卸载：从"顺带"变成巡检

`pool.poll_ttl()` 原来只在 `ensure()` 时顺带跑；服务空闲时模型永远不会降级。
现在 server 起一个 Tokio 定时任务：

- 默认每 `WHITEN_TTL_POLL_SECONDS=60` 秒一次，`0` 关闭；
- 队列里有任务（`queue_depth > 0`）就跳过这一轮，**不插模型队列的队**；
- 调用 worker 的 `pool_ttl`，卸载结果写 info 日志。

卸载只清 handle、保留计数（D-024）。实测把 TTL 调到 6 秒：

```
stats.ttl_unloads = 3
cold-but-kept = [('retinaface', 9), ('retouch', 19), ('sr_swin2sr', 14), ...]
```

也就是"降级了但没失忆"——重新加载后评分继续累加。

## 3. 同模型并发只加载一次（single-flight）

worker 是单线程 JSONL，加载本身就串行；池里再加一道显式闸门：

```python
if entry.state == LOADING:
    raise WorkerError("pool_reentry", ...)
```

`ensure()` 先占 `LOADING` 再调 loader，所以第二个并发请求会拿 `pool_reentry`
而不是触发第二次加载。测试 `test_single_flight_reentry_is_detected` 用
"loader 内部再 ensure 一次"精确复现了这个场景。

## 4. QC 快通道：第二个 worker 进程

### 问题

worker 是**串行** JSONL：一条 4 分钟的超分，会把排在后面的 `/qc` 一起堵住。
阶段 8 冒烟里实测过：超分进行中打 `/qc`，30 秒超时返回 `HTTP 000`。
PLAN 7.3 要求"QC / gate / crop / diff 走独立快通道"，所以拆进程：

```
whiten-server
 ├─ 模型 worker（预热、超分、磨皮、美白、定位…）
 └─ 快通道 worker（WHITEN_WARMUP=off，只跑 numpy/cv2）
```

- 路由：`/qc`、`/diff`、指纹（`/memory/hints` 里的 phash）走快通道；
  模型类请求仍然走模型 worker。
- 开关：`WHITEN_FAST_WORKER=on|off`（默认 on）。关掉或启动失败时**自动退回**
  模型 worker，功能不缺损，只是会被大请求堵住。
- 代价：多一个 Python 进程（numpy+cv2 常驻约 100MB）；换来的是 QC 永远不用排队。

### 验收

| 场景 | 结果 |
|---|---|
| 两个 worker 都起来 | `/pool` → `"fast_worker":"ready"`，`/qc` 实测 **0.04s** |
| 模型 worker 被 `_selftest_sleep` 占住 3 秒 | `/pool` 的 `queue_depth` 立刻 ≥1，同一时间 `/qc` **< 2s 返回**（测试 `qc_fast_path_is_not_blocked_by_the_model_queue`） |
| 超分进行中（阶段 8 冒烟） | 修复前 30s 超时；现在 QC 走快通道（测试用 sleep 钩子复现同一队列占用） |

## 5. `/pool` 与 `/health` 的数据

`/pool` 现在能回答"现在忙不忙"：

| 字段 | 含义 |
|---|---|
| `models[]` | 每个模型 `state`（hot/loading/cold）、`uses`、`score`、`idle_seconds`（冷的是 null） |
| `hot` / `used_mb` / `budget_mb` / `max_resident` / `ttl_seconds` | 占用与策略 |
| `stats` | `hits` / `misses` / `loads` / `evictions` / `ttl_unloads` / `load_seconds` |
| `queue_depth` | **Rust 侧**已发出未回包的请求数（含正在执行那条） |
| `fast_worker` | 快通道状态（`ready` / 关掉时 `null`） |
| `stale` | worker 忙到 2 秒探测超时时为 `true`：此时 `models` 为空，但 `queue_depth` / `fast_worker` 仍然准确 |

`/health` 的 `worker.queue_depth` 是同一个数；`worker.warmup` 是实际预热成功的名单。

## 6. 测试

- Python 123 项：池新增 `warmup_plan` 三项（评分排序、用量优先、数量与空集）、
  `single-flight` 重入检测。
- Rust 78 单测 + **16 集成**（`worker_integration` 9 + `http_endpoints` 7），
  其中 HTTP 新增：`qc_fast_path_is_not_blocked_by_the_model_queue`、
  `pool_reports_queue_depth_and_fast_worker`。

## 7. 还留在后面的事

- PLAN 7.4 的任务队列细节（优先级带、去重键、`cancelled` 标记）没有实现：
  现在只有"发出去、排队、超时"三件事。去重与优先级等到阶段 13 收口 API 时一起做。
- `git` 版本里的 `/pool` 一致性（多实例）不需要：服务只监听 127.0.0.1，单实例。

## 补丁（阶段 11）：`WHITEN_WARMUP=off` 曾被当成 auto

- 现象：阶段 11 冒烟时 `WHITEN_WARMUP=off` 的 worker 仍然预热了
  `['sr_swin2sr','retouch','retinaface']`、占用 480MB，`/health` 从启动到 ready 要 24s。
  QC 快通道本来靠 off 保持轻量，这个 bug 让它也背了 480MB。
- 原因：`Runtime.init` 里 `if not planned or "auto" in planned` 把**空列表**（off 解析出来的
  结果）也当成了 auto，于是回落到按评分挑前 3。
- 修复：只有显式 `auto` 才调 `warmup_plan(3)`；空列表保持"一个都不预热"。
  `backend/tests/worker_integration.rs` 的 `starts_and_reports_pool` 加断言
  `status.warmup.is_empty()`（测试本来就传 off，之前只比对 hot == warmup，所以漏了）。
- 结果：同一命令下 worker ready **3s**（24s → 3s）、`/pool` 启动时 `used_mb 0 / hot []`；
  跑一次 `identity` 后只加载 `arcface + facemesh`，`used_mb 23`。
