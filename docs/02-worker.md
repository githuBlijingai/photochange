# 阶段 2：worker 子进程与常驻池

验收目标（PLAN 第 10 节）：子进程拉起后 `/health` 从 loading 变 ready；池状态可
查询；脏 stdout 不会让后端 panic。

## 拓扑

```
whiten-server (Rust)
   │  spawn: .venv/bin/python -u -m whiten_worker --models-dir models --device auto
   ├─ stdin  ← mpsc 写队列（单写者，避免多任务交叉写半行）
   ├─ stdout → 逐行解析：响应 / 进度 / 脏行
   └─ stderr → tracing（debug 级）
        │
   whiten_worker (Python，单线程主循环)
        └─ Pool：权重常驻 / 淘汰 / TTL / 用量持久化
```

## 协议

三类行，其余一律当脏行：

```json
{"id":"...","method":"retouch","params":{...}}                       // 请求
{"id":"...","ok":true,"result":{...}}                                // 响应
{"event":"progress","id":"...","stage":"sr","pct":0.42,"detail":"..."} // 进度
```

超时按方法配：`init/upscale/oneclick` 3600s，其余 600s（`timeout_for`）。

超时不是"只报错"：Rust 会**杀掉 worker 并重启**。Python 主循环是单线程
`for line in sys.stdin`，旧任务不结束，后面的请求会全排在它后面一起超时；
而且任务随时可能把文件写出来。torch 推理没法协作式中断，杀进程是唯一可靠的
办法。超时主动重启不消耗"连续崩溃"预算（`deliberate_restart`）。

## Rust 侧的三条底线

1. **脏 stdout 不能崩**：`parse_line` 返回 `Incoming::Malformed`，只 `warn!` 一行，
   继续读下一行。第三方库 `print` 到 stdout 是常态，不能靠"大家守规矩"。
2. **子进程死了，挂起请求必须失败返回**：`on_child_exit` 把 pending 表整体 drain，
   统一回 `worker_closed`。否则调用方会一直等到超时。
3. **最多连续重启 2 次**：超过就停在 `degraded`，把最后错误暴露在 `/health`，
   不再无限重启掩盖问题。超时主动 kill 不计入这个预算（`deliberate_restart`）。

## Python 侧：stdout 劫持

主循环启动第一件事：

```python
def take_stdout():
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout
    sys.stdout = sys.stderr     # 之后任何 print 都进 stderr
```

协议写 `_REAL_STDOUT`。这样"进程内禁止 print"不是靠纪律，是靠结构——模型代码
里随手 `print` 也不会污染协议。

## 常驻池策略（PLAN 7.2 落地）

| 项 | 值 |
|---|---|
| 权重预算 | 4096MB |
| 最大常驻 | 6 |
| TTL | 900s |
| 最短驻留 | 180s（防抖动） |
| 预热 | sr / retouch / retinaface |

评分：`0.45×最近使用 + 0.35×近 7 天频率 + 0.15×阶段权重 + 0.05×置顶`。

淘汰规则：预算不足时淘汰"分最低 + 未置顶 + 已过最短驻留"的模型；**槽位满了**
才允许突破最短驻留。置顶模型永不淘汰，淘汰不掉就明确报 `budget_exhausted`，
不静默失败。

## 踩坑

### 1. `kill().await` 在 Mutex 守卫里 → 整条线程死锁（最坑的一个）

现象：`cargo test` 卡住 300 秒无任何输出，`ps` 里连测试进程都看不到。

```rust
// 错：临时 MutexGuard 的生命周期延伸到 if let 的整个 body
if let Some(mut child) = self.inner.child.lock().unwrap().take() {
    let _ = child.kill().await;      // ← 守卫还活着，await 期间一直锁着
}
```

为什么致命：`#[tokio::test]` 默认是**单线程** runtime。stdout 读线程收到 EOF
后调用 `on_child_exit()`，它需要 `child` 锁 → 阻塞整个 OS 线程 → `block_on`
那侧的 `kill().await` 再也拿不到调度 → 死锁。

定位方式：先怀疑是 Python 卡住（手动跑同样的命令行，正常），再在 Rust 侧
逐步 `eprintln!` 二分，最后锁到 `child.kill().await` 这一行。

修复：**先取值、再 await**，让守卫在语句结束时释放。

```rust
let child = self.inner.child.lock().expect("child poisoned").take();
if let Some(mut child) = child {
    let _ = child.kill().await;
}
```

教训写进代码注释了。凡是 `std::sync::Mutex` + `await`，都要先问一句"守卫在哪释放"。

### 2. 池条目默认状态写成了 `hot`

`Entry.state` 默认值是 `HOT`，而 `_load_usage()` 用 `setdefault` 往表里塞"恢复
用量"的条目——于是**从 usage.json 恢复的模型被当成已加载**，`used_mb()` 虚高，
预算判断全错。现象：`init` 报 `hits: 3, loads: 0`，明显不对。

修复：`Entry.state` 默认 `COLD`，`ensure` 里显式置 `LOADING` → `HOT`。

### 3. 重新加载把用量计数清零

`ensure` 的未命中分支直接 new 一个 `Entry` 覆盖旧条目，从 usage.json 恢复的
`uses_7d` 被丢掉。修复：先 `pop` 出旧条目，把计数带进新条目。

### 4. 测试超时不生效的错觉

最初以为 `worker.shutdown()` 里的 5 秒超时能兜住，实测外层再加 8 秒 `timeout`
也没用——因为死锁发生在**同步锁**上，定时器根本没机会被轮询。这提醒了一件事：
**能兜住 await 的超时，兜不住同步阻塞**。

## 验证

```bash
cargo test                                  # 42 单测 + 6 集成，全过
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .   # 11 项
```

集成测试真起 Python 进程，覆盖：

| 用例 | 断言 |
|---|---|
| `starts_and_reports_pool` | init 后 ready、device=cpu、预热 3 个、预算 4096 |
| `unknown_method_returns_error_not_panic` | `unknown_method` / `not_implemented`，且状态仍是 ready |
| `dirty_stdout_is_survivable` | 注入脏行后本次请求仍成功，后续请求正常 |
| `timeout_returns_worker_timeout` | 120ms 超时返回 `worker_timeout`，旧任务被杀、6s 内重启，`restarts` 不涨 |
| `crash_is_restarted_and_pending_fail_closed` | 主动崩溃 → 挂起请求失败返回 → 4 秒内重启完成 |
| `shutdown_then_request_fails_closed` | 关闭后请求失败返回，不悬挂 |

服务端冒烟（真 HTTP）：

```
/health  → state=ready, worker=ready, device=cpu, has_torch=false, 10 models, hot=3
/pool    → used 480/4096MB, max_resident 6, loads 3
/pin     → {"pinned":["arcface"]}
/release → released true, used 480→300
```

注意 `has_torch=false`：本机没装 torch，所有加载器都是桩（`loaders.py`）。
协议、池、重启全部验证过了，真模型只是往 `build_loaders()` 里填函数的事。

## 后续修正：卸载只清权重，条目与统计必须留下（D-024）

阶段 2 的 `release` / `poll_ttl` / `_evict_one` 都是 `self._entries.pop(name)`：模型一
被释放，条目连同 `uses` / `uses_7d` 一起消失。后果是评分体系被悄悄破坏——一个用过
100 次、因闲置被 TTL 降级的模型，下次加载时计数从 1 重新开始，`score()` 里的
"近 7 天频率"永远上不去，前 3 预热和 LRU 淘汰都会选错对象。

改成统一的 `_unload(name)`：**只清 `handle`、状态转 `COLD`，条目和计数原地保留**。
`release` / `poll_ttl` / `_evict_one` 全部走它。

顺带修了三处同源问题：

1. `ensure()` 重新加载时不再 `pop` 重建，原地复用条目；加载失败也保留计数
   （原来失败会把条目一起 pop 掉，等于"加载失败就抹掉历史"）。
2. `_load_usage()` 恢复 `uses` 总次数（原来只恢复 `uses_7d`）。
3. `status()` 里冷条目的 `idle_seconds` 返回 `null`——已卸载的模型没有"闲置时长"
   可谈，原来会报一个从 `last_used=0` 算出来的天文数字。

测试（`tests/test_pool.py` 新增 5 项，共 16 项）：释放/TTL/淘汰后 `uses` 不变、
`handle` 为 None、`used_mb` 归零；重新加载后计数累加而不是重置；加载失败保留计数。

真 HTTP 冒烟（18782）：

| 步骤 | 结果 |
|---|---|
| `teeth_whiten` 首次 | `facemesh` hot，`uses 1` |
| `POST /pool/release facemesh` | cold，`uses 1`，`idle_seconds null`，`hot []` |
| 再跑 `teeth_whiten` | hot，`uses 2`，`loads 2` |
