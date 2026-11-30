# 19 · P0 并发与状态加固（undo / QC / 超时 / 暂存文件）

本轮来自一次针对 `api.rs`、`session.rs`、`worker/mod.rs` 的并发审查，共 6 条。
逐条核对后都成立；按影响面分 4 条 P0、2 条 P1，但 6 条一起修，因为后 3 条共用
"产物身份"这一个根因。

## 1. 六个问题与改法

| # | 级别 | 位置 | 现象 | 根因 | 改法 |
|---|---|---|---|---|---|
| 01 | P0 | `api.rs` undo | 超分期间 undo 会先成功，随后 commit 又把指针推回去，等于没回退 | 其他变更都拿 `op_lock`，只有 undo 没拿 | undo 也拿 `op_lock`；任务在跑时 `try_lock` 失败返回 409 `conflict` |
| 02 | P0 | `session.rs` undo | A→B→undo→C 之后再 undo 回到 B | 历史是 `artifacts` 数组 + `pointer`，undo 只做 `pointer -= 1` | Artifact 加 `id` / `parent_id`；undo 沿父链走，参照图也按父版本取 |
| 03 | P1 | `session.rs` `attach_qc` | B 推理期间检查 A，QC 报告挂到 B | `target_mut` 优先 staging，`attach_qc` 按"当前"挂 | `attach_qc(artifact_id, qc)` 按身份挂；调用方显式传产物 id |
| 04 | P1 | `api.rs` `/qc` | QC 返回时版本已切换，报告串图 | 请求前没记产物身份 | 请求前快照 `current_artifact().id`，返回后按该 id 保存 |
| 05 | P0 | `worker/mod.rs` | 超时只删 pending，Python 继续跑；worker 是单线程，后面的请求全排队跟着超时 | 没有取消机制 | 超时直接 `kill` 子进程，走 `on_child_exit` 重启；主动重启不占崩溃预算 |
| 06 | P0 | `session.rs` `begin_artifact` | 失败/重试复用 `{seq}_{kind}.png`，迟到写可能覆盖新一轮产物 | 暂存文件名由 seq+kind 决定 | 每个产物用 UUID 临时文件，提交时原子 rename；mask 文件名也带 UUID |

## 2. 关键设计

### 产物身份

```rust
pub struct Artifact {
    pub id: Uuid,             // 身份
    pub parent_id: Option<Uuid>, // 父版本；None = 原图
    pub seq: u32,             // 展示序号 / mask 文件名前缀
    pub path: PathBuf,        // 最终路径
    pub work: Option<PathBuf>,// 生成期间 worker 写的临时文件
    ...
}
```

- `pointer` 仍保留，表示当前产物在 `artifacts` 里的下标（兼容既有 JSON 与 rt）。
- `undo_depth` 改为沿父链计算的深度，分支之后不再等于 `pointer`。
- 被 undo 放弃的分支仍留在 `artifacts` 里（不删文件），但父链不可达；mask 仍按
  "seq 大于目标版本"清理，所以不会泄漏给下一版 QC。

### undo 与任务串行

undo 先拿会话的 `op_lock`：

```rust
let _permit = op_lock.try_lock()
    .map_err(|_| AppError::conflict("有任务正在执行，稍后再回退"))?;
```

不排队等几分钟，避免 HTTP 请求挂在推理后面；agent 收到 409 后自己决定重试。

### QC 按身份挂

- `/qc` 在发请求前记 `target = current_artifact().map(|a| a.id)`；worker 返回后
  `attach_qc(target, ...)`，即使期间 undo/换版，报告也落在当时那张图上。
- 算子内的自动 QC 用 `staging_artifact().id`，不会因为当前指针变化挂错。
- 原图 QC 还是 `last_qc`（`target = None`）。

### 超时杀进程

- `request_with_timeout` 超时后：移除自己的 pending → `kill_worker()`（`kill` + `wait`）
  → 返回 `worker_timeout`，提示已重启。
- stdout EOF 触发 `on_child_exit`：fail 掉其他挂起请求 → 500ms 后重启 → init。
- `deliberate_restart` 标记这次退出是主动 kill，不增加 `restart_count`；只有真崩溃
  才消耗 `MAX_RESTARTS`（2 次）。
- 迟到的响应 id 已不在 pending，`handle_line` 记 debug 后丢弃。

### 暂存文件

- 产物：worker 写 `artifacts/.part-<uuid>.png`；`commit_artifact` 先删同名旧文件，
  再 `rename` 成 `artifacts/{seq:02}_{kind}.png`。rename 失败（占用/跨盘）就保留
  临时名，保证状态与文件一致。
- 掩膜：`masks/{seq:02}_{uuid}_{suffix}.png`，一次生成一个名字；undo 仍按文件名
  第一段的序号清理。
- `discard_staging` 删临时文件、正式路径残留，并按 `{seq:02}_` 前缀兜底扫 mask。
- 客户端断连时 `PendingArtifact::drop` 走同一套清理；旧 Python 任务的迟到写只会
  落到它自己的临时文件，不会碰新一轮产物。

## 3. 对外行为变化

1. `undo` 撞上正在执行的变更请求：`409 {"error":{"code":"conflict","message":"有任务正在执行，稍后再回退"}}`。
2. 成功提交的变更类响应里，`result.output` 是**提交后的最终路径**，不再是 worker 写的临时文件；restore 回退时产物已删，output 不具意义。
3. `meta.json` 的 `artifacts[]` 新增 `id`、`parent_id`；会话级新增 `current_artifact`；
   `undo_depth` 改为父链深度。`pointer` 语义不变（当前产物下标）。
4. worker 超时后会重启（约 1–3s 不可用），错误消息带"已重启"。
5. mask 文件名从 `03_whiten.png` 变为 `03_<uuid>_whiten.png`；只影响磁盘文件名，
   API 仍返回完整路径。

## 4. 验证

```bash
cargo test --lib --bins
# 95 lib + 2 rt + 7 setup + 1 installer = 105；0 failed

cargo test --test http_endpoints -- --skip oneclick --skip restore_applies \
  --skip restore_rolls_back --skip restore_reports_weight --test-threads=1
# 14 passed（含 undo 分支、export、QC、identity、preview/crop）

cargo test --test http_endpoints oneclick_gate_reject_touches_nothing
# 1 passed

cargo test --test worker_integration -- --skip whiten_and_ops \
  --skip teeth_and_eyes --skip upscale_end_to_end --test-threads=1
# 7 passed（含 timeout_returns_worker_timeout：杀进程后 6s 内重启）
```

新增单测：

- `undo_after_new_artifact_returns_parent_not_previous_row`：A→B→undo→C 后 undo 回 A。
- `qc_attaches_to_the_artifact_it_was_computed_on`：staging 存在时 QC 仍挂指定产物。
- `commit_renames_work_file_to_final_name`：临时文件提交后消失、正式文件存在。
- `mask_work_path_is_unique_per_attempt`：同 seq 重试的 mask 路径不同。

未在本机跑：`oneclick` 的两次模型用例、`restore` 的两次 GPEN 用例、三个真模型
worker 用例（4GB 内存的轻量开发机，按用户要求不跑重资源任务）。这些路径复用
同一套 `commit_artifact` / `attach_qc` / `work_path` 代码。

## 5. 涉及文件

```
backend/src/session.rs        Artifact id/parent_id、undo 父链、QC 按 id、临时文件
backend/src/api.rs            undo 拿锁、QC 快照 id、result.output 改为最终路径
backend/src/worker/mod.rs     超时杀进程重启、主动重启不计崩溃预算
backend/src/pi_runtime.rs     补测试里缺失的 std::io::Write（编译问题）
backend/tests/http_endpoints.rs       undo 分支断言
backend/tests/worker_integration.rs   超时后重启断言
```
